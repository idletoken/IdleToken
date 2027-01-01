// The recorded native allocation can inform initial ordering on the same
// device. Display-only projections never enter ranking, admission or billing.
import { catalog, pins, reference } from "./distribution";
import type { LocalProfile } from "./localModels";
import type { NativePlan } from "./plannerBackend";
import type { ProbeJson } from "./types";

const GiB = 2 ** 30;
type Choice = NativePlan & { profile: LocalProfile };
export interface RuntimeFootprint {
  kind?: NativePlan["kind"];
  gpuBytes: number | null;
  ramBytes: number | null;
  ssdBytes?: number | null;
  tableDiskBytes?: number | null;
  expertDiskBytes?: number | null;
  cpuWork?: NativePlan["cpuWork"];
  diskOffload?: boolean;
  reference?: boolean;
}

const asset = (key: string) => catalog.assets[key as keyof typeof catalog.assets];

// Each default row is [card allocation, host allocation, card expert cache].
// A RAM row has its own [card, host] pair from the native planner, including
// the table and any changed workspaces. Table bytes are never a new download.
function referenceRow(snap: ProbeJson, pick: Choice, ctx: number) {
  const p = pick.profile;
  if (p.component || p.parameters || p.adapterFamily || p.engine !== "basalt") return;
  const ref = reference.plans?.[p.key as keyof typeof reference.plans];
  if (!ref?.byContext || p.files.length !== 1 || ref.assetSha256 !== asset(p.files[0])?.sha256 ||
      pins["linux-arm64"]?.basalt?.sha256 !== reference.buildSha256) return;
  const rows: Record<string, number[]> = ref.byContext;
  const row = rows[ctx];
  if (!Array.isArray(row) || row.length !== 3 || !row.every(n => Number.isSafeInteger(n) && n >= 0) ||
      !Number.isSafeInteger(ref.directReadBytes) || ref.directReadBytes < 0) return;
  const exact = referenceDevice(snap);
  if (exact && pick.buildSha256 && pick.buildSha256 !== reference.buildSha256) return;
  const adaptive = "ramByContext" in ref && !!ref.ramByContext;
  if (exact && adaptive) {
    const ramRows: Record<string, number[]> = ref.ramByContext;
    const ram = ramRows[ctx];
    if (Array.isArray(ram) && ram.length === 2 && ram.every(n => Number.isSafeInteger(n) && n >= 0) &&
        ram[0] + ram[1] <= snap.ram_usable)
      return { row: ram, directReadBytes: 0, exact, adaptive };
  }
  return { row, directReadBytes: ref.directReadBytes, exact, adaptive };
}

function referenceDevice(snap: ProbeJson) {
  return snap.unified_memory && snap.os === "linux" && snap.runtime_target === reference.target &&
    snap.cc_major * 10 + snap.cc_minor === reference.computeCapability &&
    snap.ram_total === reference.unifiedTotal && snap.vram_total === reference.unifiedTotal;
}

// Do not use an allocation from another machine, program, quant or context
// for sorting. This is only a soft preference between pending candidates.
export function recordedAllocation(snap: ProbeJson, pick: Choice, ctx: number) {
  if (pick.status !== "unknown" || pick.reason !== "COMPONENT_PENDING" ||
      pick.buildSha256 !== reference.buildSha256 || !referenceDevice(snap)) return;
  const ref = referenceRow(snap, pick, ctx);
  return ref && ref.row[0] + ref.row[1];
}

function beforeComponent(snap: ProbeJson, pick: Choice, ctx: number, live: RuntimeFootprint) {
  const ref = referenceRow(snap, pick, ctx);
  if (!ref) return live;
  // Never override an actual placement with a cold reference.
  if (live.gpuBytes != null || live.ramBytes != null) {
    if (ref.adaptive) return live;
    return { ...live, ssdBytes: live.ssdBytes ?? (ref.exact ? ref.directReadBytes : null) };
  }
  if (!["COMPONENT_PENDING", "METADATA_UNAVAILABLE", "PLAN_TIMEOUT", "PLAN_UNAVAILABLE",
    "NATIVE_PARTIAL_FIT_DSPARK"].includes(pick.reason)) return live;
  const [card, host, cache] = ref.row;
  const disk = live.ssdBytes ?? (ref.exact ? ref.directReadBytes : null);
  if (snap.unified_memory)
    return ref.exact ? { gpuBytes: card + host, ramBytes: null, ssdBytes: disk, reference: true } : live;
  // On discrete devices this is an indicative allocation for the same model
  // layout. Only the expert cache can shrink. Preserve both the fixed working
  // set and any host copy required even when all experts fit on the card.
  const gpuBytes = Math.max(card - cache, Math.min(card, snap.vram_usable));
  const ramBytes = Math.max(host, card - gpuBytes);
  const table = ref.directReadBytes;
  // For a cold DeepSeek component this is a lower bound on the expert
  // cache that no longer fits. The recorded profile has no resident-table
  // plan, so only expose that table as a direct read when it cannot fit.
  if (pick.profile.family === "deepseek" && table && ramBytes + table > snap.ram_usable) {
    const cold = Math.min(cache, Math.max(0, card - gpuBytes - snap.ram_usable));
    return { gpuBytes, ramBytes: Math.max(host, ramBytes - cold), reference: true,
      ssdBytes: table + cold, tableDiskBytes: table, expertDiskBytes: cold, diskOffload: true };
  }
  const readsTable = table > 0 && ramBytes + table > snap.ram_usable;
  return { gpuBytes, ramBytes: ramBytes + (!readsTable && ref.adaptive ? table : 0),
    ssdBytes: disk ?? (readsTable ? table : null), reference: true };
}

// Strata 0.2.41 terminal/setup.py MODELS[build].arena_gb, in decimal GB.
// These are the expert arenas, excluding the table, tokenizer and draft files.
const flashExpertsGB: Record<string, number> = {
  IQ3_S: 50.3, IQ3_XXS: 42.9, IQ2_XS: 35.5, Q2_0: 34,
  "UD-Q4_K_XL": 77, "UD-IQ3_XXS": 50.3, "UD-IQ2_XS": 42.3, "UD-IQ1_M": 34.8,
};

function flashFootprint(snap: ProbeJson, pick: Choice, ctx: number, live: RuntimeFootprint): RuntimeFootprint {
  const build = pick.profile.build;
  if (!build || !flashExpertsGB[build] || pick.profile.component || pick.profile.adapterFamily ||
      pick.profile.files.length < 4) return live;
  // The last model shard before the two draft assets holds the lookup table.
  const table = asset(pick.profile.files[pick.profile.files.length - 3])?.bytes;
  if (!table || !Number.isSafeInteger(table)) return live;
  const storage = (lookup: number, cold: number) => ({
    ssdBytes: lookup + cold, diskOffload: lookup + cold > 0,
    tableDiskBytes: lookup, expertDiskBytes: cold, reference: true,
  });
  if (snap.os === "macos") {
    // mac_fit.model_need_gb and gpu_budget_gb for the non-repacked builds.
    const need = asset(pick.profile.files[0]).bytes + 12 * GiB;
    const total = snap.ram_total;
    const reserve = Math.max(7e9, total * (total >= 64 * GiB ? 0.30 : 0.15));
    const cap = Math.max(0, Math.floor(Math.min(snap.ram_usable, total * 0.75, total - reserve)));
    const spill = pick.diskOffload ? Math.max(0, need - cap) : 0;
    return { gpuBytes: need - spill, ramBytes: null, ...storage(table, spill) };
  }
  // native-fit.ts starts with dense buffers including 32K int8 KV. Replace
  // that cache with the chosen one and add the Q4 selector used by _flash.
  const fixed = Math.round((5 + 0.72) * GiB + (ctx - 32768) * 13 * 1056 * 1.054);
  const experts = Math.round(flashExpertsGB[build] * 1e9);
  const available = Math.min(snap.ram_total, snap.ram_usable + 4 * GiB);
  const direct = experts + table + (snap.unified_memory ? fixed : 0) + 8 * GiB > available;
  const residentTable = direct ? 0 : table;
  if (snap.unified_memory) {
    const cold = Math.min(experts, Math.max(0, fixed + experts - snap.ram_usable));
    return { gpuBytes: fixed + experts - cold + residentTable, ramBytes: null,
      ...storage(table - residentTable, cold) };
  }
  // The engine can keep a host arena alongside a cache of hot GPU slots.
  const hot = Math.min(experts, Math.max(0, snap.vram_usable - fixed));
  const host = snap.ram_usable >= experts ? experts : Math.min(experts - hot, snap.ram_usable);
  return { gpuBytes: fixed + hot, ramBytes: host + residentTable,
    ...storage(table - residentTable, Math.max(0, experts - hot - host)) };
}

export function runtimeFootprint(snap: ProbeJson, pick: Choice, ctx: number): RuntimeFootprint {
  const target = snap.inventory?.devices.find(t => t.targetId === pick.targetId);
  const cpu = pick.kind === "cpu";
  const unified = !cpu && (target ? target.memoryPool === "host" : snap.unified_memory);
  const live: RuntimeFootprint = { kind: pick.kind, gpuBytes: cpu ? null : pick.gpuBytes, ramBytes: unified ? null : pick.ramBytes,
    ssdBytes: pick.ssdBytes, diskOffload: pick.diskOffload, cpuWork: pick.cpuWork,
    tableDiskBytes: pick.tableDiskBytes, expertDiskBytes: pick.expertDiskBytes,
    reference: pick.reference };
  const p = pick.profile;
  if (!p || p.component || pick.targetId || cpu || pick.status === "blocked" || !p.contexts.includes(ctx) ||
      (pick.effectiveContext != null && pick.effectiveContext !== ctx)) return live;
  if (p.engine === "basalt") return beforeComponent(snap, pick, ctx, live);
  // Current Strata adapters remove upstream system reserves and itemize
  // file-backed data already. Keep the older fallback for missing fields.
  if (pick.reference && (live.gpuBytes != null || live.ramBytes != null)) return live;
  if (p.family === "flash" && live.gpuBytes == null && live.ramBytes == null &&
      ["FLASH_UNIFIED", "FLASH_METAL_FIT", "FLASH_PARTIAL_FIT", "FLASH_UNMEASURED"].includes(pick.reason))
    return flashFootprint(snap, pick, ctx, live);
  if (p.family === "muse" && pick.reason === "MUSE_BUILD_UNMEASURED" &&
      live.gpuBytes == null && live.ramBytes == null) {
    // The GGUF variants without a row in glimmer_fit must use their own
    // weight footprint. Never substitute another precision's fit verdict.
    const total = snap.vram_total / GiB;
    const draft = snap.unified_memory ? snap.ram_total >= 16 * GiB : total >= 15;
    const need = asset(p.files[0]).bytes + (draft ? asset(p.files[1]).bytes : 0);
    const gpuBytes = snap.unified_memory ? need : Math.min(need, Math.max(0, Math.round((total - 0.94) * GiB)));
    const selector = !snap.unified_memory && (pick.cpuWork === "selector" || (draft && total <= 16.5))
      ? Math.round(0.2 * GiB) : 0;
    return { gpuBytes, ramBytes: need - gpuBytes + selector || null, reference: true,
      cpuWork: pick.cpuWork };
  }
  if (p.family === "qwen" && (pick.reason === "QWEN_HYBRID" || pick.reason === "QWEN_DRIVE")) {
    // qwen4_fit reports the required host allocation including the system
    // reserve even for a drive plan. Only report the portion read from disk.
    const need = snap.unified_memory ? live.gpuBytes : live.ramBytes;
    if (need == null) return live;
    const bytes = Math.max(0, need - (snap.unified_memory ? 8 : 6) * GiB);
    const spill = pick.diskOffload ? Math.max(0, bytes - snap.ram_usable) : 0;
    return { gpuBytes: snap.unified_memory ? bytes - spill : live.gpuBytes ?? snap.vram_usable,
      ramBytes: snap.unified_memory ? null : bytes - spill, ssdBytes: live.ssdBytes ?? spill,
      diskOffload: pick.diskOffload, reference: true };
  }
  return live;
}
