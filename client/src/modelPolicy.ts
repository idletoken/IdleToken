import { measuredChoice, measuredEnginePair, performanceAssets, performanceDevice, type PerformanceInput } from "./performanceEvidence";
import { catalog, evidence } from "./distribution";
import type { Caps } from "./autoModel";
import type { LocalSelection } from "./localModels";
import type { ProbeJson } from "./types";
import { recordedAllocation } from "./runtimeFootprint";

type Candidate = Omit<LocalSelection, "basis">;
const risk = { estimated: 0, unknown: 1, blocked: 2 };
const pending = (c: Candidate) => (!!c.profile.component || c.profile.engine === "basalt") &&
  c.status === "unknown" && c.reason === "COMPONENT_PENDING";

export function basaltBuild(device: Pick<ProbeJson, "os" | "runtime_target" | "cc_major" | "cc_minor" | "unified_memory">) {
  const cc = device.cc_major * 10 + device.cc_minor;
  const target = device.runtime_target ?? device.os + "-x64";
  if (!target.startsWith(device.os + "-")) return;
  return catalog.basaltBuilds.find(b => b.cc.includes(cc) && b.targets.includes(target) &&
    (!device.unified_memory || b.device === "blackwell"));
}

function hasDesktopPort(device: ProbeJson) {
  const build = basaltBuild(device);
  return !!build && build.component !== "basalt";
}

type PairArm = {
  samples: number; e2eP50Ms: number; e2eMadMs: number; e2eP95Ms: number;
  placementSha256?: string; ramBytes?: number; tableDiskBytes?: number;
};

function fasterArm(a: PairArm, b: PairArm) {
  return Number.isSafeInteger(a.samples) && a.samples >= 5 && a.samples === b.samples &&
    [a, b].every(r => Number.isFinite(r.e2eP95Ms) && r.e2eP95Ms >= r.e2eP50Ms &&
      r.e2eP50Ms > 0 && r.e2eMadMs >= 0) &&
    a.e2eP50Ms + a.e2eMadMs < b.e2eP50Ms - b.e2eMadMs && a.e2eP95Ms < b.e2eP95Ms;
}

// A different elastic expert cache invalidates a paired measurement. Let
// the live placement policy compare layouts when the fingerprint changes.
function directTable(c: Candidate, arm: PairArm, device: ProbeJson) {
  return !!c.placementSha256 && c.placementSha256 === arm.placementSha256 && c.hybrid && c.diskOffload &&
    !c.cpuWork && !c.expertDiskBytes && (c.tableDiskBytes ?? 0) > 0 &&
    c.ssdBytes === c.tableDiskBytes && c.tableDiskBytes === arm.tableDiskBytes &&
    c.gpuBytes !== null && c.gpuBytes > 0 && c.gpuBytes <= device.vram_usable &&
    c.ramBytes !== null && c.ramBytes > 0 && c.ramBytes === arm.ramBytes && c.ramBytes <= device.ram_usable;
}

// A Flash fit is partial even when the entire expert arena fits. Compare
// the fraction of weights one tier further from the GPU. A GPU -> RAM move
// costs one tier, just as an SSD -> RAM move saves one. Require a net gain.
// This is a placement heuristic, never a measurement or permission to start.
function residentFlashPeer(base: Candidate, candidates: Candidate[], device: ProbeJson, caps: Caps, ctx: number) {
  if (device.unified_memory || caps.maxVramMb || caps.maxRamMb ||
      base.profile.family !== "flash" || base.profile.engine !== "basalt" ||
      base.status !== "estimated" || base.reason !== "NATIVE_RAM" || !base.reference ||
      !(base.expertDiskBytes && base.expertDiskBytes > 0)) return;
  type Covered = Candidate & { expertTotalBytes: number; expertGpuBytes: number };
  const bound = (c: Candidate): c is Covered => !c.profile.parameters && !c.profile.component && !c.profile.adapterFamily &&
    c.effectiveContext === ctx && !!c.placementSha256 && !!c.buildSha256 && !!c.configurationSha256 &&
    c.gpuBytes !== null && c.gpuBytes > 0 && c.gpuBytes <= device.vram_usable &&
    c.ramBytes !== null && c.ramBytes > 0 && c.ramBytes <= device.ram_usable &&
    !c.cpuWork && c.expertTotalBytes != null && c.expertGpuBytes != null && c.expertGpuBytes > 0 &&
    c.expertGpuBytes + (c.expertDiskBytes ?? 0) <= c.expertTotalBytes;
  if (!bound(base)) return;
  const peer = candidates.find(c => c.profile.family === base.profile.family && c.profile.engine === "strata" &&
    c.profile.quant === base.profile.quant && c.status === "unknown" && c.reason === "FLASH_PARTIAL_FIT" &&
    c.reference && c.expertDiskBytes === 0 && c.tableDiskBytes === c.ssdBytes &&
    (!base.installed || c.installed));
  if (!peer || !bound(peer) || (peer.ramBytes ?? 0) < peer.expertTotalBytes) return;
  const gpuLoss = base.expertGpuBytes / base.expertTotalBytes - peer.expertGpuBytes / peer.expertTotalBytes;
  // On Windows the pinned complement can hit its limit even though the
  // native plan budgets the whole arena. Mapped, unpinned bytes may stay
  // in the OS cache. Discount only the part that fits in *additional*
  // available RAM, for ordering only. Neither plan nor SSD risk changes.
  const spare = device.os === "windows" && (base.tableDiskBytes ?? 0) > 0 &&
    base.ramBytes !== null && base.ramBytes >= base.expertTotalBytes
    ? Math.max(0, device.ram_usable - base.ramBytes) : 0;
  const diskSaved = Math.max(0, base.expertDiskBytes - spare) / base.expertTotalBytes;
  if (diskSaved <= gpuLoss + Number.EPSILON) return { ...base, basis: "heuristic:placement" };
  return { ...peer, basis: "heuristic:resident-experts" };
}

// Compare only the default against a peer in the already filtered set. A
// manual quant cannot bring in a different quant. Keep the original unknown
// status. Neither measurement is a complete production cohort.
function pairedHint(base: Candidate, candidates: Candidate[], device: ProbeJson, caps: Caps, ctx: number) {
  if (caps.maxVramMb || caps.maxRamMb || base.status === "blocked") return;
  const port = hasDesktopPort(device);
  const cold = pending(base);
  // Older Flash records left the direct PLE reader implicit. Making that
  // table visible does not mean the measured GPU expert layout has changed.
  const tableOnly = base.profile.family === "flash" &&
    (base.tableDiskBytes ?? 0) > 0 && base.ssdBytes === base.tableDiskBytes && !base.cpuWork;
  const discrete = !device.unified_memory && tableOnly && base.reason === "NATIVE_RAM";
  if (!port && !cold && (base.status !== "estimated" || (!discrete && base.reason !== "NATIVE_FITS") ||
      (base.hybrid && !tableOnly) || base.gpuBytes === null || !(base.gpuBytes <= device.vram_usable))) return;
  const hardware = performanceDevice(device);
  type Pair = typeof evidence.researchPairs[number] & { vramUsable?: number };
  for (const pair of evidence.researchPairs as Pair[]) {
    if (!pair?.baseline || !pair.alternative) continue;
    const { baseline, alternative } = pair;
    if (hardware !== JSON.stringify(pair.device) || ctx !== pair.ctx) continue;
    const peer = candidates.find(c => c.key === alternative.key);
    if (!peer || peer.status === "blocked" || (base.installed && !peer.installed)) continue;
    // A small change in free VRAM can exclude a previously compared
    // baseline. Keep a proven local resident build in contention instead
    // of inferring that the next untested quant is faster. This is only
    // an inventory hint, never a comparison against the new default.
    const differentDefault = base.key !== baseline.key;
    if (differentDefault && (port || cold || !peer.installed || peer.reason !== "MUSE_COARSE_FIT" ||
        peer.cpuWork !== "selector" || peer.ssdBytes !== 0 || !peer.placementSha256 ||
        !candidates.some(c => c.key === baseline.key && c.status === "blocked" &&
          c.reason === "RESOURCE_INSUFFICIENT") ||
        candidates.some(c => c.installed && c !== peer && c.status !== "blocked"))) continue;
    // A missing native planner has no configuration fingerprint. Only use
    // an exact device pair to prioritize the *other*, live planned package.
    // Never attribute a measured result or fit to the absent component.
    if (cold && (base.profile.component || base.profile.parameters || port || !pair.vramUsable || !(device.vram_usable >= pair.vramUsable) ||
        !(device.ram_usable >= pair.ramUsable) || peer.profile.engine !== "strata" ||
        candidates.some(c => c.installed && c.status !== "blocked" && !peer.installed))) continue;
    const flashPair = !port && !device.unified_memory && base.profile.family === "flash" &&
      peer.reason === "FLASH_PARTIAL_FIT";
    if (port) {
      // Only compare the selected default with a measured alternative on
      // the same GPU and at least the recorded usable memory. Mixed plans
      // are hints, as CPU, PCIe and SSD bandwidth may differ across hosts.
      const budget = pair.vramUsable;
      const eligible = (c: Candidate) => c.effectiveContext === ctx &&
        (c.gpuBytes ?? 0) <= device.vram_usable && (c.ramBytes ?? 0) <= device.ram_usable &&
        (c.status === "estimated" || ["MUSE_COARSE_FIT", "FLASH_PARTIAL_FIT", "QWEN_HYBRID"].includes(c.reason));
      if (base.profile.engine === peer.profile.engine || !budget || budget <= 0 || !(pair.ramUsable > 0) ||
          !(device.vram_usable >= budget && device.ram_usable >= pair.ramUsable) ||
          !eligible(base) || !eligible(peer)) continue;
    } else if (peer.status !== "unknown") {
      continue;
    } else if (flashPair) {
      if (differentDefault || base.profile.engine !== "basalt" || peer.profile.engine !== "strata" ||
          base.profile.quant !== peer.profile.quant || !peer.reference || peer.expertDiskBytes !== 0 ||
          !(pair.vramUsable && device.vram_usable >= pair.vramUsable && device.ram_usable >= pair.ramUsable) ||
          !directTable(peer, alternative, device) || (!cold && (!discrete || !directTable(base, baseline, device)))) continue;
    } else if (peer.reason === "FLASH_UNIFIED") {
      // Support both the original incomplete row and the current shared
      // arena estimate. Never transfer this result to a cold expert cache.
      if (!device.unified_memory || !peer.hybrid || base.profile.quant !== peer.profile.quant ||
          (peer.gpuBytes !== null && (!peer.reference || peer.gpuBytes > device.ram_usable)) ||
          peer.expertDiskBytes || peer.ramBytes !== null || !(device.ram_usable >= pair.ramUsable) ||
          candidates.some(c => c !== base && c.status === "estimated")) continue;
    } else if (peer.reason === "MUSE_COARSE_FIT") {
      // Both estimates must still fit the current separate pools. Larger
      // resident packs and CPU/SSD offload have no comparable evidence.
      if (device.unified_memory || peer.hybrid || peer.gpuBytes === null || peer.ramBytes === null ||
          !(peer.gpuBytes > 0 && peer.gpuBytes <= device.vram_usable && peer.ramBytes <= device.ram_usable)) continue;
    } else continue;
    const matches = (c: Candidate, arm: typeof baseline & { compatibleConfigurationSha256?: string }) =>
      c.profile.quant === arm.quant && c.buildSha256 === arm.buildSha256 &&
      ((cold && c === base) || (c.effectiveContext === ctx && !!c.configurationSha256 &&
       (c.configurationSha256 === arm.configurationSha256 ||
        c.configurationSha256 === arm.compatibleConfigurationSha256))) &&
      JSON.stringify(performanceAssets(c.profile)) === JSON.stringify(arm.assets);
    if ((!differentDefault && !matches(base, baseline)) || !matches(peer, alternative)) continue;
    const preferPeer = fasterArm(alternative, baseline);
    if (!preferPeer && (!flashPair || cold || !fasterArm(baseline, alternative))) continue;
    if (differentDefault) return { ...peer, basis: "heuristic:local-resident" };
    return { ...(preferPeer ? peer : base), basis: cold ?
      "heuristic:device-pair" : `research-hint:${pair.id}/n=${alternative.samples}` };
  }
}

// Within the unknown state, prefer a native plan for the requested
// window over a diagnostic with no plan. A conflicting resource snapshot
// ranks last but remains selectable. No rough estimate blocks a package.
function uncertainty(c: Candidate, device: ProbeJson) {
  if (c.status !== "unknown") return 0;
  const pool = device.unified_memory ? device.ram_usable ?? device.ram_total : device.vram_usable ?? device.vram_total;
  const hostPool = device.ram_usable ?? device.ram_total;
  if (c.reason === "RESOURCE_SNAPSHOT_CONFLICT" ||
      (pool > 0 && c.gpuBytes !== null && c.gpuBytes > pool) ||
      (hostPool > 0 && c.ramBytes !== null && c.ramBytes > hostPool)) return 3;
  if (c.effectiveContext === null) return 2;
  return c.gpuBytes === null && c.ramBytes === null ? 1 : 0;
}

// Used only when comparable measurements are absent. A small CPU selector
// is not a layer offload. Sparse row reads are distinct from repeatedly
// moving cold expert weights. Neither file size nor free disk is a speed.
function transferCost(c: Candidate) {
  if (c.diskOffload) {
    if ((c.expertDiskBytes ?? 0) > 0) return 4;
    if (c.tableDiskBytes && c.tableDiskBytes === c.ssdBytes) return 2;
    return 3;
  }
  // A host draft selector is cheap relative to moving feed-forward layers.
  if (c.cpuWork === "ffn" || c.cpuWork === "ffn+selector") return 2;
  // NATIVE_FITS describes GPU capacity. A second, fully resident host
  // arena can still be required. Avoid rewarding a lower-quality build
  // just because its GPU cache covers a greater fraction of that arena.
  return c.hybrid || (c.tableDiskBytes === 0 && (c.ramBytes ?? 0) > 0) ? 1 : 0;
}

// The Qwen GGUF planner reports a resident fit without expert counts.
// Only compare it with a known partial cache in the same catalog tier.
// An absent native planner or a host lookup table alone proves no spill.
function residentQwenPeer(base: Candidate, candidates: Candidate[], device: ProbeJson, ctx: number) {
  const planned = (c: Candidate) => c.profile.family === "qwen" &&
    !c.profile.component && !c.profile.parameters && !c.profile.adapterFamily &&
    c.status === "estimated" && c.effectiveContext === ctx && !!c.buildSha256 && !!c.configurationSha256;
  if (!planned(base) || base.profile.engine !== "basalt" || base.profile.defaultGiB === undefined ||
      !base.expertTotalBytes || base.expertGpuBytes == null || base.expertGpuBytes >= base.expertTotalBytes) return;
  const peer = candidates.find(c => c.profile.engine === "strata" && planned(c) && (!base.installed || c.installed) &&
    c.profile.defaultGiB === base.profile.defaultGiB && !c.cpuWork && !c.diskOffload &&
    (c.expertTotalBytes == null || c.expertGpuBytes === c.expertTotalBytes) &&
    c.tableDiskBytes === 0 && c.expertDiskBytes === 0 && c.gpuBytes !== null && c.gpuBytes > 0 &&
    (device.unified_memory
      ? c.reason === "QWEN_UNIFIED" && c.gpuBytes <= device.ram_usable
      : c.reason === "QWEN_RESIDENT" && !c.hybrid && c.gpuBytes <= device.vram_usable &&
        c.ramBytes !== null && c.ramBytes > 0 && c.ramBytes <= device.ram_usable));
  if (peer) return { ...peer, basis: "heuristic:resident-experts" };
}

export function rankPackages(candidates: Candidate[], device: ProbeJson, caps: Caps, ctx: number,
  performance?: PerformanceInput, allowCatalogHints = !performance): LocalSelection {
  // Historical v1 replay is deliberately single-model. Only the Rust
  // transaction can compare model task quality, authorize a trial and bind
  // a live program. Repeated keys make old per-package evidence ambiguous.
  if (new Set(candidates.map(c => c.key)).size !== candidates.length ||
      candidates.some(c => c.key !== c.profile.key || c.profile.family !== candidates[0]?.profile.family))
    throw new Error("AMBIGUOUS_PACKAGE");
  if (performance) {
    const measured = measuredChoice(candidates, device, caps, ctx, performance);
    if (measured) return measured;
  }
  // Firmware can reserve a few MiB on nominal 8/16 GiB cards. Round
  // only the soft hardware tier, never the user's limits or plan bytes.
  const total = device.unified_memory ? device.ram_total || device.vram_total : device.vram_total;
  const tier = Math.min(Math.round(total / 2 ** 30),
    caps.maxVramMb ? caps.maxVramMb / 1024 : Infinity,
    device.unified_memory && caps.maxRamMb ? caps.maxRamMb / 1024 : Infinity);
  const available = candidates.filter(c => c.status !== "blocked");
  const local = available.some(c => c.installed);
  // A historical hint has no matched request mix. It must not replace a
  // failed comparison, or decide the winner before a measured engine pair.
  if (allowCatalogHints && !performance) {
    for (const c of available.filter(pending)) {
      const hint = pairedHint(c, candidates, device, caps, ctx);
      if (hint) return hint;
    }
  }
  // Catalog inclusion is the private text quality boundary. No equivalence
  // by bit count or file size. defaultGiB applies only as a soft preference.
  const ranked = candidates.map(c => {
    const floor = c.profile.defaultGiB;
    const preferred = floor !== undefined && floor <= tier;
    const basis = preferred ? "heuristic:upstream-tier" : "heuristic:catalog-order";
    const transfers = transferCost(c);
    // A bundled Python fit must not win by default merely because the
    // competing native planner is an optional download. Compare the device
    // tiers for the first transfer only. Leave the actual status unknown.
    const recorded = recordedAllocation(device, c, ctx);
    const size = pending(c) ? recorded ?? c.profile.files.reduce((sum, id) =>
      sum + catalog.assets[id as keyof typeof catalog.assets].bytes, 0) : 0;
    const budget = device.unified_memory ? device.ram_usable : device.vram_usable + device.ram_usable;
    const preview = pending(c) && (!local || c.installed) && !caps.maxVramMb && !caps.maxRamMb &&
      (recorded === undefined ? preferred || (floor === undefined && size <= budget) : size <= budget);
    // Compare hot coverage only as a tie-breaker within an otherwise
    // equivalent tier. Unknown coverage cannot be treated as full residency.
    const coverage = c.expertTotalBytes && c.expertGpuBytes != null ? c.expertGpuBytes / c.expertTotalBytes : 0;
    return { c, basis, coverage, risk: preview ? 0 : risk[c.status], uncertainty: preview ? 0 : uncertainty(c, device),
      transfers, tier: preferred ? floor : -1 };
  });
  ranked.sort((a, b) => a.risk - b.risk ||
    a.uncertainty - b.uncertainty || a.transfers - b.transfers ||
    (a.c.expertDiskBytes ?? 0) - (b.c.expertDiskBytes ?? 0) || b.tier - a.tier || b.coverage - a.coverage ||
    Number(!!b.c.installed) - Number(!!a.c.installed));
  const [winner] = ranked;
  if (!winner) throw new Error("NO_COMPATIBLE_PACKAGE");
  // A complete device comparison across the catalog already won above.
  // A matched Qwen pair can also decide between engines *within* the
  // selected tier. It cannot promote that tier over a different one.
  const p = winner.c.profile;
  if (performance && winner.c.status === "estimated" && p.family === "qwen" && p.defaultGiB !== undefined) {
    const peers = available.filter(c => c.profile.family === p.family && c.profile.defaultGiB === p.defaultGiB);
    if (peers.some(c => c.profile.engine !== p.engine) &&
        peers.every(c => c.status === "estimated" && c.buildSha256 && c.configurationSha256)) {
      const matched = measuredChoice(peers, device, caps, ctx, performance);
      if (matched) return { ...matched, basis: "same-tier/" + matched.basis };
    }
  }
  if (performance && ["muse", "flash", "deepseek"].includes(p.family)) {
    // Keep the precision/allowlist filter from selectLocalPackage. Flash
    // shares quant names. Muse NVFP4 uses a separate GGUF label. Other
    // automatic choices compare only the leading plan of each engine,
    // never an arbitrary faster lower tier from a partial benchmark.
    const peers = ranked.map(r => r.c).filter(c => c.status !== "blocked" &&
      c.profile.family === p.family && c.profile.engine !== p.engine);
    const quant = p.family === "flash" ? p.quant :
      p.family === "muse" && p.quant === "NVFP4" ? "NVFP4-GGUF" : undefined;
    const peer = quant ? peers.find(c => c.profile.quant === quant) : peers[0];
    const matched = peer && measuredEnginePair(winner.c, peer, device, caps, ctx, performance);
    if (matched) return { ...matched, basis: "engine-pair/" + matched.basis };
  }
  if (allowCatalogHints && !performance) {
    const hint = pairedHint(winner.c, candidates, device, caps, ctx);
    if (hint) return hint;
  }
  const resident = allowCatalogHints && (residentQwenPeer(winner.c, candidates, device, ctx) ??
    residentFlashPeer(winner.c, candidates, device, caps, ctx));
  if (resident) return resident;
  if (ranked.some(other => other.c.status === winner.c.status && (other.transfers > winner.transfers ||
      (other.c.expertDiskBytes ?? 0) > (winner.c.expertDiskBytes ?? 0))))
    return { ...winner.c, basis: "heuristic:placement" };
  return { ...winner.c, basis: ranked.length === 1 ? "only-compatible-package" : winner.basis };
}
