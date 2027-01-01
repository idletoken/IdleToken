import { catalog, evidence, extensions, catalogId } from "./distribution";
import type { ModelManifest, ModelVariant, PlannerPlan } from "./models";
import { preflight, type Caps } from "./autoModel";
import { performanceDevice, type PerformanceInput } from "./performanceEvidence";
export type { PerformanceInput, PerformanceRecord, RuntimeBinding, Workload } from "./performanceEvidence";
import { basaltBuild, rankPackages } from "./modelPolicy";
import { normalizePlan, type NativePlan } from "./plannerBackend";
import type { ProbeJson } from "./types";
import { legacyDeviceClass, matchTarget, type CapabilityProbe as Device } from "./backendCapabilities";

export type LocalProfile = typeof catalog.profiles[number] & {
  contexts: number[];
  component?: string;
  features?: string[];
  parameters?: Readonly<Record<string, number | string>>;
  adapterFamily?: string;
  defaultGiB?: number;
  prepare?: number;
};
export type LocalAsset = typeof catalog.assets[keyof typeof catalog.assets];

// Distinct prompt templates, not every alias accepted by the API. Both
// adapters translate "max" to xhigh where appropriate. Qwen4 and DeepSeek
// render medium as high, Flash renders high as xhigh, and Muse always thinks.
export type ChatEffort = "off" | "low" | "medium" | "high" | "max";
export function chatEfforts(profile?: LocalProfile): readonly ChatEffort[] {
  if (!profile || profile.component) return [];
  switch (profile.adapterFamily ?? profile.family) {
    case "qwen":
    case "deepseek": return ["off", "low", "high", "max"];
    case "flash": return ["off", "low", "medium", "max"];
    case "muse": return ["low", "medium", "high", "max"];
    default: return [];
  }
}

export function packageAssets(profile: LocalProfile): LocalAsset[] {
  return profile.files.map(key => catalog.assets[key as keyof typeof catalog.assets]);
}

function families() {
  return Object.entries(catalog.models).map(([family, m]) => [family, m.id] as const);
}

function supportsWindow(p: LocalProfile, ctx: number, device?: Device) {
  if (!p.contexts.includes(ctx)) return false;
  // Strata dsv41_fit clamps a discrete card of at most 17 GiB to 32K–256K.
  // Keep the user's exact window and leave other compatible programs eligible.
  if (device && p.engine === "strata" && (p.adapterFamily ?? p.family) === "deepseek" && !p.component &&
      !device.unified_memory && device.vram_total > 0 && device.vram_total <= 17 * 2 ** 30)
    return ctx >= 32768 && ctx <= 262144;
  return true;
}

export function knownLocalModel(id: string): boolean {
  return Object.values(catalog.models).some(m => m.id === id);
}

export function localProfiles(modelId: string, device?: Device, ctx?: number): LocalProfile[] {
  const family = families().find(([, id]) => modelId === id)?.[0];
  if (!family) return [];
  const hardware = device ? legacyDeviceClass(device, catalog.cuda12) : "";
  const build = device && basaltBuild(device);
  const basalt = build ? (device?.unified_memory ? "gb10" : build.device) : "";
  return (catalog.profiles as LocalProfile[]).filter(p => {
    if (p.family !== family || (ctx !== undefined && !supportsWindow(p, ctx, device))) return false;
    if (p.component) {
      const x = extensions[p.component];
      if (!x || x.engine !== p.engine) return false;
      if (x.api === 2) return p.devices.length === 1 && p.devices[0] === x.device.kind &&
        p.contexts.every(c => x.contexts.includes(c)) && (p.features ?? []).every(f => x.features.includes(f)) &&
        (!device || !!matchTarget(device, x.device));
      return x.api === 1 && (!device || (!!hardware && p.devices.includes(hardware) &&
        x.cc.includes(device.cc_major * 10 + device.cc_minor)));
    }
    return (p.engine === "strata" || p.engine === "basalt") &&
      (!device || (!!hardware && p.devices.includes(p.engine === "basalt" ? basalt : hardware)));
  });
}

export function localContexts(modelId: string, quant = "", device?: Device): number[] {
  const profiles = localProfiles(modelId, device);
  const tiers = [...new Set(profiles.flatMap(p => p.contexts))].sort((a, b) => a - b);
  return tiers.filter(t => profiles.some(p => (!quant || p.quant === quant) && supportsWindow(p, t, device)));
}

function variant(p: LocalProfile): ModelVariant {
  const [main, ...dependencies] = packageAssets(p);
  const parts = dependencies.filter(f => f.repo === main.repo && f.revision === main.revision);
  return {
    quant: p.quant, localProfile: p,
    localDependencies: dependencies.filter(f => !parts.includes(f)),
    gguf: main.file, revision: main.revision, repo: main.repo, sha256: main.sha256,
    layer_weight_bytes: main.bytes + parts.reduce((total, file) => total + file.bytes, 0),
    shared_weight_bytes: 0,
    parts: parts.map(({ file, bytes, sha256 }) => ({ file, bytes, sha256 })),
  };
}

export function localManifests(device?: Device, ctx?: number): ModelManifest[] {
  const models: ModelManifest[] = [];
  for (const [family, id] of families()) {
    const model = catalog.models[family as keyof typeof catalog.models] as
      (typeof catalog.models)[keyof typeof catalog.models] & { license: string };
    if (!model || model.id !== id) continue;
    const variants = localProfiles(id, device, ctx).map(variant);
    const v = variants[0];
    if (!v) continue;
    models.push({
      ...model, n_layers: model.n_layers ?? 0, n_embd: model.n_embd ?? 0,
      n_vocab: model.n_vocab ?? 0, hc_streams: model.hc_streams ?? 0, backend: "local", available: true, deployment: "single-node",
      catalogOrigin: catalogId, arch: model.family, split: { boundary_multiple: 1 },
      context_max: Math.max(...localContexts(id, "", device)),
      kv: { kind: "local", bytes_per_token_per_layer: 0 }, overhead_base_bytes: 0,
      layer_weight_bytes: v.layer_weight_bytes, shared_weight_bytes: v.shared_weight_bytes,
      default_quant: v.quant, default_gguf: v.gguf, variants,
      sources: [{ repo: v.repo, quant: v.quant }], chat_template: "embedded",
    });
  }
  return models;
}

export interface LocalSelection extends NativePlan {
  profile: LocalProfile;
  plan: PlannerPlan;
  basis: string;
}

/** Historical selection replay only. Desktop startup and all deployment
 * decisions must use the native deployment IPC and its pinned review. */
export async function selectLocalPackage(modelId: string, quant: string, ctx: number,
  device: ProbeJson, caps: Caps, performance?: PerformanceInput): Promise<LocalSelection> {
  const profiles = localProfiles(modelId, device, ctx).filter(p =>
    (!quant || p.quant === quant) && (!caps.allowedPackageKeys || caps.allowedPackageKeys.includes(p.key)));
  if (!knownLocalModel(modelId) || !profiles.length) throw new Error("NO_COMPATIBLE_PACKAGE");
  const token = catalogId;
  const rows = await preflight(modelId, quant, ctx, device, caps);
  if (token !== catalogId) throw new Error("SELECTION_CHANGED");
  if (!rows && profiles.some(p => p.component)) throw new Error("COMPONENT_REVIEW");
  if (rows?.some(row => (row?.cc !== undefined && row.cc !== device.cc_major * 10 + device.cc_minor) ||
      (row?.deviceFingerprint !== undefined && row.deviceFingerprint !== device.inventory?.fingerprint)))
    throw new Error("DEVICE_CHANGED");
  // A successful native enumeration uses a fresh hardware snapshot. Never
  // recreate a package omitted from it using the earlier desktop probe.
  const enumerated = rows ? profiles.filter(p => rows.some(r => r?.key === p.key)) : profiles;
  const candidates = enumerated.map(profile => {
    const matches = rows?.filter(row => row?.key === profile.key) ?? [];
    const result = normalizePlan(profile.key, matches, ctx, device, caps);
    return { ...result, profile };
  });
  // Bundled observations are independent of the live plan. Until an
  // accepted paired cohort exists, fall back to scoped hints only.
  const database: Pick<PerformanceInput, "records"> & { workload: PerformanceInput["workload"] | null } =
    evidence as Pick<PerformanceInput, "records"> & { workload: PerformanceInput["workload"] | null };
  const allowCatalogHints = !performance;
  const hardware = database.workload && performanceDevice(device);
  // A mix for a different device, context or model must not suppress
  // independent catalog hints for this selection.
  if (allowCatalogHints && database.workload && hardware && database.records.some(r =>
    r && r.device === hardware && r.ctx === ctx && candidates.some(c => c.key === r.packageId))) {
    const bindings = Object.fromEntries(candidates.flatMap(c =>
      c.buildSha256 && c.configurationSha256
        ? [[c.key, { buildSha256: c.buildSha256, configurationSha256: c.configurationSha256,
          placementSha256: c.placementSha256, installed: c.installed }]] : []));
    performance = { ...database, workload: database.workload, bindings };
  }
  const pick = rankPackages(candidates, device, caps, ctx, performance, allowCatalogHints);
  // A missing competitor can still change the automatic choice. Keep the
  // actual first-pass verdict while the desktop fills the missing ranges.
  const metadataPending = caps.localOnly && rows?.some(row => row?.metadataPending &&
    enumerated.some(p => p.key === row.key));
  return metadataPending ? { ...pick, metadataPending: true } : pick;
}
