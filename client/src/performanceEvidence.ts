import { catalog } from "./distribution";
import type { Caps } from "./autoModel";
import type { LocalProfile, LocalSelection } from "./localModels";
import type { ProbeJson } from "./types";

export interface Workload {
  inputTokens: number;
  outputTokens: number;
  concurrency: number;
  cache: "cold" | "warm" | "hit";
  // Optional reference prefix length for distinguishing partial and
  // nearly full restores. Missing is different from a measured zero.
  cachedTokens?: number;
  path: "desktop" | "local-api" | "engine";
  corpusSha256: string;
}

export interface RuntimeBinding {
  buildSha256: string;
  // Digest of effective settings including KV, draft and template. The
  // additional placement binding describes allocations, not measured I/O.
  configurationSha256: string;
  placementSha256?: string;
  installed?: boolean;
}

export interface PerformanceRecord {
  source: "production" | "research";
  comparisonId: string;
  measuredAt: string;
  device: string;
  packageId: string;
  // Extended records are consumed by the native selector. A v1 observer
  // does not have the host's complete component or chosen-target receipt.
  runtimeSha256?: string;
  targetId?: string;
  modelId?: string;
  runtimeTarget?: string;
  requiredFeatures?: readonly string[];
  quality?: {
    taskSetSha256: string;
    completion: boolean;
    tools: boolean;
    format: boolean;
    longInput: boolean;
  };
  quant: string;
  assets: readonly string[];
  buildSha256: string;
  configurationSha256: string;
  placementSha256?: string;
  ctx: number;
  maxVramMb: number;
  maxRamMb: number;
  workload: Workload;
  samples: number;
  failures: number;
  stable: boolean;
  ttftP50Ms: number;
  e2eP50Ms: number;
  e2eP95Ms: number;
  // Measured uncertainty of the median in this comparison.
  uncertaintyMs: number;
}

export interface PerformanceInput {
  // The trusted performance catalog can describe a mix of requests for
  // the next service lifetime. Weights are frequencies, not sample counts.
  workload: Workload | { mix: readonly { workload: Workload; requests: number }[] };
  // Live identities come from the manager independently of benchmark data.
  bindings: Readonly<Partial<Record<string, RuntimeBinding>>>;
  records: readonly PerformanceRecord[];
}

const digest = (s: string) => typeof s === "string" && /^[a-f0-9]{64}$/.test(s);
const positive = (n: number) => Number.isFinite(n) && n > 0;

// No hostnames, paths, request bodies or persistent hardware identifiers.
export function performanceDevice(d: ProbeJson): string | null {
  // The legacy tuple cannot distinguish two macOS builds with the same
  // ProductVersion. Only native, full-inventory comparisons cover Metal.
  if (d.os === "macos") return null;
  if (!d.gpu_name || !d.driver_version || !positive(d.vram_total) || !positive(d.ram_total) ||
      !positive(d.cpu_count)) return null;
  return JSON.stringify([d.os, d.gpu_name, d.cc_major, d.cc_minor, d.driver_version,
    d.unified_memory, d.vram_total, d.ram_total, d.cpu_count, d.memory_bus_bits, d.memory_clock_max_mhz]);
}

export function performanceAssets(profile: LocalProfile): string[] {
  return profile.files.map(key => {
    const a = catalog.assets[key as keyof typeof catalog.assets];
    return a.revision + "/" + a.sha256;
  });
}

function workloadKey(w: Workload, ctx: number) {
  if (!w || !digest(w.corpusSha256) || !["cold", "warm", "hit"].includes(w.cache) ||
      !["desktop", "local-api", "engine"].includes(w.path) ||
      ![w.inputTokens, w.outputTokens, w.concurrency].every(n => Number.isSafeInteger(n) && n > 0) ||
      w.inputTokens + w.outputTokens > ctx) return;
  const cached = w.cachedTokens;
  if (cached !== undefined && (!Number.isSafeInteger(cached) || cached < 0 || cached > w.inputTokens ||
      (cached > 0) !== (w.cache === "hit"))) return;
  return JSON.stringify([w.path, w.concurrency, w.inputTokens, w.outputTokens, w.cache, cached, w.corpusSha256]);
}

function requestWeights(plan: PerformanceInput["workload"], ctx: number) {
  if (!plan || typeof plan !== "object") return;
  const mix = "mix" in plan ? plan.mix : [{ workload: plan, requests: 1 }];
  if (!Array.isArray(mix) || !mix.length) return;
  const weights = new Map<string, number>();
  let count = 0;
  for (const item of mix) {
    const key = item && workloadKey(item.workload, ctx);
    if (!key || weights.has(key) || !Number.isSafeInteger(item.requests) || item.requests <= 0 ||
        item.workload.path !== mix[0].workload.path ||
        item.workload.concurrency !== mix[0].workload.concurrency) return;
    count += item.requests;
    weights.set(key, item.requests);
  }
  if (!Number.isSafeInteger(count)) return;
  for (const [key, requests] of weights) weights.set(key, requests / count);
  return weights;
}

type Candidate = Omit<LocalSelection, "basis">;

// Only compare complete paired groups. A fast result for one package cannot
// establish superiority over an unmeasured peer. Never pool runs or paths.
export function measuredChoice(candidates: Candidate[], device: ProbeJson, caps: Caps,
  ctx: number, input: PerformanceInput): LocalSelection | undefined {
  return compareGroup(candidates.filter(c => c.status === "estimated"), device, caps, ctx, input);
}

// Some Strata fits describe placement but cannot certify startup. A paired
// result may refine ranking only. Keep every field of the original plan,
// including the unknown status and the full-package check at launch.
export function measuredEnginePair(base: Candidate, peer: Candidate, device: ProbeJson,
  caps: Caps, ctx: number, input: PerformanceInput): LocalSelection | undefined {
  if (caps.maxVramMb || caps.maxRamMb || base.status !== "estimated" ||
      base.profile.family !== peer.profile.family || base.profile.engine === peer.profile.engine ||
      (base.installed && !peer.installed)) return;
  const fits = (c: Candidate) => !c.profile.component && !c.profile.adapterFamily && !c.profile.parameters &&
    c.effectiveContext === ctx && !!c.buildSha256 && !!c.configurationSha256 &&
    c.gpuBytes !== null && c.gpuBytes > 0 && (device.unified_memory
      ? c.gpuBytes <= device.ram_usable && c.ramBytes === null
      : c.gpuBytes <= device.vram_usable && c.ramBytes !== null && c.ramBytes <= device.ram_usable);
  if (!fits(base) || !fits(peer)) return;
  if (peer.status !== "estimated") {
    if (peer.status !== "unknown" || !peer.reference || peer.profile.engine !== "strata") return;
    const muse = peer.profile.family === "muse" && peer.reason === "MUSE_COARSE_FIT" &&
      !peer.diskOffload && peer.ssdBytes === 0 && (!peer.cpuWork || peer.cpuWork === "selector") &&
      (device.unified_memory || !peer.hybrid);
    const flash = peer.profile.family === "flash" && !peer.cpuWork &&
      peer.reason === (device.unified_memory ? "FLASH_UNIFIED" : "FLASH_PARTIAL_FIT") &&
      peer.expertDiskBytes === 0 && peer.tableDiskBytes !== null && peer.tableDiskBytes === peer.ssdBytes &&
      !!peer.placementSha256;
    if (!muse && !flash) return;
  }
  return compareGroup([base, peer], device, caps, ctx, input);
}

function compareGroup(eligible: Candidate[], device: ProbeJson, caps: Caps,
  ctx: number, input: PerformanceInput): LocalSelection | undefined {
  const hardware = performanceDevice(device);
  const weights = requestWeights(input.workload, ctx);
  if (!hardware || eligible.length < 2 || !weights ||
      new Set(eligible.map(c => c.key)).size !== eligible.length ||
      eligible.some(c => c.profile.family !== eligible[0].profile.family ||
        c.profile.component || c.profile.adapterFamily || c.profile.parameters)) return;
  type Arm = { record: PerformanceRecord; scenario: string; weight: number };
  const groups = new Map<string, Arm[]>();
  for (const r of input.records) {
    if (!r || typeof r.comparisonId !== "string" || !r.comparisonId || !Number.isFinite(Date.parse(r.measuredAt)) ||
        (r.source !== "production" && r.source !== "research") ||
        r.device !== hardware || r.ctx !== ctx || r.maxVramMb !== caps.maxVramMb ||
        r.maxRamMb !== caps.maxRamMb) continue;
    const scenario = workloadKey(r.workload, ctx);
    const weight = scenario && weights.get(scenario);
    if (!scenario || !weight) continue;
    const candidate = eligible.find(c => c.key === r.packageId && c.profile.quant === r.quant);
    const binding = input.bindings[r.packageId];
    if (!candidate || !binding ||
        // The legacy replay has no application capability contract.
        (r.requiredFeatures !== undefined && (!Array.isArray(r.requiredFeatures) ||
          r.requiredFeatures.length > 1 || r.requiredFeatures.some(f => f !== "text"))) ||
        r.runtimeSha256 !== undefined || r.targetId !== undefined ||
        (r.runtimeTarget !== undefined && r.runtimeTarget !== device.runtime_target) ||
        (r.modelId !== undefined && r.modelId !== catalog.models[candidate.profile.family as keyof typeof catalog.models]?.id) ||
        (r.quality !== undefined && (!r.quality || !digest(r.quality.taskSetSha256) ||
          ![r.quality.completion, r.quality.tools, r.quality.format, r.quality.longInput].every(b => b === true))) ||
        // A host allocation needs its own placement proof even when the
        // planner omits the optional SSD breakdown and hybrid flag.
        ((candidate.hybrid || candidate.cpuWork || candidate.diskOffload ||
          candidate.kind === "cpu" || (candidate.ramBytes ?? 0) > 0 ||
          candidate.placementSha256 !== undefined || binding.placementSha256 !== undefined ||
          r.placementSha256 !== undefined) &&
         (!candidate.placementSha256 || !digest(candidate.placementSha256) ||
          candidate.placementSha256 !== binding.placementSha256 || candidate.placementSha256 !== r.placementSha256)) ||
        (candidate.buildSha256 !== undefined && candidate.buildSha256 !== binding.buildSha256) ||
        (candidate.configurationSha256 !== undefined && candidate.configurationSha256 !== binding.configurationSha256) ||
        !digest(binding.buildSha256) || !digest(binding.configurationSha256) ||
        r.buildSha256 !== binding.buildSha256 || r.configurationSha256 !== binding.configurationSha256 ||
        JSON.stringify(r.assets) !== JSON.stringify(performanceAssets(candidate.profile))) continue;
    const key = JSON.stringify([r.source, r.comparisonId]);
    const group = groups.get(key) ?? [];
    group.push({ record: r, scenario, weight });
    groups.set(key, group);
  }

  // Exactly one qualified arm per package AND scenario in one comparison.
  // A missing cold run cannot be replaced by another fast cache hit.
  const complete = [...groups.values()].filter(group => group.length === eligible.length * weights.size &&
    new Set(group.map(a => a.record.quality?.taskSetSha256)).size === 1 &&
    new Set(group.map(a => JSON.stringify([a.record.packageId, a.scenario]))).size === group.length &&
    group.every(({record: r}) => Number.isSafeInteger(r.samples) && r.samples >= 5 && r.failures === 0 &&
      r.stable === true && positive(r.e2eP50Ms) && positive(r.ttftP50Ms) && r.ttftP50Ms <= r.e2eP50Ms &&
      Number.isFinite(r.e2eP95Ms) && r.e2eP50Ms <= r.e2eP95Ms &&
      Number.isFinite(r.uncertaintyMs) && r.uncertaintyMs >= 0));
  const oldest = (group: Arm[]) => group.reduce((n, a) => Math.min(n, Date.parse(a.record.measuredAt)), Infinity);
  complete.sort((a, b) => Number(b[0].record.source === "production") - Number(a[0].record.source === "production")
    || oldest(b) - oldest(a));
  const group = complete[0];
  if (!group) return;
  // E2E already includes prefill / restore, draft verification and delivery.
  // Weighted per-scenario percentiles are cost scores, not pooled percentiles.
  const scores = eligible.map(candidate => {
    const arms = group.filter(a => a.record.packageId === candidate.key);
    const cost = (metric: "e2eP50Ms" | "e2eP95Ms" | "ttftP50Ms" | "uncertaintyMs") =>
      arms.reduce((s, a) => s + a.weight * a.record[metric], 0);
    return { candidate, typical: cost("e2eP50Ms"), tail: cost("e2eP95Ms"), first: cost("ttftP50Ms"),
      error: cost("uncertaintyMs"), installed: Number(input.bindings[candidate.key]?.installed === true),
      samples: arms.reduce((n, a) => Math.min(n, a.record.samples), Infinity) };
  });
  // Match native replay. Wide uncertainty around the fastest median must
  // not make two mutually disjoint alternatives tie on tail latency.
  const earliestUpper = scores.reduce((upper, r) => Math.min(upper, r.typical + r.error), Infinity);
  const peers = scores.filter(r => r.typical - r.error <= earliestUpper);
  peers.sort((a, b) => a.tail - b.tail || a.first - b.first || b.installed - a.installed ||
    b.samples - a.samples || a.typical - b.typical ||
    (a.candidate.key < b.candidate.key ? -1 : a.candidate.key > b.candidate.key ? 1 : 0));
  const best = peers[0], { source, comparisonId } = group[0].record;
  const sample = weights.size > 1 ? "/mix=" + weights.size + "/min-n=" : "/n=";
  return { ...best.candidate, basis: source + ":" + comparisonId + sample + best.samples };
}
