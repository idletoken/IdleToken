import type { ServicePin } from "./localHealth";
import type { LocalIntentSettings } from "./localIntent";
import type { NativePlan } from "./plannerBackend";

const phases = ["idle", "selecting", "preparing", "checking", "downloading", "verifying",
  "starting", "validating", "ready", "cancelling", "cancelled", "stopping", "failed"] as const;
export type DeploymentPhase = typeof phases[number];

export interface DeploymentStatus {
  jobId: number;
  attemptId: number;
  revision: number;
  phase: DeploymentPhase;
  pid?: number | null;
  pin?: ServicePin | null;
  plan?: NativePlan | null;
  doneBytes?: number;
  totalBytes?: number;
  metadataGapBytes?: number;
  error?: string | null;
}

export interface ServiceInstance {
  jobId: number;
  attemptId: number;
  pid: number;
}

// An automatic recovery can keep the job, address and model unchanged.
// Never forward a stale binding, a partial report or the whole deployment.
export function serviceInstance(status?: DeploymentStatus | null): ServiceInstance | null {
  if (!status || status.phase !== "ready" || !status.pid || !validStatus(status)) return null;
  return { jobId: status.jobId, attemptId: status.attemptId, pid: status.pid };
}

export interface DeploymentPreview {
  pin: ServicePin;
  plan: NativePlan;
  remaining: number;
  restart: number;
  gap: number;
  volumeGaps?: { model: number; data: number; mounted: number[] };
  available: number | null;
  basis: string;
}

export function isIdle(phase: DeploymentPhase) {
  return phase === "idle" || phase === "failed" || phase === "cancelled";
}

// Only a definite refusal disables an explicit start. Missing measurements,
// offline metadata and a transient inspection failure can be retried by the
// host during startup. None of these hints can authorize a transfer.
const deniedPreviews = new Set([
  "API_TOKEN_REQUIRED", "NO_COMPATIBLE_PACKAGE", "UNSUPPORTED_DEVICE", "PORT_IN_USE",
  "CONFIG_UNSUPPORTED", "DEVICE_CHANGED", "AMBIGUOUS_DEVICE", "CONTEXT_MISMATCH", "RESOURCE_LIMIT",
  "PLAN_MISMATCH", "CAPABILITY_MISMATCH", "DRIVER_UPDATE_REQUIRED",
  "DISK_SPACE", "DISK_UNAVAILABLE", "DISTRIBUTION_REVOKED", "DISTRIBUTION_EXPIRED",
  "WEIGHTS_FILE_CONFLICT",
]);
export function previewDenied(issue: unknown) {
  return deniedPreviews.has(issue instanceof Error ? issue.message : String(issue));
}

export function metadataGap(reason: unknown): number | undefined {
  if (!reason || typeof reason !== "object") return;
  const { code, metadataGapBytes } = reason as Record<string, unknown>;
  if (code === "DISK_SPACE" && Number.isSafeInteger(metadataGapBytes)
      && typeof metadataGapBytes === "number" && metadataGapBytes > 0) return metadataGapBytes;
}

const count = (n: unknown): n is number => typeof n === "number" && Number.isSafeInteger(n) && n >= 0;
// Match identifiers accepted by the signed desktop catalog, including the
// additional 63-byte field bound and lowercase model ID requirement.
const identifier = (value: unknown): value is string => typeof value === "string" &&
  /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}$/.test(value) && !["constructor", "prototype"].includes(value);

export function validPin(pin?: ServicePin | null): pin is ServicePin {
  return !!pin && identifier(pin.packageKey) && identifier(pin.quant) && typeof pin.authRequired === "boolean" &&
    count(pin.apiPort) && pin.apiPort > 0 && pin.apiPort <= 65535 &&
    identifier(pin.modelId) && pin.modelId.toLowerCase() === pin.modelId &&
    count(pin.ctxTokens) && pin.ctxTokens > 0;
}

export function validStatus(status: DeploymentStatus) {
  return status && count(status.jobId) && count(status.attemptId) && count(status.revision) &&
    phases.includes(status.phase) && (status.phase === "idle" || status.jobId > 0) &&
    (status.phase !== "ready" || (status.attemptId > 0 && validPin(status.pin) && count(status.pid) && status.pid > 0));
}

// A command and a poll may race. Neither a late reply nor a superseded
// attempt can publish an older selection, undo cancellation or reopen chat.
export function nextStatus(previous: DeploymentStatus | null, next: DeploymentStatus) {
  if (!validStatus(next)) throw new Error("LOCAL_STATUS_INVALID");
  if (!previous || next.jobId > previous.jobId) return next;
  if (next.jobId < previous.jobId || next.attemptId < previous.attemptId ||
      (next.attemptId === previous.attemptId && next.revision <= previous.revision)) return previous;
  // The host still owns the child and the install lock during a delayed OS
  // wait. Acknowledge this transition without ever reopening the service.
  if ((previous.phase === "stopping" || previous.phase === "cancelling") &&
      next.attemptId === previous.attemptId && next.phase === "stopping" &&
      next.error === "PROCESS_STOP_FAILED" && next.pid == null) return next;
  if (previous.phase === "cancelling" || previous.phase === "stopping" || isIdle(previous.phase)) {
    if (!isIdle(next.phase)) return previous;
  }
  return next;
}

export function samePreferences(a: LocalIntentSettings, b: LocalIntentSettings) {
  return a.modelId === b.modelId && a.quant === b.quant && a.ctxTokens === b.ctxTokens &&
    a.apiPort === b.apiPort && a.modelDir === b.modelDir && a.apiToken === b.apiToken &&
    !!a.requireApiToken === !!b.requireApiToken &&
    a.resourcePreset === b.resourcePreset && a.maxVramMb === b.maxVramMb &&
    a.maxRamMb === b.maxRamMb && a.maxTokens === b.maxTokens &&
    a.requiredFeatures.join() === b.requiredFeatures.join() &&
    (Object.keys(a.origins) as (keyof typeof a.origins)[]).every(key => a.origins[key] === b.origins[key]);
}

export function progress(status?: DeploymentStatus | null) {
  if (!status || !["downloading", "preparing", "verifying"].includes(status.phase)) return null;
  const { doneBytes, totalBytes } = status;
  if (!count(totalBytes) || !totalBytes || !count(doneBytes) || doneBytes > totalBytes) return null;
  return { done: doneBytes, total: totalBytes, remaining: totalBytes - doneBytes };
}

// Use observed transfer deltas only. A restart, new total, slow/stalled
// connection or uneven sample suppresses the ETA instead of inventing one.
export function transferClock() {
  let key = "";
  let samples: { at: number; done: number }[] = [];
  return (status: DeploymentStatus, now: number) => {
    const bytes = progress(status);
    if (!bytes || status.phase !== "downloading" || !bytes.remaining) {
      samples = [];
      return;
    }
    const id = [status.jobId, status.attemptId, bytes.total].join("-");
    const last = samples[samples.length - 1];
    if (id !== key || (last && (last.done > bytes.done || now - last.at > 3500))) samples = [];
    key = id;
    if (!samples.length || (last && now - last.at >= 1000 && bytes.done > last.done)) {
      samples.push({ at: now, done: bytes.done });
      if (samples.length > 6) samples.shift();
    }
    if (samples.length < 4) return;
    const rates = samples.slice(1).map((point, i) =>
      (point.done - samples[i].done) / (point.at - samples[i].at));
    if (Math.max(...rates) > 1.7 * Math.min(...rates)) return;
    const first = samples[0], end = samples[samples.length - 1];
    return Math.ceil(bytes.remaining * (end.at - first.at) / (end.done - first.done) / 1000);
  };
}
