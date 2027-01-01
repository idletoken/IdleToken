import type { ClusterStats } from "./clusterStats";
import type { LocalIntentSettings } from "./localIntent";

export type ServicePin = Pick<LocalIntentSettings, "modelId" | "quant" | "ctxTokens" | "apiPort"> &
  { packageKey: string; authRequired: boolean };

export function localReady(running: boolean, pin: ServicePin | null, stats: ClusterStats | null,
  pid: number | null | undefined) {
  return running && !!pin?.packageKey && !!pin.quant && stats?.engine_state === "ready" &&
    !!pid && Number.isSafeInteger(pid) && pid > 0 && stats.pid === pid && stats.api_port === pin.apiPort &&
    stats.package_key === pin.packageKey && stats.model === pin.modelId &&
    stats.ctx_size === pin.ctxTokens && stats.quant === pin.quant;
}

type ReviewGate = {
  pick: { status: "unknown" | "estimated" | "blocked" };
  gap: number;
  report: { portAvailable: boolean };
};

// Estimates are advisory. Explicit incompatibility, capacity and port
// conflicts still prevent a transfer, independently of the download state.
export function launchPermission(review?: ReviewGate) {
  if (!review || review.pick.status === "blocked" || review.gap > 0 ||
      !review.report.portAvailable) return "blocked";
  return "allowed";
}

// A preset or imported discrete-device configuration may contain two limits.
// On unified memory keep the stricter nonzero limit on the single visible slider.
export function singlePoolCaps(caps: { maxVramMb: number; maxRamMb: number }) {
  const { maxVramMb: gpu, maxRamMb: host } = caps;
  return { maxVramMb: gpu && host ? Math.min(gpu, host) : gpu || host, maxRamMb: 0 };
}

export function validApiToken(value: string) {
  return !/[\x00-\x1f\x7f-\x9f]/.test(value) && new TextEncoder().encode(value).length <= 4096;
}

// Match the desktop host's path, API and chat restrictions before transferring
// any files. A relative directory can pass the volume check but cannot launch.
export function localConfigIssue(s: Pick<LocalIntentSettings, "apiPort" | "apiToken" | "requireApiToken" | "maxTokens">,
  dir: string, os: string) {
  if (!Number.isInteger(s.apiPort) || s.apiPort < 1 || s.apiPort > 65535) return "PORT_INVALID";
  if (!Number.isInteger(s.maxTokens) || s.maxTokens < 0 || s.maxTokens > 0x7fffffff)
    return "REPLY_LIMIT_INVALID";
  if (s.requireApiToken && !s.apiToken) return "API_TOKEN_REQUIRED";
  if (!validApiToken(s.apiToken)) return "CREDENTIAL_INVALID";
  if (!dir) return null; // The host resolves and verifies the default folder.
  const path = os === "windows" ? dir.replaceAll("\\", "/") : dir;
  const absolute = os === "windows" ? /^(?:[a-z]:\/|\/\/[^/]+\/[^/]+)/i.test(path) : path.startsWith("/");
  if (!absolute || path.includes("\0") || path.split("/").includes("..")) return "MODEL_FOLDER_INVALID";
  return null;
}

// Never serialize a runtime credential alongside the reloadable service identity.
export function serviceIdentity(settings: Pick<LocalIntentSettings, "modelId" | "quant" | "ctxTokens" | "apiPort">,
  packageKey: string) {
  const { modelId, quant, ctxTokens, apiPort } = settings;
  return { modelId, quant, ctxTokens, apiPort, packageKey };
}

type StorageSnapshot = { available: number | null; temporaryAvailable: number | null };

// Do not lose an existing volume check during a transfer.
export function storageStillReviewed(before: StorageSnapshot, now: StorageSnapshot, temporaryBytes: number) {
  return (before.available == null || now.available != null) &&
    (!temporaryBytes || before.temporaryAvailable == null || now.temporaryAvailable != null);
}
