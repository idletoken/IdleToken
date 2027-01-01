import { invoke } from "@tauri-apps/api/core";
import { targetLocalName, type LocalModelAsset, type ModelAsset, type ModelAssetKind } from "./weights";

export type DeployMode = "local" | "cluster";
export type Preflight = {
  available: number | null;
  temporaryAvailable: number | null;
  temporaryError: string | null;
  sameVolume?: boolean | null;
  diskError: string | null;
  portAvailable: boolean;
  alternative: number | null;
  portError: string | null;
};
export type BundleEstimate = {
  prepareBytes: number;
  temporaryBytes: number;
  requiredBytes: number;
  bytes: number;
  remaining: number;
  restart: number;
  files: number;
  verified: boolean;
  missing: number;
  unverified: number;
  partial: number;
  items: { kind: ModelAssetKind; count: number; remaining: number }[];
};
export type ComponentStatus = {
  ready: boolean;
  remaining: number;
  restart: number;
  installedBytes: number;
  requiredBytes: number;
  available: number | null;
  sameModelVolume: boolean | null;
  sameTempVolume: boolean | null;
};
type FileSpec = [string, number, string];
function fileSpecs({ target }: ModelAsset): FileSpec[] {
  return [
    [targetLocalName(target), target.expectBytes, target.sha256],
    ...target.parts.map((p): FileSpec => [p.saveAs ?? p.file, p.bytes ?? 0, p.sha256 ?? ""]),
  ];
}

/** Manifest sizes can be lower bounds. Use per-file resume points and show
 * the worst case as well as the expected transfer before authorizing it. */
export function estimateBundle(assets: LocalModelAsset[], prepared = false): BundleEstimate {
  const estimate: BundleEstimate = {
    prepareBytes: 0, temporaryBytes: 0, requiredBytes: 0,
    bytes: 0, remaining: 0, restart: 0, files: 0, verified: assets.length > 0,
    missing: 0, unverified: 0, partial: 0, items: [],
  };
  for (const asset of assets) {
    estimate.prepareBytes += asset.prepareBytes ?? 0;
    estimate.temporaryBytes += asset.temporaryBytes ?? 0;
    const files = fileSpecs(asset);
    let remaining = 0;
    files.forEach(([, bytes], index) => {
      const state = asset.members?.[index];
      const complete = state?.complete ?? asset.complete;
      const verified = complete && (state?.verified ?? asset.verified);
      const resume = complete ? 0 : Math.max(0, state?.partial_bytes ?? state?.have_bytes ?? 0);
      estimate.files++;
      estimate.bytes += bytes;
      if (!verified) {
        estimate.verified = false;
        estimate.restart += bytes;
        if (complete) estimate.unverified++;
        else {
          estimate.missing++;
          if (resume && resume <= bytes) estimate.partial++;
          remaining += resume <= bytes ? bytes - resume : bytes;
        }
      }
    });
    estimate.remaining += remaining;
    estimate.items.push({ kind: asset.kind, count: files.length, remaining });
  }
  if (prepared && estimate.verified) estimate.prepareBytes = estimate.temporaryBytes = 0;
  estimate.requiredBytes = estimate.remaining + estimate.prepareBytes;
  return estimate;
}

/** Count preparation once on a shared volume. Unknown capacities remain
 * visible as probe errors and do not become false zero-space failures. */
export function diskGap(estimate: BundleEstimate, report: Preflight, components?: ComponentStatus): number {
  const { requiredBytes, temporaryBytes } = estimate;
  const model = requiredBytes - temporaryBytes;
  const together = report.sameVolume === true;
  const withModel = components?.sameModelVolume === true;
  const withTemp = components?.sameTempVolume === true;
  const short = (need: number, free?: number | null) => Math.max(0, need - (free ?? Infinity));
  // Compressed component files are discarded before weights start. Count
  // the peak of the two phases on each physical volume, never their sum.
  if (components && (withModel || withTemp)) {
    const shared = together ? requiredBytes : withModel ? model : temporaryBytes;
    const free = Math.min(components.available ?? Infinity,
      withModel || together ? report.available ?? Infinity : Infinity,
      withTemp || together ? report.temporaryAvailable ?? Infinity : Infinity);
    const other = together ? 0 : withModel ? short(temporaryBytes, report.temporaryAvailable)
      : short(model, report.available);
    return short(Math.max(components.requiredBytes, shared + components.installedBytes), free) + other;
  }
  const missing = together ? short(requiredBytes, report.available ?? report.temporaryAvailable)
    : short(model, report.available) + short(temporaryBytes, report.temporaryAvailable);
  return missing + (components ? short(components.requiredBytes, components.available) : 0);
}

/** One bounded retry of a read-only probe. Never change a port, register a
 * machine or start a transfer in the background. */
export async function checkDeployment(dir: string, port: number): Promise<Preflight> {
  const valid = Number.isInteger(port) && port > 0 && port <= 65535;
  const check = () => invoke<Preflight>("deployment_check", { dir, port: valid ? port : 0 });
  try { return await check(); } catch { return check(); }
}
