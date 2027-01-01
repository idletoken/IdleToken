import { catalogId } from "./distribution";
import { invoke } from "@tauri-apps/api/core";
import type { ProbeJson } from "./types";
import type { NativePlan } from "./plannerBackend";

export interface Caps {
  maxVramMb: number;
  maxRamMb: number;
  modelDir?: string;
  /** Desktop first pass. Do not wait on uncached remote metadata. */
  localOnly?: boolean;
  // Optional stricter quality or capability policy, by exact package.
  allowedPackageKeys?: readonly string[];
}

// V1 recording replay only. The desktop delegates an entire intent to the
// native deployment transaction. Never fan out this single-model helper.
// Only consecutive identical requests may share a run (A → B → A).
let pending: { key: string; run: Promise<NativePlan[] | null> } | undefined;
export function preflight(modelId: string, quant: string, ctx: number, device: ProbeJson, caps: Caps) {
  const { maxVramMb, maxRamMb } = caps;
  if (![maxVramMb, maxRamMb].every(n => Number.isSafeInteger(n) && n >= 0 && n <= 0x7fffffff))
    throw new Error("INVALID_RESOURCE_LIMIT");
  const args = { ...(catalogId === "bundled" ? {} : { catalogId }), modelId, quant, ctx, maxVramMb, maxRamMb,
    ...(caps.modelDir ? { modelDir: caps.modelDir } : {}), ...(caps.localOnly ? { localOnly: true } : {}) };
  const key = JSON.stringify([args, device]);
  if (pending?.key === key) return pending.run;
  const run = invoke<NativePlan[]>("local_preflight", args)
    .then(rows => {
      if (!Array.isArray(rows)) throw new Error("PREFLIGHT_INVALID");
      return rows;
    }, error => {
      // Only a known estimator outage leaves requirements unknown. Never
      // convert a new native refusal into permission to infer alternatives.
      const message = error instanceof Error ? error.message : String(error);
      if (message === "PLAN_UNAVAILABLE" || message === "PLAN_TIMEOUT" || message === "offline") return null;
      throw new Error(message);
    })
    .finally(() => {
      if (pending?.run === run) pending = undefined;
    });
  pending = { key, run };
  return run;
}
