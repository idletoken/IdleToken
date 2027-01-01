import type { PlannerPlan } from "./models";
import type { Caps } from "./autoModel";
import type { DeviceKind, ProbeJson } from "./types";

export interface NativePlan {
  key: string;
  cc?: number;
  targetId?: string;
  kind?: DeviceKind;
  deviceFingerprint?: string;
  features?: string[];
  limitsEnforced?: boolean;
  status: "estimated" | "unknown" | "blocked";
  reason: string;
  gpuBytes: number | null;
  ramBytes: number | null;
  ssdBytes?: number | null;
  tableDiskBytes?: number | null;
  expertDiskBytes?: number | null;
  expertTotalBytes?: number | null;
  expertGpuBytes?: number | null;
  cpuWork?: "selector" | "ffn" | "ffn+selector" | "experts";
  reference?: boolean;
  effectiveContext: number | null;
  hybrid?: boolean;
  diskOffload?: boolean;
  installed?: boolean;
  prepared?: boolean;
  componentStatus?: import("./setupPlan").ComponentStatus;
  metadataPending?: boolean;
  buildSha256?: string;
  configurationSha256?: string;
  placementSha256?: string;
}

function bytes(n: number | null | undefined) {
  return typeof n === "number" && Number.isSafeInteger(n) && n >= 0 ? n : null;
}

export function normalizePlan(key: string, matches: NativePlan[], ctx: number, device: ProbeJson, caps: Caps) {
  const row = matches.length === 1 ? matches[0] : undefined;
  const candidates = row?.targetId && device.inventory?.devices.filter(t => t.targetId === row.targetId);
  const target = candidates && candidates.length === 1 ? candidates[0] : undefined;
  const cpu = row?.kind === "cpu";
  const unified = !cpu && (target ? target.memoryPool === "host" : device.unified_memory);
  const gpuBytes = bytes(row?.gpuBytes);
  // The manager has already collapsed UMA allocations into gpuBytes.
  const ramBytes = unified ? null : bytes(row?.ramBytes);
  const effectiveContext = bytes(row?.effectiveContext);
  let status: NativePlan["status"] = row?.status === "blocked" || row?.status === "estimated"
    ? row.status : "unknown";
  let reason = row?.reason || (matches.length ? "PREFLIGHT_INVALID" : "PREFLIGHT_UNAVAILABLE");
  if (matches.length > 1 && matches.some(r => r.status === "blocked")) status = "blocked";
  if ((row?.targetId || row?.kind || row?.deviceFingerprint) &&
      (!target || target.kind !== row.kind || !/^[a-f0-9]{64}$/.test(row.deviceFingerprint ?? "") ||
        row.deviceFingerprint !== device.inventory?.fingerprint)) {
    status = "blocked";
    reason = "DEVICE_CHANGED";
  }
  if (status !== "blocked" && effectiveContext !== null && effectiveContext !== ctx) {
    status = "blocked";
    reason = "CONTEXT_MISMATCH";
  }
  // Only a native plan can establish a hard conflict. Never add the two
  // numbers on a unified device or reject a coarse estimate.
  if (status === "estimated") {
    const host = unified ? gpuBytes : ramBytes;
    if ((caps.maxVramMb && gpuBytes !== null && gpuBytes > caps.maxVramMb * 1048576) ||
        (caps.maxRamMb && host !== null && host > caps.maxRamMb * 1048576)) {
      status = "blocked";
      reason = "RESOURCE_LIMIT";
    } else if (target && (caps.maxVramMb || caps.maxRamMb) && !row?.limitsEnforced) {
      status = "blocked";
      reason = "RESOURCE_LIMIT_UNSUPPORTED";
    } else if ((cpu ? row?.gpuBytes !== null || !ramBytes : !gpuBytes) ||
        (target && unified && row?.ramBytes !== null) ||
        (!unified && ramBytes === null) || effectiveContext === null || !row?.reason) {
      status = "unknown";
      reason = "PREFLIGHT_INCOMPLETE";
    }
  }
  const ssdBytes = bytes(row?.ssdBytes);
  const table = bytes(row?.tableDiskBytes);
  const experts = bytes(row?.expertDiskBytes);
  const total = bytes(row?.expertTotalBytes);
  const hot = bytes(row?.expertGpuBytes);
  const coverage = total !== null && total > 0 && hot !== null && hot <= total &&
    gpuBytes !== null && hot <= gpuBytes;
  const consistent = (table ?? 0) + (experts ?? 0) === ssdBytes;
  const diskOffload = row?.diskOffload === true || (ssdBytes ?? 0) > 0;
  const cpuWork = row?.cpuWork && ["selector", "ffn", "ffn+selector", "experts"].includes(row.cpuWork)
    ? row.cpuWork : undefined;
  const hybrid = row?.hybrid === true || diskOffload || (!!cpuWork && cpuWork !== "selector");
  // Legacy numeric fields are unavailable when requirementsComplete is false.
  // The resource card can still read the individual nullable values above.
  const gpu = gpuBytes ?? NaN;
  const ram = ramBytes ?? (unified ? 0 : NaN);
  const plan: PlannerPlan = {
    kind: status === "blocked" ? 2 : 0, mode: status === "blocked" ? 0 : hybrid ? 2 : 1,
    hybrid, nCpuMoe: 0, estimated: true, requirementsComplete: status === "estimated",
    gpuNeedBytes: gpu, ramNeedBytes: ram, budgetGpuNeedBytes: gpu, budgetRamNeedBytes: ram,
    expertLayoutExact: false, engramTableBytes: 0, engramHostRamBytes: 0,
    engramTableLocal: false, engramTableHost: false, engramLayoutExact: false,
    engramLayoutEstimated: false, why: reason,
    nodes: [{ index: 0, label: device.hostname, gpu, ram, vramUsable: device.vram_usable }],
  };
  return { key, status, reason, gpuBytes, ramBytes, ssdBytes,
    targetId: row?.targetId, deviceFingerprint: row?.deviceFingerprint, kind: row?.kind,
    features: row?.features, limitsEnforced: row?.limitsEnforced,
    expertTotalBytes: coverage ? total : null, expertGpuBytes: coverage ? hot : null,
    tableDiskBytes: consistent ? table : null, expertDiskBytes: consistent ? experts : null,
    cpuWork, reference: row?.reference === true, placementSha256: row?.placementSha256,
    effectiveContext, hybrid, diskOffload, plan,
    installed: row?.installed === true, prepared: row?.prepared === true,
    componentStatus: row?.componentStatus?.ready ? row.componentStatus : undefined,
    buildSha256: row?.buildSha256, configurationSha256: row?.configurationSha256 };
}
