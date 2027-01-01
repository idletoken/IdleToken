// Read-only projection for menus. The host independently checks the signed
// runtime, the current device, exact resources and the launch receipt.
import type { ComputeApi, ComputeTarget, DeviceKind, ProbeJson } from "./types";

export interface DeviceRule {
  kind: DeviceKind;
  api: ComputeApi;
  abi: string;
  isa: string[];
  vendor?: string;
  architectures?: string[];
  minDriver?: string;
  minMemoryBytes?: number;
}

export type Extension = {
  engine: string;
  programSha256: string;
  shared: string | null;
} & ({
  api: 1;
  cc: number[];
} | {
  api: 2;
  device: DeviceRule;
  features: string[];
  contexts: number[];
  enforcesLimits?: boolean;
  fixedBuilds?: string[];
});

export type CapabilityProbe = Pick<ProbeJson,
  "os" | "runtime_target" | "cc_major" | "cc_minor" | "unified_memory" | "gpu_vendor" |
  "vram_total" | "vram_usable" | "ram_usable" | "hw_status" | "inventory" | "cuda_device_count" | "driver_version"
> & Partial<Pick<ProbeJson, "ram_total" | "cpu_count">>;

// Numeric components, not string or floating-point comparison. If a floor
// was specified then an unreadable driver is not proof of compatibility.
function meetsDriver(version: string, floor: string) {
  const valid = /^[0-9]{1,5}(?:\.[0-9]{1,5}){0,3}$/;
  if (!valid.test(version) || !valid.test(floor)) return false;
  const actual = version.split(".").map(Number);
  const needed = floor.split(".").map(Number);
  for (let i = 0; i < 4; i++) {
    const delta = (actual[i] ?? 0) - (needed[i] ?? 0);
    if (delta !== 0) return delta > 0;
  }
  return true;
}

export function matchTarget(probe: CapabilityProbe, rule: DeviceRule): ComputeTarget | undefined {
  const inventory = probe.inventory;
  const slug = /^[a-z][a-z0-9_-]{0,39}$/;
  const validBytes = (n: number) => Number.isSafeInteger(n) && n >= 0;
  const abis = probe.os === "macos" ? ["darwin"] : probe.os === "windows" ? ["gnu", "msvc"] :
    probe.os === "linux" ? ["gnu", "musl"] : [];
  if (!inventory || inventory.schema !== 2 || !["x64", "arm64"].includes(inventory.arch) ||
      !abis.includes(inventory.abi) || !/^[a-f0-9]{64}$/.test(inventory.fingerprint) ||
      probe.runtime_target !== probe.os + "-" + inventory.arch || rule.abi !== inventory.abi ||
      !Array.isArray(inventory.isa) || !Array.isArray(inventory.devices) ||
      new Set(inventory.isa).size !== inventory.isa.length ||
      !rule.isa.every(isa => inventory.isa.includes(isa)) ||
      !Number.isSafeInteger(probe.cpu_count) || !probe.cpu_count || probe.cpu_count < 1 || probe.cpu_count > 0xffffffff ||
      !probe.ram_total || !validBytes(probe.ram_total) || !validBytes(probe.ram_usable) ||
      probe.ram_usable > probe.ram_total ||
      inventory.devices.some(t => !t || typeof t.targetId !== "string" || !slug.test(t.targetId) ||
        [t.kind, t.api, t.vendor, t.architecture, t.driver, t.memoryPool].some(s => typeof s !== "string") ||
        !validBytes(t.memoryBytes) || !t.memoryBytes || !validBytes(t.usableBytes) || t.usableBytes > t.memoryBytes) ||
      new Set(inventory.devices.map(t => t.targetId)).size !== inventory.devices.length) return;
  const isa = inventory.arch === "arm64" ? ["neon", "dotprod"] : ["sse2", "avx", "avx2", "fma", "avx512f"];
  if (!inventory.isa.every(k => isa.includes(k))) return;
  const matches = inventory.devices.filter(t => {
    if (t.api !== rule.api || t.kind !== rule.kind || typeof t.memoryPool !== "string" || !slug.test(t.memoryPool) ||
        t.memoryBytes < (rule.minMemoryBytes ?? 0)) return false;
    if (rule.kind === "cpu") return rule.api === "cpu" && t.memoryPool === "host" &&
      t.architecture === inventory.arch && probe.ram_total === t.memoryBytes && probe.ram_usable === t.usableBytes;
    if ((t.kind === "unified" && t.memoryPool !== "host") || (t.kind === "discrete" && t.memoryPool === "host") ||
        (t.memoryPool === "host" && (t.memoryBytes > (probe.ram_total ?? 0) || t.usableBytes > probe.ram_usable))) return false;
    return t.vendor === rule.vendor && rule.architectures?.includes(t.architecture) &&
      (rule.minDriver === undefined || meetsDriver(t.driver, rule.minDriver));
  });
  return matches.length === 1 ? matches[0] : undefined;
}

function legacyTargetMatches(probe: CapabilityProbe) {
  const metal = probe.os === "macos";
  if (!metal && probe.cuda_device_count !== undefined && probe.cuda_device_count !== 1) return false;
  // Flat historical snapshots remain usable in menu replay only. The
  // native host always requires the current inventory for live selection.
  const inventory = probe.inventory;
  if (inventory === undefined) return true;
  const api = metal ? "metal" : "cuda";
  if (!inventory || !Array.isArray(inventory.devices) ||
      inventory.devices.filter(d => d?.api === api).length !== 1) return false;
  const kind = probe.unified_memory ? "unified" : "discrete";
  const target = matchTarget(probe, {
    api, kind, isa: [], abi: inventory.abi, vendor: metal ? "apple" : "nvidia",
    architectures: [metal ? "apple7" : "sm_" + (probe.cc_major * 10 + probe.cc_minor)],
  });
  return target && target.targetId === api + "0" && target.driver === probe.driver_version &&
    target.vendor === probe.gpu_vendor && target.memoryBytes === probe.vram_total &&
    probe.vram_usable <= probe.vram_total && target.memoryPool === (probe.unified_memory ? "host" : "gpu0") &&
    target.usableBytes === (probe.unified_memory ? Math.min(probe.vram_usable, probe.ram_usable) : probe.vram_usable);
}

/** Project existing v1 builds onto their original hardware classes. */
export function legacyDeviceClass(probe: CapabilityProbe, cuda12: { cc: number[]; targets: string[] }) {
  if (probe.hw_status || !legacyTargetMatches(probe)) return "";
  if (probe.os === "macos")
    return probe.unified_memory && (!probe.gpu_vendor || probe.gpu_vendor === "apple") &&
      (!probe.runtime_target || probe.runtime_target === "macos-arm64") && probe.vram_total >= 4 * 2 ** 30
      ? "metal" : "";
  const target = probe.runtime_target ?? probe.os + "-x64";
  if (!["linux-x64", "windows-x64", "linux-arm64"].includes(target) ||
      !target.startsWith(probe.os + "-") || (probe.gpu_vendor && probe.gpu_vendor !== "nvidia") ||
      !(probe.vram_total >= 8_000_000_000)) return "";
  const cc = probe.cc_major * 10 + probe.cc_minor;
  if (cc === 120 || cc === 121) return probe.unified_memory ? "gb10" : "blackwell";
  if (probe.unified_memory) return "";
  if (cc >= 75) return "cuda";
  return cuda12.cc.includes(cc) && target === probe.os + "-x64" && cuda12.targets.includes(target)
    ? "cuda" : "";
}
