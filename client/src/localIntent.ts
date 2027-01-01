// Local preferences describe constraints. Only a verified instance identifies
// what is actually running. Neither recommendations nor successful launches
// may silently turn an automatic preference into a user override.
import { singlePoolCaps } from "./localHealth";

const MiB = 1024 ** 2;
/** Single-machine desktop windows. The catalog and native planner narrow
 *  these per package. A saved choice is never silently reduced on upgrade. */
export const CONTEXT_TIERS = [8192, 16384, 32768, 65536, 131072, 262144, 409600, 1048576] as const;
export type ContextTier = (typeof CONTEXT_TIERS)[number];
export const DEFAULT_CONTEXT_TOKENS: ContextTier = 32768;
export const LONG_CONTEXT_TOKENS: ContextTier = 1048576;

export type ResourcePreset = "conservative" | "balanced" | "max" | "custom";
// Fraction of a machine's total the preset lets IdleToken use (max = no cap).
export const PRESET_FRACTION: Record<Exclude<ResourcePreset, "custom">, number> = {
  conservative: 0.5,
  balanced: 0.75,
  max: 1,
};

export type Origin = "auto" | "explicit" | "legacy-preserved";
const originKeys = [
  "modelId", "quant", "ctxTokens", "apiPort", "apiToken", "modelDir", "maxVramMb", "maxRamMb", "maxDecode", "requiredFeatures",
] as const;
export type PreferenceOrigins = Record<typeof originKeys[number], Origin>;
export type RequiredFeature = "vision" | "tools";

export interface LocalIntentSettings {
  modelId: string;
  quant: string;
  ctxTokens: ContextTier;
  apiPort: number;
  apiToken: string;
  requireApiToken?: boolean;
  modelDir: string;
  resourcePreset: ResourcePreset;
  maxVramMb: number;
  maxRamMb: number;
  maxTokens: number;
  requiredFeatures: RequiredFeature[];
  origins: PreferenceOrigins;
}
// The local screen receives only these fields from its enclosing shell.
export function localFields(s: LocalIntentSettings): LocalIntentSettings {
  const { modelId, quant, ctxTokens, apiPort, apiToken, modelDir, resourcePreset,
    maxVramMb, maxRamMb, maxTokens, requiredFeatures, origins } = s;
  return { modelId, quant, ctxTokens, apiPort, apiToken, requireApiToken: s.requireApiToken, modelDir, resourcePreset,
    maxVramMb, maxRamMb, maxTokens, requiredFeatures, origins };
}

export function defaultOrigins(): PreferenceOrigins {
  return Object.fromEntries(originKeys.map(key => [key, "auto"])) as PreferenceOrigins;
}

export function validOrigins(value: unknown): value is PreferenceOrigins {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      Object.keys(value).length !== originKeys.length) return false;
  return originKeys.every(key => ["auto", "explicit", "legacy-preserved"].includes((value as PreferenceOrigins)[key]));
}

// An old explicit token could have disappeared during credential recovery.
// Only an active edit may authorize turning authentication off. Reopening
// stored settings, even from a second window, never replays that decision.
export function hydratedOrigins(origins: PreferenceOrigins, apiToken: string): PreferenceOrigins {
  return !apiToken && origins.apiToken === "explicit"
    ? { ...origins, apiToken: "legacy-preserved" }
    : { ...origins };
}

export function portableOrigins(origins: PreferenceOrigins) {
  const { apiToken: _excluded, ...publicFields } = origins;
  return publicFields;
}

export function validFeatures(value: unknown): value is RequiredFeature[] {
  return Array.isArray(value) && new Set(value).size === value.length &&
    value.every(feature => feature === "vision" || feature === "tools");
}

// Prior to field-specific origins a fresh install used "pending" and some
// versions cached automatic picks. Trust only a cache matching the saved
// model and precision. Unknown formats never discard a saved choice.
function legacyAutomatic(s: Record<string, unknown>) {
  if (s.autoModel === "pending") return { model: true, quant: !s.quant };
  if (typeof s.autoModel === "string" && s.autoModel.startsWith("{")) {
    try {
      const record = JSON.parse(s.autoModel);
      const match = (record.modelId ?? record.model) === s.modelId && record.quant === s.quant &&
        /^[a-f0-9]{64}$/.test(record.policyBuild ?? record.build ?? "");
      return { model: match, quant: match };
    } catch { /* Keep unrecognized old values. */ }
  }
  return { model: false, quant: false };
}

export function migrateOrigins(s: Record<string, unknown>): PreferenceOrigins {
  const old = legacyAutomatic(s);
  const saved = (present: unknown) => present ? "legacy-preserved" : "auto";
  return {
    modelId: saved(s.modelId && s.modelId !== "local-gguf" && !old.model),
    quant: saved(s.quant && !old.quant),
    ctxTokens: saved(s.ctxTokens != null || typeof s.longContext === "boolean"),
    apiPort: saved(s.apiPort != null),
    apiToken: saved(s.apiToken != null),
    modelDir: saved(s.modelDir || (s.weightsSource === "local" && s.ggufPath)),
    maxVramMb: saved(s.resourcePreset || s.maxVramMb != null),
    maxRamMb: saved(s.resourcePreset || s.maxRamMb != null),
    maxDecode: saved(s.maxTokens != null && Number(s.schemaVersion) >= 1),
    requiredFeatures: saved(Array.isArray(s.requiredFeatures) && s.requiredFeatures.length),
  };
}

// Replacing one preference does not change the origin of any other field.
export function editLocal<T extends LocalIntentSettings>(s: T,
  patch: Partial<Omit<LocalIntentSettings, "origins">>, origins: Partial<PreferenceOrigins> = {}): T {
  const updated = { ...s.origins };
  for (const key of originKeys) {
    const name = key === "maxDecode" ? "maxTokens" : key;
    if (name in patch) updated[key] = "explicit";
  }
  if ("resourcePreset" in patch) updated.maxVramMb = updated.maxRamMb = "explicit";
  if (patch.quant === "") updated.quant = "auto";
  if (patch.modelDir === "") updated.modelDir = "auto";
  return { ...s, ...patch, ...("apiToken" in patch ? { requireApiToken: !!patch.apiToken } : {}),
    origins: { ...updated, ...origins } };
}

export type Caps = Pick<LocalIntentSettings, "maxVramMb" | "maxRamMb">;

// Deliberately enumerate the IPC payload. It contains no executable, file
// list, chosen package, computed authority or non-local preferences.
export function toIntent(s: LocalIntentSettings) {
  if (!validOrigins(s.origins) || !validFeatures(s.requiredFeatures)) throw new Error("LOCAL_CONFIG");
  // A displayed cap describes the last UI probe only. Keep two independent
  // values for custom limits. The host resolves ratios on each target device.
  const custom = s.resourcePreset === "custom";
  return {
    modelId: s.origins.modelId === "auto" ? null : s.modelId,
    quant: s.origins.quant === "auto" ? null : s.quant,
    ctxTokens: s.ctxTokens,
    apiPort: s.apiPort,
    apiToken: s.apiToken,
    modelDir: s.modelDir,
    resourcePreset: s.resourcePreset,
    maxVramMb: custom ? s.maxVramMb : 0,
    maxRamMb: custom ? s.maxRamMb : 0,
    maxDecode: s.maxTokens,
    requiredFeatures: [...s.requiredFeatures],
    origins: { ...s.origins },
  };
}

export type LocalIntent = ReturnType<typeof toIntent>;

// Display only. A single explicit edit on a unified-memory machine applies
// to both uses of that pool. Merely viewing the setting never changes it.
export function editedCaps(caps: Caps, unified: boolean, key: keyof Caps, value: number): Caps {
  return unified ? { maxVramMb: value, maxRamMb: value } : { ...caps, [key]: value };
}

// Show the result of a preset on this machine. A missing readout in the UI
// cannot authorize using unlimited resources in the native process.
export function effectiveCaps(
  s: Pick<LocalIntentSettings, "resourcePreset" | "maxVramMb" | "maxRamMb">,
  totals: { vram_total: number; ram_total: number; unified_memory?: boolean } | null
): { maxVramMb: number; maxRamMb: number } {
  if (s.resourcePreset === "custom") {
    const caps = { maxVramMb: s.maxVramMb, maxRamMb: s.maxRamMb };
    return totals?.unified_memory ? singlePoolCaps(caps) : caps;
  }
  const f = PRESET_FRACTION[s.resourcePreset];
  if (!totals || f >= 1) return { maxVramMb: 0, maxRamMb: 0 };
  return {
    maxVramMb: Math.floor(((totals.unified_memory ? Math.min(totals.vram_total, totals.ram_total)
      : totals.vram_total) * f) / MiB),
    maxRamMb: totals.unified_memory ? 0 : Math.floor((totals.ram_total * f) / MiB),
  };
}

/** The capacity IdleToken may actually plan against after applying the user's
 * resource-usage setting to a live, uncapped hardware probe. The hardware card
 * deliberately keeps rendering the original probe; only estimates, deployment
 * decisions and the cluster roster consume this derived budget. */
export interface RuntimeResourceBudget {
  vram_usable: number;
  ram_usable: number;
  ram_expert_usable: number;
}

export function runtimeResourceBudget(
  resources: {
    os: "windows" | "linux" | "macos" | "unknown";
    unified_memory: boolean;
    vram_usable: number;
    ram_usable: number;
    ram_expert_usable?: number;
  },
  caps: { maxVramMb: number; maxRamMb: number },
): RuntimeResourceBudget {
  const capped = (available: number, maxMb: number) => {
    const safeAvailable = Number.isFinite(available) ? Math.max(0, available) : 0;
    const capBytes = Number.isFinite(maxMb) && maxMb > 0
      ? maxMb * MiB
      : Number.POSITIVE_INFINITY;
    return Math.min(safeAvailable, capBytes);
  };
  const vramUsable = capped(resources.vram_usable, caps.maxVramMb);
  const ramUsable = capped(resources.ram_usable, caps.maxRamMb);
  /* Older Linux/macOS sidecars did not publish the dedicated expert field.
   * Their ordinary usable RAM remains the conservative compatibility value.
   * Windows must fail closed because its WDDM page-lock ceiling can be much
   * smaller than free RAM. Unified memory never gains a second capacity pool. */
  const rawExpert = Math.max(
    0,
    resources.ram_expert_usable
      ?? (resources.os === "windows" ? 0 : resources.ram_usable),
  );
  const ramExpertUsable = resources.unified_memory
    ? 0
    : Math.min(rawExpert, ramUsable);
  return {
    vram_usable: vramUsable,
    ram_usable: ramUsable,
    ram_expert_usable: ramExpertUsable,
  };
}
