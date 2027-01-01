import { DEFAULT_MODEL_ID } from "./models";
import {
  CONTEXT_TIERS, DEFAULT_CONTEXT_TOKENS, defaultOrigins, hydratedOrigins,
  localFields, validFeatures, validOrigins, type LocalIntentSettings,
} from "./localIntent";

const key = "idletoken.local.preferences.v1";

export function defaults(): LocalIntentSettings {
  return {
    modelId: DEFAULT_MODEL_ID, quant: "", ctxTokens: DEFAULT_CONTEXT_TOKENS,
    apiPort: 8000, apiToken: "", modelDir: "", resourcePreset: "max",
    maxVramMb: 0, maxRamMb: 0, maxTokens: 0, requiredFeatures: [], origins: defaultOrigins(),
  };
}

// A malformed preference file must never remove a limit or turn off local
// authentication. Offer an explicit reset while keeping the service stopped.
export function loadPreferences(): LocalIntentSettings | null {
  try {
    const raw = localStorage.getItem(key);
    if (raw == null) return defaults();
    const value = JSON.parse(raw);
    if (!validOrigins(value.origins) || !validFeatures(value.requiredFeatures) ||
        !["balanced", "max", "custom", "conservative"].includes(value.resourcePreset) ||
        !CONTEXT_TIERS.includes(value.ctxTokens) || typeof value.modelId !== "string" ||
        typeof value.quant !== "string" || typeof value.modelDir !== "string" ||
        ![value.apiPort, value.maxVramMb, value.maxRamMb, value.maxTokens].every(n => Number.isSafeInteger(n) && n >= 0) ||
        !value.apiPort || value.apiPort > 65535 || "apiToken" in value ||
        (value.requireApiToken !== undefined && typeof value.requireApiToken !== "boolean")) return null;
    return localFields({ ...value, apiToken: "", origins: hydratedOrigins(value.origins, "") });
  } catch {
    return null;
  }
}

export function savePreferences(next: LocalIntentSettings) {
  const { apiToken: _excluded, ...snapshot } = localFields(next);
  localStorage.setItem(key, JSON.stringify(snapshot));
}
