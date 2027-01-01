// The native host owns the current verified catalog. This is a projection for
// display and selection, never an authorization to download or execute a file.
import seed from "../local-engine/catalog.json";
import seedPins from "../local-engine/runtime.lock.json";
import seedEvidence from "../local-engine/performance.json";
import seedReference from "./runtimeReference.json";

export type Extension = import("./backendCapabilities").Extension;
export type CatalogView = {
  id: string;
  catalog: typeof seed;
  pins: typeof seedPins;
  extensions: Record<string, Extension>;
  evidence: typeof seedEvidence;
  reference: typeof seedReference | null;
};
export let catalog = seed;
export let pins = seedPins;
export let evidence = seedEvidence;
export let reference = seedReference;
export let extensions: Record<string, Extension> = {};
export let catalogId = "bundled";
const listeners = new Set<() => void>();
export function watchCatalog(fn: () => void) {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

export function acceptCatalog(next: CatalogView | null) {
  if (!next || next.id === catalogId) return;
  if (!/^[0-9a-f]{64}$/.test(next.id) || !next.catalog?.profiles?.length)
    throw new Error("DISTRIBUTION_INVALID");
  catalog = next.catalog;
  extensions = next.extensions;
  pins = next.pins;
  evidence = next.evidence;
  reference = next.reference ?? {
    ...seedReference,
    buildSha256: "",
    plans: {} as typeof seedReference.plans,
  };
  catalogId = next.id;
  for (const n of listeners) n();
}
