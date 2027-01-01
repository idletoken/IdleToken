import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useEffect, useMemo } from "react";
import { inTauri } from "./nativeHost";
import { acceptCatalog, type CatalogView } from "./distribution";

let loading: Promise<void> | undefined;
let started = false;

// Reading the current snapshot is always local. A download or a live service
// keeps its generation in the host until the job and the process both end.
export function hydrateCatalog(): Promise<void> {
  if (!inTauri()) return Promise.resolve();
  return (loading ??= invoke<CatalogView | null>("local_catalog")
    .then(acceptCatalog)
    .catch(() => {
      /* Keep the displayed selection. The host still gates deployment. */
    })
    .finally(() => {
      loading = undefined;
    }));
}

// A call already in flight may have captured the previous pinned generation.
// Wait for it, then request the host's current projection. Concurrent readers
// waiting on that same call share the follow-up request.
async function readAfterPending(active?: () => boolean) {
  if (loading) await loading;
  if (!active || active()) await hydrateCatalog();
}

export function deploymentCatalogReader() {
  let deferred = false;
  return (online: boolean, locked: boolean) => {
    if (locked) {
      deferred = true;
    } else if (online && deferred) {
      deferred = false;
      // Do not cancel this read on a quick restart. The host alone selects
      // what may be shown, including the new job's pin if it already started.
      void readAfterPending();
    }
  };
}

export function useCatalogAfterDeployment(online: boolean, locked: boolean) {
  const observe = useMemo(deploymentCatalogReader, []);
  useEffect(() => { observe(online, locked); }, [observe, online, locked]);
}

// The native host owns network timing, retry limits and job pinning, even
// while the window is hidden. Only a reason and connectivity bit cross IPC.
export function startCatalogSync() {
  if (!inTauri()) return;
  let stopped = false;
  const signal = async (
    reason: "startup" | "identity" | "connectivity" | "resume",
    online = window.navigator.onLine !== false,
  ) => {
    if (stopped) return;
    await invoke<boolean>("local_refresh_catalog", { reason, online }).catch(() => false);
    // A peer can have published a verified snapshot even if our check failed.
    if (!stopped) await hydrateCatalog();
  };
  const connected = () => void signal("connectivity");
  const disconnected = () => void signal("connectivity", false);
  const resume = () => {
    if (document.visibilityState === "visible") void signal("resume");
  };
  // Delay a single turn so development StrictMode remounts coalesce.
  const timer = window.setTimeout(() => {
    if (stopped) return;
    void signal(started ? "identity" : "startup");
    started = true;
  }, 0);
  const subscription = listen<void>("inference-catalog-changed", () => void readAfterPending(() => !stopped))
    .catch(() => undefined);
  window.addEventListener("online", connected);
  window.addEventListener("offline", disconnected);
  document.addEventListener("visibilitychange", resume);
  return () => {
    stopped = true;
    window.clearTimeout(timer);
    void subscription.then(stop => stop?.()).catch(() => {});
    window.removeEventListener("online", connected);
    window.removeEventListener("offline", disconnected);
    document.removeEventListener("visibilitychange", resume);
  };
}
