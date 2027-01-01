import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export interface EngineStatus {
  state: "stopped" | "starting" | "running" | "crashed" | "restarting";
  role: string | null;
  pid: number | null;
  startedAt: number | null;
  restarts: number;
  lastExitCode: number | null;
  refusedReason: string | null;
}

const supervisor = {
  status: () => invoke<EngineStatus>("engine_status"),
  onStatus(notify: (s: EngineStatus) => void) {
    const stop = listen<EngineStatus>("engine:status", event => notify(event.payload));
    return () => { void stop.then(unlisten => unlisten()); };
  },
};

export function getEngineProvider() { return supervisor; }
