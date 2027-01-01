import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { useClusterStats } from "./clusterStats";
import { isIdle, nextStatus, samePreferences, transferClock, type DeploymentStatus } from "./deploymentState";
import { effectiveCaps, toIntent, type LocalIntentSettings } from "./localIntent";
import { localConfigIssue, localReady } from "./localHealth";
import { inTauri } from "./nativeHost";
import { getEngineProvider, type EngineStatus } from "./provider/engine";
import type { ClusterApi } from "./pairing";
import type { NodeSnapshot } from "./types";

type Command = "start" | "stop" | "cancel";
type CommandError = { phase: Command; cause: unknown };
interface StartRequest { cancelled: boolean; }

// The host owns the job. Mounting or navigating only subscribes to its status.
// Never authorize work from a preview, local storage, or an old page's pin.
export function useLocalDeployment(settings: LocalIntentSettings, snap: NodeSnapshot | null,
  options: { beforeStart?: () => Promise<void>; startIssue?: string } = {}) {
  const [status, render] = useState<DeploymentStatus | null>(null);
  const current = useRef<DeploymentStatus | null>(null);
  const [online, setOnline] = useState(false);
  const [unreachable, setUnreachable] = useState(false);
  const [engine, setEngine] = useState<EngineStatus | null>(null);
  const [opening, setOpening] = useState(false);
  const [closing, setClosing] = useState<"stop" | "cancel" | null>(null);
  const [issue, setIssue] = useState<CommandError>();
  const [seconds, setSeconds] = useState<number>();
  const starting = useRef<StartRequest | null>(null);
  const ending = useRef<number | null>(null);
  const clock = useRef(transferClock());
  const serial = useRef(0);
  const refresh = useRef<() => void>(() => {});
  const previous = useRef(settings);

  const caps = useMemo(() => effectiveCaps(settings, snap),
    [settings.resourcePreset, settings.maxVramMb, settings.maxRamMb, snap]);
  const intent = useMemo(() => toIntent(settings), [
    settings.modelId, settings.quant, settings.ctxTokens, settings.apiPort, settings.apiToken,
    settings.modelDir, settings.maxTokens, settings.requiredFeatures.join(),
    JSON.stringify(settings.origins), settings.resourcePreset, settings.maxVramMb, settings.maxRamMb,
  ]);

  const accept = useCallback((result: DeploymentStatus) => {
    const next = nextStatus(current.current, result);
    if (next !== current.current) {
      const before = current.current;
      current.current = next;
      if (next.jobId !== before?.jobId || next.attemptId !== before?.attemptId || isIdle(next.phase))
        setIssue(undefined);
      if (next.phase !== "ready" || next.jobId !== before?.jobId || next.attemptId !== before?.attemptId ||
          next.pid !== before?.pid)
        setEngine(null);
      render(next);
    }
    setSeconds(clock.current(next, performance.now()));
    setOnline(true);
    setUnreachable(false);
    return next;
  }, []);

  useEffect(() => {
    if (!inTauri()) return;
    let alive = true;
    let timer: number | undefined;
    const supervisor = getEngineProvider();
    const poll = async () => {
      window.clearTimeout(timer);
      const request = ++serial.current;
      try {
        const result = await invoke<DeploymentStatus>("local_deployment_status");
        if (!alive || request !== serial.current) return;
        const observed = accept(result);
        if (observed.phase === "ready") {
          const process = await supervisor.status();
          if (alive && request === serial.current && current.current === observed) setEngine(process);
        }
      } catch {
        if (!alive || request !== serial.current) return;
        setOnline(false);
        setUnreachable(true);
        setEngine(null);
      } finally {
        if (alive && request === serial.current) {
          const phase = current.current?.phase;
          const delay = !phase ? 1200 : document.hidden ? 2500 :
            isIdle(phase) ? 4000 : phase === "ready" ? 1800 : 320;
          timer = window.setTimeout(poll, delay);
        }
      }
    };
    refresh.current = poll;
    const wake = () => { if (!document.hidden) void poll(); };
    const unlisten = supervisor.onStatus(process => {
      if (!alive) return;
      if (process.state !== "running") setEngine(null);
      void poll();
    });
    window.addEventListener("focus", wake);
    document.addEventListener("visibilitychange", wake);
    void poll();
    return () => {
      alive = false;
      ++serial.current;
      refresh.current = () => {};
      window.clearTimeout(timer);
      window.removeEventListener("focus", wake);
      document.removeEventListener("visibilitychange", wake);
      unlisten();
    };
  }, [accept]);

  const close = useCallback(async (phase: "cancel" | "stop", jobId: number) => {
    if (ending.current !== null) return;
    ending.current = jobId;
    setClosing(phase);
    setIssue(undefined);
    ++serial.current;
    try {
      const command = phase === "cancel" ? "local_deployment_cancel" : "local_deployment_stop";
      const result = await invoke<DeploymentStatus>(command, { jobId });
      accept(result);
    } catch (cause) {
      setIssue({ phase, cause });
    } finally {
      ending.current = null;
      setClosing(null);
      refresh.current();
    }
  }, [accept]);

  const cancel = useCallback(() => {
    if (starting.current) {
      starting.current.cancelled = true;
      setClosing("cancel");
    }
    const job = current.current;
    if (job && !isIdle(job.phase) && !["cancelling", "stopping"].includes(job.phase))
      void close(job.phase === "ready" ? "stop" : "cancel", job.jobId);
  }, [close]);

  const start = async () => {
    if (!snap || !online || options.startIssue || !current.current || !isIdle(current.current.phase) ||
        starting.current || ending.current !== null) return;
    const invalid = localConfigIssue(settings, settings.modelDir, snap.os);
    if (invalid) { setIssue({ phase: "start", cause: invalid }); return; }
    const request = { cancelled: false };
    starting.current = request;
    setOpening(true);
    setIssue(undefined);
    setSeconds(undefined);
    try {
      await options.beforeStart?.();
      if (request.cancelled) return;
      const launched = await invoke<DeploymentStatus>("local_deployment_start", { intent });
      const job = accept(launched);
      if (request.cancelled && job.jobId === launched.jobId &&
          !isIdle(job.phase) && !["cancelling", "stopping"].includes(job.phase))
        await close(job.phase === "ready" ? "stop" : "cancel", job.jobId);
    } catch (cause) {
      if (!request.cancelled) setIssue({ phase: "start", cause });
    } finally {
      starting.current = null;
      setOpening(false);
      if (ending.current === null) setClosing(null);
      refresh.current();
    }
  };
  const stop = () => {
    if (current.current?.phase === "ready") void close("stop", current.current.jobId);
  };

  useEffect(() => {
    if (samePreferences(previous.current, settings) && !options.startIssue) return;
    previous.current = settings;
    setIssue(undefined);
    const job = current.current;
    if (starting.current || (job && !isIdle(job.phase) && job.phase !== "ready")) cancel();
  }, [settings, cancel, options.startIssue]);

  const stopping = closing === "stop" || status?.phase === "stopping";
  const cancelling = closing === "cancel" || status?.phase === "cancelling";
  const engaged = !!status && !isIdle(status.phase);
  const busy = opening || cancelling || (engaged && status.phase !== "ready" && !stopping);
  const active = online && engaged ? status.pin ?? null : null;
  const running = status?.phase === "ready" && engine?.state === "running" &&
    engine.pid === status.pid && !closing && !opening;
  const api: ClusterApi | null = running && active ?
    { baseUrl: "http://127.0.0.1:" + active.apiPort, status: "online" } : null;
  const stats = useClusterStats(api, "engine", {
    instance: [status?.jobId, status?.attemptId, engine?.pid, engine?.startedAt].join("-"),
  });
  const ready = localReady(running, active, stats, status?.pid);
  return {
    status, online, unreachable, busy, stopping, cancelling, engaged, opening, start, cancel, stop,
    engine, api, stats, ready, active, caps, intent, issue, startIssue: options.startIssue,
    seconds, refresh: () => refresh.current(),
  };
}

export type LocalDeployment = ReturnType<typeof useLocalDeployment>;
