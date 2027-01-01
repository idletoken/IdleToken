import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { useI18n } from "./i18n";
import { floorGiB1, fmtBytes } from "./format";
import { inTauri } from "./nativeHost";
import type { RuntimeFootprint } from "./runtimeFootprint";
import type { NodeSnapshot } from "./types";

// The illustrations distinguish the four families without tagging a runtime.
export function ModelMark({ model }: { model: string }) {
  const family = model.split("-")[0];
  const name = ["qwen4", "qwen3.8", "deepseek", "muse"].includes(family) ? family : "local";
  return <svg className={"model-mark model-mark--" + name.replace(".", "-")}
    viewBox="0 0 36 36" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2.5"
    strokeLinecap="round" strokeLinejoin="round">
    {name === "muse" ? <path d="M5 22V14M10 26V9M15 23V13M20 28V8M25 23V11M30 21V15" />
      : name === "deepseek" ? <path d="M4 17c5 0 7 8 14 8 6 0 11-6 12-13M6 12c6 0 9 8 14 8 4 0 6-5 5-10M11 8c5 0 6 7 10 7M9 26c4 4 10 5 15 2" />
      : name === "qwen3.8" ? <path d="M20 4 6 21h10l-1 11 15-18H20z" />
      : name === "local" ? <path d="m18 4 13 7v14l-13 7-13-7V11zM5 11l13 7 13-7M18 18v14" />
      : [0, 120, 240].map(turn => <path key={turn} transform={"rotate(" + turn + " 18 18)"}
        d="m13 17 5-11 5 10 6 1-5 6-6-5" />)}
  </svg>;
}

const glyphs = {
  gpu: "M6 6h12v12H6z M9 9h6v6H9z M9 3v3m6-3v3M9 18v3m6-3v3M3 9h3m-3 6h3M18 9h3m-3 6h3",
  ram: "M2.5 6.5h19V17h-19z M6 10v3m4-3v3m4-3v3m4-3v3M6 17v2m4-2v2m4-2v2m4-2v2",
  ssd: "M2.5 13 5 5h14l2.5 8v5.5h-19z M3 13h18M16 16h2",
  refresh: "M20 4v6h-6M4 20v-6h6M4.5 9a8 8 0 0 1 13.2-3L20 9m-16 6 2.3 3a8 8 0 0 0 13.2-3",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  start: "m7 4 13 8-13 8z",
  check: "M5 12l4.5 4.5L19 7",
  auto: "m10 3 2.4 6.6L19 12l-6.6 2.4L10 21l-2.4-6.6L1 12l6.6-2.4L10 3zM19 2v6m-3-3h6",
  expand: "m6 9 6 6 6-6",
};
export function LocalIcon({ name }: { name: keyof typeof glyphs }) {
  return <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none"
    stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
    <path d={glyphs[name]} />
  </svg>;
}

function capacity(n?: number | null, measured = false) {
  if (n == null) return "—";
  // Process counters are rounded to the nearest display unit. Headroom and
  // lower bounds must never be rounded up.
  if (measured && n >= 2 ** 30)
    return (n / 2 ** 30).toFixed(n < 100 * 2 ** 30 ? 2 : 1) + " GiB";
  if (n >= 2 ** 30 && n < 100 * 2 ** 30)
    return (Math.floor(n / 2 ** 30 * 100) / 100).toFixed(2) + " GiB";
  if (n >= 2 ** 30) return floorGiB1(n).toFixed(1) + " GiB";
  return n >= 2 ** 20 ? Math.floor(n / 2 ** 20 * 10) / 10 + " MiB" : fmtBytes(n);
}

interface Sample {
  pid: number | null;
  startedAt: number | null;
  gpuAvailable: number | null;
  ramAvailable: number | null;
  diskAvailable: number | null;
  gpuBytes: number | null;
  ramBytes: number | null;
  ssdBytes: number | null;
  ssdPartial: boolean;
}

// Keep updates inside the card. Hardware probes used by the selector must
// stay stable while a user reviews the plan or an engine is serving.
function useSample(visible: boolean, modelDir: string, ready: boolean,
  pid: number | null, startedAt: number | null, probedAt: number) {
  const key = JSON.stringify([modelDir, ready, pid, startedAt, probedAt]);
  const [value, setValue] = useState<{ key: string; sample?: Sample }>();
  useEffect(() => {
    if (!visible || !inTauri()) { setValue(undefined); return; }
    let disposed = false, busy = false, generation = 0;
    let timer: number | undefined;
    const poll = async () => {
      if (disposed || busy || document.hidden) return;
      busy = true;
      const request = generation;
      let sample: Sample | undefined;
      try {
        const current = await invoke<Sample>("local_resources", { modelDir, ready });
        if (current && (!ready || (pid != null && current.pid === pid && current.startedAt === startedAt)))
          sample = current;
      } catch { /* A failed reading is unknown, not the previous session's usage. */ }
      busy = false;
      if (!disposed && !document.hidden) {
        if (generation !== request) { void poll(); return; }
        setValue({ key, sample });
        timer = window.setTimeout(poll, 2000);
      }
    };
    const visibility = () => {
      window.clearTimeout(timer);
      if (document.hidden) { generation++; setValue(undefined); }
      else void poll();
    };
    document.addEventListener("visibilitychange", visibility);
    void poll();
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", visibility);
    };
  }, [key, visible, modelDir, ready, pid, startedAt]);
  return visible && value?.key === key ? value : undefined;
}

// The original capacity display used one tick per transformer layer. A fixed
// scale keeps all three resource estimates comparable across model families.
const segments = Array.from({ length: 28 }, (_, i) => i);

export function LocalResources({ snap, plan, free, visible, modelDir, ready, pid, startedAt }: {
  snap: NodeSnapshot;
  plan?: RuntimeFootprint & { kind?: string };
  free?: number | null;
  visible: boolean;
  modelDir: string;
  ready: boolean;
  pid: number | null;
  startedAt: number | null;
}) {
  const { lang } = useI18n();
  const zh = lang === "zh";
  const reading = useSample(visible, modelDir, ready, pid, startedAt, snap.probedAt);
  const live = reading?.sample;
  // Only use the initial probe while waiting for the first idle reading.
  // A loaded model changes free memory, so never carry that snapshot forward.
  const initial = !reading && !ready && pid == null && (!inTauri() || Date.now() - snap.probedAt < 2000);
  const ramFree = initial && snap.ram_total > 0 && snap.ram_total >= snap.ram_used_other
    ? snap.ram_total - snap.ram_used_other : live?.ramAvailable;
  const gpuFree = initial ? snap.vram_usable : live?.gpuAvailable;
  const cpuOnly = plan?.kind === "cpu" ||
    (!plan?.kind && !snap.unified_memory && snap.vram_total === 0 && !plan?.gpuBytes);
  const unified = !cpuOnly && (plan?.kind ? plan.kind === "unified" : snap.unified_memory);
  const gpu = ready ? (unified ? live?.ramBytes : live?.gpuBytes) : plan?.gpuBytes;
  const ram = ready ? live?.ramBytes : plan?.ramBytes;
  const ssd = ready ? live?.ssdBytes : plan?.ssdBytes;
  // An engine has a small process working set even on a fully GPU-resident
  // plan. Do not use that overhead to change a confirmed placement.
  const gpuOnly = ready && plan?.ramBytes === 0 && !plan.cpuWork && !plan.reference;
  const showRam = cpuOnly || (!unified && !gpuOnly && (ram ?? plan?.ramBytes ?? 0) > 0);
  const showDisk = (ssd ?? 0) > 0 ||
    ((!ready || ssd == null) && (plan?.diskOffload || (plan?.ssdBytes ?? 0) > 0));
  const cpu = ready ? undefined : plan?.cpuWork;
  const hostDetail = cpu && ({
    selector: zh ? "CPU 筛选草稿词元" : "CPU draft selection",
    ffn: zh ? "CPU 计算部分前馈层" : "CPU feed-forward layers",
    "ffn+selector": zh ? "CPU 计算部分前馈层并筛选草稿词元" : "CPU feed-forward layers and draft selection",
    experts: zh ? "CPU 参与专家计算" : "CPU expert computation",
  })[cpu];
  const reads = [
    plan?.tableDiskBytes ? (zh ? "查找表 " : "Lookup table ") + fmtBytes(plan.tableDiskBytes) : "",
    plan?.expertDiskBytes ? (zh ? "专家权重 " : "Expert weights ") + fmtBytes(plan.expertDiskBytes) : "",
  ].filter(Boolean);
  const row = (kind: "gpu" | "ram" | "ssd", title: string, use: number | null | undefined,
    available: number | null | undefined) => {
    const streaming = !ready && kind === "ssd" && plan?.diskOffload && !use;
    const known = !streaming && use != null && available != null && available >= 0;
    // Free bytes already exclude the loaded process. Do not mark a healthy
    // running process as over budget merely because it used most of the card.
    const scale = known ? available + (ready ? use : 0) : 0;
    const filled = !known || use === 0 ? 0 :
      Math.max(1, Math.round(segments.length * Math.min(1, use / Math.max(1, scale))));
    // SSD reads can come from files already present on this volume. Only
    // the independent installation check knows how much free space is needed.
    const over = !ready && known && kind !== "ssd" && use > available;
    const partial = ready && kind === "ssd" && live?.ssdPartial && !!use;
    const detail = ready ? (kind === "ssd"
      ? (zh ? "模型按需读取的文件数据。≥ 表示只统计已确认的部分。" : "File-backed model data. ≥ shows the confirmed portion.")
      : (zh ? "当前推理进程的驻留占用" : "Resident memory of the running inference process"))
      : kind === "ram" ? hostDetail : kind === "ssd" && reads.length
      ? [zh ? "按需读取模型文件" : "Read from model files on demand", ...reads].join(" · ") : undefined;
    return <div className={"resource-row resource-row--" + kind} title={detail}>
      <span className="resource-name"><LocalIcon name={kind} />{title}</span>
      <span className={"spine resource-track" + (over ? " is-over" : "")} aria-hidden="true">
        {segments.map(i => <span key={i} className={i < filled ? "tick tick--on" : "tick"} />)}
      </span>
      <span className={"resource-need" + (over ? " capacity__gap" : "")}>{streaming ? (zh ? "按需读取" : "Streaming") :
        use == null ? "—" : ready ? (partial ? "≥ " : "") + capacity(use, !partial) : fmtBytes(use)}</span>
      <span>{capacity(available)}</span>
    </div>;
  };

  return <section className="local-resources" aria-label={zh ? "运行资源" : "Runtime resources"}>
    <div className="resource-row resource-row--labels">
      <span>{zh ? "运行资源" : "Resources"}</span>
      <span>{ready ? (zh ? "实际占用" : "In use") :
        plan?.reference ? (zh ? "参考占用" : "Approx.") : (zh ? "预估" : "Estimate")}</span>
      <span>{zh ? "可用" : "Available"}</span>
    </div>
    {!cpuOnly && row("gpu", unified ? (zh ? "统一内存" : "Unified memory") : (zh ? "显存" : "VRAM"),
      gpu, unified ? ramFree : gpuFree)}
    {showRam && row("ram", cpuOnly && snap.unified_memory ? (zh ? "统一内存" : "Unified memory") :
      (zh ? "内存" : "RAM"), ram, ramFree)}
    {showDisk && row("ssd", "SSD", ssd, initial ? free : live?.diskAvailable)}
  </section>;
}
