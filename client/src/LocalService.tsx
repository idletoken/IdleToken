import { useEffect, useMemo, useState, type ReactNode } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { LocalApplications, type AppIntent, type ApplicationAccess } from "./Integrations";
import { useI18n } from "./i18n";
import { catalogId } from "./distribution";
import { getModel, MODELS, isAvailable } from "./models";
import { localMessage, precisionOptions, spaceMessage } from "./localCopy";
import { localContexts, localProfiles } from "./localModels";
import { CONTEXT_TIERS, DEFAULT_CONTEXT_TOKENS, editedCaps, editLocal,
  type LocalIntentSettings, type RequiredFeature, type ResourcePreset } from "./localIntent";
import { metadataGap, previewDenied, progress, validPin, type DeploymentPhase, type DeploymentPreview } from "./deploymentState";
import type { LocalDeployment } from "./localDeployment";
import type { NodeSnapshot } from "./types";
import { localConfigIssue } from "./localHealth";
import { ctxLabel, fmtBytes, fmtDeficit } from "./format";
import { inTauri } from "./nativeHost";
import { LocalIcon, LocalResources, ModelMark } from "./LocalResources";
import { runtimeFootprint } from "./runtimeFootprint";
import "./local-service.css";

type Props = {
  snap: NodeSnapshot;
  settings: LocalIntentSettings;
  deployment: LocalDeployment;
  visible: boolean;
  onSettings: (next: LocalIntentSettings) => Promise<void>;
  onOpenChat: () => void;
  refresh: () => void;
  appIntent?: AppIntent;
  applicationAccess?: ApplicationAccess;
  children?: ReactNode;
};

type Review = { for: object; value?: DeploymentPreview; issue?: unknown; metadataGapBytes?: number };

function usePreview({ snap, deployment, visible }: Props, blocked: boolean) {
  const { intent, online, engaged, busy, stopping, status } = deployment;
  const [review, put] = useState<Review>();
  const [updated, invalidate] = useState(0);
  // A preview is informational and never supplies the next job's package or
  // download source. Discard results from retired snapshots and prior jobs.
  const key = useMemo(() => ({}), [snap, intent, catalogId, status?.jobId, engaged, busy, stopping, updated]);
  useEffect(() => {
    if (!online || !visible || engaged || busy || stopping || blocked) return;
    let live = true;
    let generation: number | undefined;
    const unlisten = listen<number>("local-preview-updated", ({ payload }) => {
      if (live && generation !== undefined && payload === generation) invalidate(payload);
    }).catch(() => undefined);
    const timer = window.setTimeout(async () => {
      try {
        const value = await invoke<DeploymentPreview & {revision?: number}>("local_deployment_preview", { intent });
        if (!validPin(value?.pin) || value.plan?.key !== value.pin.packageKey ||
            (intent.modelId && value.pin.modelId !== intent.modelId) ||
            (intent.quant && value.pin.quant !== intent.quant) ||
            value.pin.ctxTokens !== intent.ctxTokens || value.pin.authRequired !== !!intent.apiToken ||
            (intent.origins.apiPort !== "auto" && value.pin.apiPort !== intent.apiPort))
          throw new Error("PLAN_MISMATCH");
        if (live) {
          generation = value.revision;
          put({ for: key, value });
        }
      } catch (issue) {
        const gap = metadataGap(issue);
        if (live) put({ for: key, issue: gap ? "DISK_SPACE" : issue, metadataGapBytes: gap });
      }
    }, 90);
    return () => {
      live = false;
      window.clearTimeout(timer);
      void unlisten.then(stop => stop?.()).catch(() => {});
    };
  }, [key, intent, online, visible, engaged, busy, stopping, blocked]);
  return review?.for === key && online && !blocked ? review : undefined;
}

function localOptions(s: LocalIntentSettings, snap: NodeSnapshot) {
  const explicit = s.origins.modelId !== "auto";
  const available = MODELS.map(model => ({ model, profiles: localProfiles(model.id, snap) }))
    .filter(entry => entry.profiles.length);
  const models = available.map(entry => entry.model);
  const selection = available.filter(entry => !explicit || entry.model.id === s.modelId);
  const profiles = selection.flatMap(entry => entry.profiles);
  const quant = s.origins.quant === "auto" ? "" : s.quant;
  const { choices, unavailable } = precisionOptions(profiles, quant);
  const contexts = new Set(selection.flatMap(({ model }) => localContexts(model.id, quant, snap)));
  return { explicit, choices, unavailable, quant, contexts, models,
    unavailableModel: explicit && !selection.length,
    missing: explicit && !isAvailable(s.modelId),
    conflict: profiles.length > 0 && (unavailable || !contexts.has(s.ctxTokens)) };
}

function Advanced({ settings: s, snap, deployment, options, automaticQuant, change }: Props & {
  options: ReturnType<typeof localOptions>;
  automaticQuant?: string;
  change: (settings: LocalIntentSettings) => void;
}) {
  const { lang } = useI18n();
  const tr = (en: string, zh: string) => lang === "zh" ? zh : en;
  const { explicit, choices, unavailable, quant, contexts, models, unavailableModel } = options;
  const { caps } = deployment;
  const feature = (key: RequiredFeature, label: string) => <label>
    <input type="checkbox" checked={s.requiredFeatures.includes(key)} onChange={event =>
      change(editLocal(s, { requiredFeatures: event.currentTarget.checked ?
        [...s.requiredFeatures, key] : s.requiredFeatures.filter(f => f !== key) }))} />{label}
  </label>;
  const cap = (key: "maxVramMb" | "maxRamMb", label: string) => <label>
    <span>{label} (MiB)</span>
    <input type="text" inputMode="numeric" name={key} value={caps[key] || ""}
      placeholder={tr("No limit", "不限制")} maxLength={10} onChange={event => {
        const raw = event.currentTarget.value;
        if (/^\d*$/.test(raw) && Number(raw) <= 0x7fffffff)
          change(editLocal(s, { ...editedCaps(caps, snap.unified_memory, key, Number(raw)), resourcePreset: "custom" }));
      }} />
  </label>;
  const automatic = tr("Automatic", "自动");
  return <div className="model-workspace">
    <fieldset className="local-choices">
      <legend>{tr("Model", "模型")}</legend>
      <div className="local-model-list">
        <label className={"model-choice model-choice--auto" + (!explicit ? " is-current" : "")}>
          <input type="radio" name="local-model" value="" checked={!explicit}
            onChange={() => change(editLocal(s, {}, { modelId: "auto" }))} />
          <LocalIcon name="auto" /><strong>{automatic}</strong>
          {!explicit && <LocalIcon name="check" />}
        </label>
        {unavailableModel && <label className="model-choice is-current is-unavailable">
          <input type="radio" name="local-model" value={s.modelId} checked disabled />
          <span><strong>{getModel(s.modelId).label}</strong><small>{tr("Unavailable", "不可用")}</small></span>
        </label>}
        {models.map(m => {
          const [name, ...version] = m.label.split(" ");
          const checked = explicit && m.id === s.modelId;
          return <label key={m.id} className={"model-choice" + (checked ? " is-current" : "")}>
            <input type="radio" name="local-model" value={m.id} checked={checked}
              onChange={() => change(editLocal(s, { modelId: m.id }))} />
            <ModelMark model={m.id} />
            <span><strong>{name}</strong><small>{version.join(" ")}</small></span>
            {checked && <LocalIcon name="check" />}
          </label>;
        })}
      </div>
    </fieldset>
    <div className="model-detail">
      <fieldset className="local-options">
        <label className="precision-choice">
          <span>{tr("Precision", "精度")}</span>
          <select name="local-precision" value={quant} aria-invalid={unavailable}
            onChange={event => change(editLocal(s, { quant: event.currentTarget.value }))}>
            <option value="">{automaticQuant && !quant
              ? tr("Automatic (" + automaticQuant + ")", "自动（" + automaticQuant + "）")
              : automatic}</option>
            {unavailable && <option disabled value={quant}>{quant} · {tr("Unavailable", "不可用")}</option>}
            {choices.map(q => <option key={q} value={q}>{q}</option>)}
          </select>
        </label>
        <fieldset className="window-choice">
          <legend>{tr("Context", "上下文")}</legend>
          <div className="window-tiers">
            {CONTEXT_TIERS.filter(n => n === s.ctxTokens || contexts.has(n)).map(n =>
              <label key={n} className={(n === s.ctxTokens ? "is-current " : "") + (!contexts.has(n) ? "is-unavailable" : "")}>
                <input type="radio" name="local-context" value={n} checked={n === s.ctxTokens}
                  disabled={!contexts.has(n)} onChange={() => change(editLocal(s, { ctxTokens: n }))} />
                {ctxLabel(n)}
              </label>)}
          </div>
          {s.origins.ctxTokens !== "auto" && <button type="button" className="linkbtn default-window"
            onClick={() => change(editLocal(s, { ctxTokens: DEFAULT_CONTEXT_TOKENS }, { ctxTokens: "auto" }))}>
            {tr("Use the 32K default", "恢复默认 32K")}
          </button>}
        </fieldset>
        <label className="precision-choice">
          <span>{tr("Resource limits", "资源上限")}</span>
          <select name="resourcePreset" value={s.resourcePreset} onChange={event => {
            const resourcePreset = event.currentTarget.value as ResourcePreset;
            change(editLocal(s, { resourcePreset, ...(resourcePreset === "custom"
              ? editedCaps(caps, snap.unified_memory, "maxVramMb", caps.maxVramMb) : {}) }));
          }}>
            <option value="max">{tr("No limit", "不限制")}</option>
            <option value="balanced">{tr("Balanced · 75%", "均衡 · 75%")}</option>
            <option value="conservative">{tr("Conservative · 50%", "节制 · 50%")}</option>
            <option value="custom">{tr("Custom", "自定义")}</option>
          </select>
        </label>
        {s.resourcePreset === "custom" && <div className="local-caps">
          {(snap.vram_total > 0 || snap.unified_memory || !!caps.maxVramMb) &&
            cap("maxVramMb", snap.unified_memory ? tr("Unified memory", "统一内存") : tr("VRAM", "显存"))}
          {!snap.unified_memory && cap("maxRamMb", tr("RAM", "内存"))}
        </div>}
        <fieldset className="local-features">
          <legend>{tr("Required features", "必要功能")}</legend>
          {feature("vision", tr("Image input", "读图"))}
          {feature("tools", tr("Tool calls", "工具调用"))}
        </fieldset>
      </fieldset>
    </div>
  </div>;
}

function Progress({ deployment: d }: { deployment: LocalDeployment }) {
  const zh = useI18n().lang === "zh";
  const labels: Record<DeploymentPhase, [string, string]> = {
    idle: ["Selecting a model…", "正在选型…"], selecting: ["Selecting a model…", "正在选型…"],
    preparing: ["Preparing required files…", "正在准备运行文件…"],
    checking: ["Checking resources…", "正在复核资源…"],
    downloading: ["Downloading…", "正在下载…"], verifying: ["Verifying files…", "正在校验文件…"],
    starting: ["Starting service…", "正在启动服务…"], validating: ["Checking service…", "正在核验服务…"],
    ready: ["Checking service…", "正在核验服务…"], cancelling: ["Cancelling…", "正在取消…"],
    cancelled: ["Cancelled", "已取消"], stopping: ["Stopping…", "正在停止…"], failed: ["Start failed", "启动失败"],
  };
  const phase = d.cancelling ? "cancelling" : d.stopping ? "stopping" :
    d.opening && !d.engaged ? "selecting" : d.status?.phase ?? "selecting";
  const bytes = !d.cancelling && !d.stopping && progress(d.status);
  const label = labels[phase][zh ? 1 : 0];
  const minutes = d.seconds && Math.ceil(d.seconds / 60);
  return <div className="local-progress">
    <span role="status">{label}</span>
    {bytes && <span>{fmtBytes(bytes.done)} / {fmtBytes(bytes.total)}
      {phase === "downloading" && (zh ? " · 剩余 " + fmtBytes(bytes.remaining) : " · " + fmtBytes(bytes.remaining) + " left")}
      {minutes && phase === "downloading" ? (zh ? " · 约 " + minutes + " 分钟" : " · About " + minutes + " min") : ""}
    </span>}
    <progress aria-label={label} {...(bytes ? { value: bytes.done, max: bytes.total } : {})} />
  </div>;
}

export function LocalService(p: Props) {
  const { lang } = useI18n();
  const tr = (en: string, zh: string) => lang === "zh" ? zh : en;
  const { snap, settings: s, deployment: d } = p;
  const [custom, setCustom] = useState(false);
  const [settingsError, setSettingsError] = useState(false);
  const [requested, setRequested] = useState<AppIntent>();
  const options = localOptions(s, snap);
  const issue = d.startIssue ?? localConfigIssue(s, s.modelDir, snap.os);
  const preview = usePreview(p, !!issue || options.missing);
  const result = preview?.value;
  const pending = d.busy || d.stopping;
  const locked = pending || d.engaged;
  const current = locked ? d.active : result?.pin;
  const selected = current?.modelId ?? (options.explicit ? s.modelId : "");
  const row = locked ? d.status?.plan : result?.plan;
  const profile = current && localProfiles(current.modelId).find(profile => profile.key === current.packageKey);
  const plan = current && row && row.key === current.packageKey && profile
    ? runtimeFootprint(snap, { ...row, profile }, current.ctxTokens) : row ?? undefined;
  const terminal = !pending && !d.engaged && d.status?.phase === "failed";
  const deficit = preview?.metadataGapBytes ?? (terminal && !preview?.issue
    ? metadataGap({ code: d.status?.error, metadataGapBytes: d.status?.metadataGapBytes }) : undefined);
  const error = issue || (options.missing && "MODEL_MISMATCH") || (options.conflict && !result && "CONFIG_UNSUPPORTED") ||
    (result?.plan.status === "blocked" && result.plan.reason) || preview?.issue;
  const message = settingsError ? localMessage(lang, null, "settings")
    : d.unreachable ? tr("Can't read service status. Refresh to reconnect.", "无法读取本机服务状态，请刷新重试。")
    : d.status?.phase === "stopping" && d.status.error === "PROCESS_STOP_FAILED"
      ? localMessage(lang, d.status.error, "stop")
    : !locked && d.startIssue ? localMessage(lang, d.startIssue)
    : d.issue ? localMessage(lang, d.issue.cause, d.issue.phase)
    : locked ? "" : result?.gap ? spaceMessage(lang, result)
    : options.missing ? tr("Your saved model is unavailable. Choose another model or Automatic.",
      "已保存的模型暂不可用。请在自定义配置里更换模型或改为自动。")
    : deficit ? tr("The last check needed another " + fmtDeficit(deficit) + " for temporary data. Free space and refresh.",
      "上次检查时，临时数据还需 " + fmtDeficit(deficit) + " 空间。请清理后刷新。")
    : error && (!terminal || previewDenied(error)) ? localMessage(lang, error, "inspect")
    : terminal ? localMessage(lang, d.status?.error, "start") : "";
  const verdict = !inTauri() ? tr("Desktop preview", "桌面预览")
    : !result ? (d.online ? "" : tr("Checking this computer for a suitable model…", "正在为这台电脑匹配模型…"))
    : result.plan.status !== "estimated" ? tr("We'll check the full model before startup.", "启动前会用完整模型复核。")
    : result.basis?.startsWith("measured:") ? tr("Verified under matching conditions.", "已在相同条件下验证。")
    : result.plan.installed ? tr("Estimated to fit.", "预计可运行。")
    : tr("Estimated to fit this computer.", "本机资源预计可满足运行要求。");
  // Unknown estimates are advisory. The host alone authorizes the transfer.
  const blocked = !!issue || options.missing || !!result?.gap || result?.plan.status === "blocked" ||
    previewDenied(preview?.issue);
  // The button already works during the preview debounce. Only an explicit
  // zero for both amounts means no transfer is currently expected.
  const transfer = result && (result.remaining > 0 || result.restart > 0) ? result : undefined;
  const downloadHint = blocked || !d.online || transfer ? ""
    : !preview ? tr("Estimating download size. Starting may download tens of GB.",
      "正在估算下载量。启动时可能下载数十 GB。")
    : result?.remaining === 0 && result.restart === 0
      ? tr("No download expected. Starting may fetch missing files.",
        "目前预计无需下载，启动时可能补齐缺失文件。")
      : tr("Download size unknown. Starting may download tens of GB.",
        "下载量暂时未知。启动时可能下载数十 GB。");
  const verification = [!message && verdict, downloadHint].filter(Boolean).join(lang === "zh" ? "" : " ");
  const change = (next: LocalIntentSettings) => {
    setSettingsError(false);
    void p.onSettings(next).catch(() => setSettingsError(true));
  };
  useEffect(() => { setRequested(p.appIntent); }, [p.appIntent]);
  useEffect(() => { if (!d.engaged) setRequested(undefined); }, [d.engaged]);
  const title = d.ready ? tr("Running locally", "本机服务已就绪") :
    options.explicit ? tr("Selected model", "已选模型") : tr("Automatic selection", "自动推荐");
  const refreshLabel = tr("Refresh device", "刷新设备");
  return <main className="local-service">
    <header className="local-heading">
      <h2>{tr("Local AI", "本机 AI")}</h2>
      <div className="local-device">
        <LocalIcon name="gpu" /><span>{snap.gpu_name || snap.hostname}</span>
        {snap.source === "dev-fixture" && <small>{tr("Preview", "示例")}</small>}
        {(!locked || d.unreachable) && <button type="button" onClick={() => {
          d.refresh();
          if (!locked) p.refresh();
        }} title={refreshLabel} aria-label={refreshLabel}><LocalIcon name="refresh" /></button>}
      </div>
    </header>
    <section className="local-overview model-detail" aria-labelledby="service-model">
      <div className="service-summary">
        <div className="service-name">
          {selected ? <ModelMark model={selected} /> : <LocalIcon name="auto" />}
          <div>
            <span className={"service-state" + (d.ready ? " is-live" : "")}>{title}</span>
            <h3 id="service-model">{selected ? getModel(selected).label : tr("Choose for me", "自动匹配本机模型")}</h3>
          </div>
        </div>
        <div className="service-actions">
          {d.ready ? <>
            <button className="linkbtn local-stop" onClick={d.stop}>{tr("Stop", "停止服务")}</button>
            <button className="btn-secondary" onClick={() => setRequested({})}>{tr("Connect an app", "接入应用")}</button>
            <button className="btn-primary" onClick={p.onOpenChat}>{tr("Start chatting", "开始聊天")}</button>
          </> : d.status?.phase === "ready" && !pending ?
            <button className="btn-secondary" onClick={d.stop}>{tr("Stop", "停止服务")}</button>
          : locked ? <button key="cancel" className="btn-secondary" disabled={d.cancelling || d.stopping}
            onClick={event => { if (event.detail < 2) d.cancel(); }}>{d.stopping ? tr("Stopping…", "正在停止…") : tr("Cancel", "取消")}</button>
          : <button key="start" className="btn-primary" disabled={blocked || !d.online}
            aria-describedby={transfer || downloadHint ? "local-download" : undefined}
            onClick={() => void d.start()}><LocalIcon name="start" />
            {terminal || d.issue?.phase === "start" ? tr("Retry", "重试") : tr("Start service", "启动服务")}
          </button>}
        </div>
      </div>
      {message && <p role="alert">{message}</p>}
      {pending ? <Progress deployment={d} /> : d.ready ? <>
        {current && <p>{current.quant} · {ctxLabel(current.ctxTokens)}</p>}{p.children}
      </> : d.engaged ? <p role="status">{(d.engine?.state === "running" && d.engine.pid !== d.status?.pid) ||
        d.stats?.engine_state === "ready" || d.stats?.engine_state === "failed"
        ? tr("The active service changed. Stop and restart.", "运行中的服务与本次配置不符，请停止后重试。")
        : tr("Checking the active service…", "正在核对运行中的服务…")}</p> : <>
        {verification && <div className="local-verification" role="status"
          id={downloadHint ? "local-download" : undefined}>{verification}</div>}
        {d.status?.phase === "cancelled" && <p role="status">{tr("Cancelled. Verified files are kept.", "已取消，已校验的文件会保留。")}</p>}
        {transfer && <div className="local-transfer" id="local-download">
          <span>{tr("Download", "待下载")} <strong>{fmtBytes(transfer.remaining)}</strong></span>
          {transfer.restart > transfer.remaining && <small>{tr("Repair up to", "修复最多")} {fmtBytes(transfer.restart)}</small>}
        </div>}
      </>}
      <LocalResources key={d.ready ? [d.status?.jobId, d.status?.attemptId, d.status?.pid].join("-") : "preview"}
        snap={snap} plan={plan} visible={p.visible} modelDir={s.modelDir}
        ready={d.ready} pid={d.engine?.pid ?? null} startedAt={d.engine?.startedAt ?? null}
        free={result?.available ?? (snap.source === "dev-fixture" ? snap.disk_avail : null)} />
    </section>
    {!locked && d.startIssue !== "SETTINGS_NEWER" && <>
      <button className="customize-service" aria-expanded={custom} aria-controls="local-options"
        onClick={() => setCustom(value => !value)}>
        <LocalIcon name="expand" />{tr("Customize", "自定义配置")}
      </button>
      <div id="local-options" hidden={!custom}>
        {custom && <Advanced {...p} options={options} automaticQuant={result?.pin.quant} change={change} />}
      </div>
    </>}
    {d.ready && d.status && <LocalApplications key={[d.status.jobId, d.status.attemptId, d.status.pid].join("-")}
      status={d.status} intent={requested} windows={snap.os === "windows"} refresh={d.refresh}
      access={p.applicationAccess} />}
  </main>;
}
