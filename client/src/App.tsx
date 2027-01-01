import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import Chat from "./Chat";
import { LocalService } from "./LocalService";
import { LocalTokenSetting } from "./LocalTokenSetting";
import StoredModels from "./StoredModels";
import { useLocalDeployment } from "./localDeployment";
import { editLocal, type LocalIntentSettings } from "./localIntent";
import { defaults, loadPreferences, savePreferences } from "./settings";
import { hydrateCatalog, startCatalogSync, useCatalogAfterDeployment } from "./catalogSync";
import { watchCatalog } from "./distribution";
import { getModel } from "./models";
import { inTauri } from "./nativeHost";
import type { NodeSnapshot, ProbeJson } from "./types";
import { useI18n } from "./i18n";

type View = "service" | "chat" | "settings";
type Update = (value: LocalIntentSettings) => Promise<void>;

function Settings({ settings: s, locked, update, refresh }: {
  settings: LocalIntentSettings;
  locked: boolean;
  update: Update;
  refresh: () => void;
}) {
  const { lang } = useI18n();
  const t = (en: string, zh: string) => lang === "zh" ? zh : en;
  const [failed, fail] = useState(false);
  const [port, setPort] = useState(String(s.apiPort));
  const [limit, setLimit] = useState(String(s.maxTokens));
  const validPort = /^\d+$/.test(port) && +port > 0 && +port <= 65535;
  const validLimit = /^\d+$/.test(limit) && +limit <= 2147483647;
  const change = async (value: LocalIntentSettings) => {
    fail(false);
    try { await update(value); } catch { fail(true); }
  };
  // Native dialogs can return after another save, a service start or a
  // page change. Never replace newer settings with the old dialog snapshot.
  const picker = useRef(0);
  useLayoutEffect(() => () => { ++picker.current; }, [s, locked]);
  const choose = async () => {
    if (locked) return;
    const id = ++picker.current;
    try {
      const path = await open({ directory: true, multiple: false });
      if (id === picker.current && typeof path === "string" && path)
        await change(editLocal(s, { modelDir: path }));
    } catch { if (id === picker.current) fail(true); }
  };
  return <main className="preferences">
    <h2>{t("Local settings", "本机设置")}</h2>
    <fieldset disabled={locked}>
      <legend>{t("Model folder", "模型目录")}</legend>
      <StoredModels modelDir={s.modelDir} locked={locked} onChanged={refresh} />
      <div>
        <button className="btn-secondary" onClick={() => void choose()}>{t("Choose folder", "选择目录")}</button>
        {s.modelDir && <button className="linkbtn" onClick={() => void change(editLocal(s, { modelDir: "" }))}>
          {t("Use default", "使用默认目录")}
        </button>}
      </div>
      <small>{t("Changing the folder keeps existing files in place.", "修改目录不会移动或删除已有文件。")}</small>
    </fieldset>
    <fieldset disabled={locked}>
      <legend>{t("Local API", "本机 API")}</legend>
      <label>{t("Loopback port", "本机端口")}
        <input type="text" inputMode="numeric" value={port} aria-invalid={!validPort}
          onChange={e => setPort(e.currentTarget.value)} />
      </label>
      <small>{t("Choose a port from 1 to 65535. Set it explicitly to keep it fixed.",
        "可用范围为 1 至 65535。手动设置后将固定使用此端口。")}</small>
      <div>
        <button className="btn-secondary" disabled={!validPort} onClick={() => void change(editLocal(s, { apiPort: +port }))}>
          {t("Set port", "设置端口")}
        </button>
        <button className="linkbtn" onClick={() => {
          setPort("8000");
          void change(editLocal(s, { apiPort: 8000 }, { apiPort: "auto" }));
        }}>{t("Automatic", "自动")}</button>
        <small>{s.origins.apiPort === "auto" ? t("Automatic", "自动") : s.apiPort}</small>
      </div>
      <LocalTokenSetting configured={!!s.apiToken} disabled={locked}
        onChange={apiToken => update(editLocal(s, { apiToken }))} />
    </fieldset>
    <fieldset disabled={locked}>
      <legend>{t("Chat", "聊天")}</legend>
      <label>{t("Reply limit in tokens", "回复词元上限")}
        <input type="text" inputMode="numeric" value={limit} aria-invalid={!validLimit}
          onChange={e => setLimit(e.currentTarget.value)} />
      </label>
      <small>{t("Use 0 for no extra limit.", "填 0 表示不额外限制。")}</small>
      <button className="btn-secondary" disabled={!validLimit || +limit === s.maxTokens}
        onClick={() => void change(editLocal(s, { maxTokens: +limit }))}>{t("Save limit", "保存上限")}</button>
    </fieldset>
    {failed && <p role="alert">{t("Could not save changes. Retry.", "未能保存更改，请重试。")}</p>}
  </main>;
}

function Dashboard({ initial }: { initial: LocalIntentSettings }) {
  const { lang, setLang } = useI18n();
  const t = (en: string, zh: string) => lang === "zh" ? zh : en;
  const [view, show] = useState<View>("service");
  const [settings, setSettings] = useState(initial);
  const [snap, setSnap] = useState<NodeSnapshot | null>(null);
  const [failed, fail] = useState(false);
  const [, catalogRevision] = useState(0);
  const serial = useRef(0);
  const deployment = useLocalDeployment(settings, snap);
  const locked = deployment.busy || deployment.engaged || deployment.stopping;
  useCatalogAfterDeployment(deployment.online, locked);
  const update: Update = async next => {
    if (locked) throw new Error("SERVICE_ACTIVE");
    savePreferences(next);
    setSettings(next);
  };
  const probe = useCallback(async () => {
    const ticket = ++serial.current;
    fail(false);
    try {
      const info = await invoke<ProbeJson>("probe_resources", { maxVramMb: 0, maxRamMb: 0 });
      if (ticket === serial.current) setSnap({ ...info, source: "engine", probedAt: Date.now() });
    } catch {
      if (ticket === serial.current) fail(true);
    }
  }, []);
  useEffect(() => {
    const unsubscribe = watchCatalog(() => catalogRevision(r => r + 1));
    const unsync = startCatalogSync();
    void probe();
    return () => { serial.current++; unsubscribe(); unsync?.(); };
  }, [probe]);
  const active = deployment.active;
  const model = getModel(active?.modelId ?? settings.modelId);
  const pages = { service: t("Service", "本机服务"), chat: t("Chat", "聊天"), settings: t("Settings", "设置") };
  return <div className="desktop">
    <header className="masthead">
      <strong><img alt="" src="/brand/IdleToken_icon.svg" />IdleToken</strong>
      <nav>{(Object.keys(pages) as View[]).map(key => <button key={key} aria-current={view === key ? "page" : undefined}
        onClick={() => show(key)}>{pages[key]}</button>)}</nav>
      <button className="locale" onClick={() => setLang(lang === "zh" ? "en" : "zh")}>
        {t("中文", "EN")}
      </button>
    </header>
    <div hidden={view !== "service"} className="screen">
      {settings.requireApiToken && !settings.apiToken &&
        <p role="alert" className="local-notice">
          {t("Enter your API token again or explicitly turn off authentication.", "请重新输入 API 令牌或明确关闭本机鉴权。")}
          <button className="linkbtn" onClick={() => show("settings")}>{pages.settings}</button>
        </p>}
      {failed && <p role="alert" className="local-notice">
        {t("Could not read this computer’s resources.", "未能读取本机资源。")}
        <button className="linkbtn" onClick={() => void probe()}>{t("Retry", "重试")}</button>
      </p>}
      {snap ? <LocalService settings={settings} deployment={deployment} snap={snap} visible={view === "service"}
        refresh={() => void probe()} onSettings={update} onOpenChat={() => show("chat")} /> :
        !failed && <p role="status" className="local-notice">{t("Checking this computer…", "正在检查本机设备…")}</p>}
    </div>
    <div className="screen" hidden={view !== "settings"}>
      {view === "settings" && <Settings settings={settings} locked={locked} update={update}
        refresh={() => void probe()} />}
    </div>
    <div className="conversation" hidden={view !== "chat"}>
      <Chat visible={view === "chat"} identity={null} source="engine" service={deployment.status}
        machines={deployment.ready ? 1 : 0}
        api={deployment.ready ? deployment.api : null} apiToken="" modelId={active?.modelId ?? model.id}
        quant={active?.quant ?? settings.quant} modelLabel={model.label}
        vision={deployment.ready && deployment.stats?.vision === true} packageKey={active?.packageKey}
        maxTokens={settings.maxTokens} onGoCluster={() => show("service")} />
    </div>
  </div>;
}

export function App() {
  const { lang } = useI18n();
  const [initial, setInitial] = useState(loadPreferences);
  const [loaded, ready] = useState(false);
  useEffect(() => { void hydrateCatalog().finally(() => ready(true)); }, []);
  if (!inTauri()) return <p className="local-notice">{lang === "zh" ? "请使用桌面应用启动本机服务。" : "Open the desktop app to start local inference."}</p>;
  if (!initial) return <div className="local-notice" role="alert">
    {lang === "zh" ? "本机偏好设置无法读取。服务保持关闭。" : "Local preferences could not be read. The service is stopped."}
    <button className="btn-secondary" onClick={() => {
      try { const next = defaults(); savePreferences(next); setInitial(next); } catch { /* Keep service stopped. */ }
    }}>{lang === "zh" ? "恢复默认配置" : "Reset preferences"}</button>
  </div>;
  return loaded ? <Dashboard initial={initial} /> :
    <p className="local-notice" role="status">{lang === "zh" ? "正在读取模型目录…" : "Reading the model catalog…"}</p>;
}
