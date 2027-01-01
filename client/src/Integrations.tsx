import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { useI18n } from "./i18n";
import { connection, sameService, type Protocol } from "./localConnection";
import { serviceInstance, validPin, type DeploymentStatus } from "./deploymentState";
import { copyText } from "./copyText";

type CheckCopy = () => Promise<boolean>;
type CopyResult = "copied" | "failed" | "changed";

// Desktop WebKit may drop user activation across the first IPC reply.
// Start the write in the click handler but supply no bytes until the host
// confirms the running instance. A rejected item leaves the clipboard alone.
async function copyVerified(text: string, current: () => boolean, check?: CheckCopy): Promise<CopyResult> {
  if (check) {
    const approved = check().catch(() => false);
    let write: Promise<boolean> | undefined;
    if (typeof navigator.clipboard?.write === "function" && typeof ClipboardItem === "function") {
      const data = approved.then(valid => {
        if (!valid || !current()) throw new Error("LOCAL_NOT_READY");
        return new Blob([text], { type: "text/plain" });
      });
      // A denied write can reject without the browser consuming the item.
      void data.catch(() => {});
      try {
        const item = new ClipboardItem({ "text/plain": data });
        write = navigator.clipboard.write([item]).then(() => true, () => false);
      } catch {
        write = Promise.resolve(false);
      }
    }
    if (!await approved || !current()) return "changed";
    if (write) return await write ? "copied" : "failed";
  }
  try { await copyText(text); return "copied"; }
  catch { return "failed"; }
}

type CopyProps = {
  text: string;
  label?: string;
  compact?: boolean;
  check?: CheckCopy;
  onFailure?: () => void;
};

export function CopyValue({ text, label, compact = false, check, onFailure }: CopyProps) {
  const zh = useI18n().lang === "zh";
  const [state, setState] = useState<CopyResult | "">("");
  const sequence = useRef(0);
  useLayoutEffect(() => {
    setState("");
    return () => { sequence.current++; };
  }, [text]);
  useEffect(() => {
    if (!state) return;
    const id = window.setTimeout(() => setState(""), 2200);
    return () => window.clearTimeout(id);
  }, [state]);
  const caption = state === "copied" ? zh ? "已复制 ✓" : "Copied ✓" :
    state === "changed" ? zh ? "请刷新后重试" : "Refresh and retry" :
    state === "failed" ? zh ? "请手动复制" : "Select and copy" : label ?? (zh ? "复制" : "Copy");
  return <button type="button" className={compact ? "linkbtn local-copy-field" : "linkbtn"}
    title={compact ? caption : undefined} aria-label={compact ? caption : undefined} aria-live="polite" onClick={async () => {
      const request = ++sequence.current;
      const current = () => request === sequence.current;
      const result = await copyVerified(text, current, check);
      if (!current()) return;
      setState(result);
      if (result === "failed") onFailure?.();
    }}>{compact && state !== "failed" && state !== "changed" ?
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {state === "copied" ? <path d="m5 12 4 4L19 6" /> : <>
        <rect x="8" y="8" width="13" height="13" rx="3" />
        <path d="M15 5a2 2 0 0 0-2-2H6a3 3 0 0 0-3 3v7a2 2 0 0 0 2 2" />
      </>}
    </svg> : caption}</button>;
}

// A clipboard action establishes an address dependency. Re-read the host
// immediately before copying. A rejected or stale pin never reaches the OS.
export function useCopyCheck(status: DeploymentStatus, refresh: () => void): CheckCopy {
  const current = useRef<DeploymentStatus | null>(status);
  current.current = status;
  useEffect(() => {
    current.current = status;
    return () => { current.current = null; };
  }, [status]);
  return async () => {
    try {
      const latest = await invoke<DeploymentStatus>("local_deployment_status");
      if (!current.current || !sameService(status, current.current) || !sameService(status, latest))
        throw new Error("LOCAL_NOT_READY");
      const service = serviceInstance(status);
      if (!service) throw new Error("LOCAL_NOT_READY");
      await invoke("local_deployment_integrated", { service });
      const committed = await invoke<DeploymentStatus>("local_deployment_status");
      if (current.current && sameService(status, current.current) && sameService(status, committed)) return true;
    } catch { /* A stale address must never reach the clipboard. */ }
    refresh();
    return false;
  };
}

export type AppIntent = { kind?: "openai" | "claude-code" | "continue" };
export type ApplicationAccess = { confirmed: boolean; verify: CheckCopy; refresh: () => void };

export function LocalApplications({ status, intent, windows, refresh, access }: {
  status: DeploymentStatus;
  intent?: AppIntent;
  windows: boolean;
  refresh: () => void;
  access?: ApplicationAccess;
}) {
  const { lang } = useI18n();
  const zh = lang === "zh";
  const [protocol, choose] = useState<Protocol>(intent?.kind === "claude-code" ? "Claude Code" : "OpenAI");
  const panel = useRef<HTMLElement>(null);
  const checkInstance = useCopyCheck(status, refresh);
  const check = async () => {
    if (access && !await access.verify()) { access.refresh(); return false; }
    return checkInstance();
  };
  const [manual, setManual] = useState(false);
  useEffect(() => {
    if (!intent) return;
    if (intent.kind) choose(intent.kind === "claude-code" ? "Claude Code" : "OpenAI");
    panel.current?.focus({ preventScroll: true });
    panel.current?.scrollIntoView({ block: "nearest" });
  }, [intent]);
  useEffect(() => { setManual(false); }, [protocol, lang]);
  if (status.phase !== "ready" || !validPin(status.pin)) return null;
  if (access && !access.confirmed) return <section className="ac-surface local-apps" ref={panel} tabIndex={-1}>
    <div className="ac-line">
      <span role="status">{zh ? "正在核对运行中的模型…" : "Checking the active model…"}</span>
      <button type="button" className="linkbtn" onClick={() => { refresh(); access.refresh(); }}>
        {zh ? "刷新" : "Refresh"}
      </button>
    </div>
  </section>;
  const { fields, environment, shell, prompt } = connection(status.pin, protocol, windows, lang);
  return <section className="ac-surface local-apps" ref={panel} tabIndex={-1} aria-labelledby="local-apps-title">
    <div className="ac-heading">
      <h3 id="local-apps-title">{zh ? "接入应用" : "Connect an app"}</h3>
      <div className="ac-pick" role="group" aria-label={zh ? "API 协议" : "API protocol"}>
        {(["OpenAI", "Claude Code"] as const).map(name =>
          <button key={name} type="button" aria-pressed={protocol === name} onClick={() => choose(name)}>{name}</button>)}
      </div>
      <div className="agent-copy">
        <CopyValue text={prompt} check={check} label={zh ? "复制给智能体" : "Copy for an agent"}
          onFailure={() => setManual(true)} />
      </div>
    </div>
    <p className="agent-hint">{zh
      ? "将指令粘贴给智能体，告诉它你想接入哪款应用。"
      : "Paste the instructions into your agent and tell it which app to connect."}</p>
    {manual && <textarea readOnly value={prompt} rows={5} onFocus={event => event.currentTarget.select()}
      aria-label={zh ? "智能体配置指令" : "Agent instructions"} />}
    <div id="app-connection">
      {environment ? <>
        <div className="connection-env">
          <span>{shell}</span><CopyValue text={environment} check={check} label={zh ? "复制配置" : "Copy setup"} />
        </div>
        <pre className="local-app-setup" tabIndex={0} aria-label={shell}><code>{environment}</code></pre>
        <p className="agent-hint">{zh
          ? "请使用独立的 Claude Code 配置，在未加载其他服务密钥的终端中运行。"
          : "Use a separate Claude Code profile in a terminal with no keys from other services."}</p>
      </> : <dl className="local-connection">
        {fields.map(([name, value]) => <div key={name}>
          <dt>{name}</dt>
          <dd><code>{value}</code><CopyValue compact text={value} check={check}
            label={(zh ? "复制 " : "Copy ") + name} /></dd>
        </div>)}
      </dl>}
      {status.pin.authRequired && <small className="local-token-note">
        {zh ? "请先设置本机环境变量 IDLETOKEN_API_TOKEN。" : "Set the IDLETOKEN_API_TOKEN environment variable first."}
      </small>}
    </div>
  </section>;
}
