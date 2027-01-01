import type { Lang } from "./i18n";
import type { ServicePin } from "./localHealth";
import { validPin, validStatus, type DeploymentStatus } from "./deploymentState";

export type Protocol = "OpenAI" | "Claude Code";

// The job and attempt are part of the identity even when a replacement
// happens to expose the same port, model and context.
export function sameService(current: DeploymentStatus, latest: DeploymentStatus) {
  const a = current.pin, b = latest.pin;
  return current.phase === "ready" && latest.phase === "ready" && validStatus(current) && validStatus(latest) &&
    current.pid === latest.pid &&
    current.jobId === latest.jobId && current.attemptId === latest.attemptId &&
    validPin(a) && validPin(b) && a.packageKey === b.packageKey && a.modelId === b.modelId &&
    a.quant === b.quant && a.ctxTokens === b.ctxTokens && a.apiPort === b.apiPort &&
    a.authRequired === b.authRequired;
}

// Interpolate only verified, shell-safe identifiers. No credential parameter
// exists here. Unauthenticated services must also work in clients that omit
// an API key entirely.
export function connection(pin: ServicePin, protocol: Protocol, windows: boolean, lang: Lang) {
  if (!validPin(pin)) throw new Error("LOCAL_NOT_READY");
  const claude = protocol === "Claude Code";
  const address = "http://127.0.0.1:" + pin.apiPort + (claude ? "/apps/claude-code" : "/apps/openai/v1");
  const fields = [[claude ? "ANTHROPIC_BASE_URL" : "Base URL", address],
    [claude ? "ANTHROPIC_MODEL" : "Model", pin.modelId]];
  if (pin.authRequired) fields.push([claude ? "ANTHROPIC_AUTH_TOKEN" : "API Key",
    windows ? "$env:IDLETOKEN_API_TOKEN" : "$IDLETOKEN_API_TOKEN"]);
  const environment = claude ? fields.map(([name, value]) =>
    (windows ? "$env:" + name + " = " : "export " + name + "=") + '"' + value + '"').join("\n") : "";
  const shell = windows ? "PowerShell" : "Shell";
  const prompt = lang === "zh" ? [
    "请帮我把这台电脑上运行的 IdleToken 接入我常用的应用。若我没有说应用名，请先问我。",
    claude ? "请为 Claude Code 新增一个名为「IdleToken 本机」的独立启动配置，使用下面的 " + shell + " 环境变量。"
      : "请新增一个名为「IdleToken 本机」的 OpenAI 兼容配置，服务地址为 " + address + "，模型为 " + pin.modelId + "。",
    "保留原有配置和默认项，服务只在本机使用，不开放网络端口，不展示密钥，也不要沿用其他服务的凭据。",
    pin.authRequired ? "鉴权时只引用本机环境变量 IDLETOKEN_API_TOKEN，不要读取、打印或保存它的值。" : "",
    "仅为这次接入检查添加请求头 X-IdleToken-Local-Only: 1。应用不支持时，先确认请求不会转发再测试，保留我的转发设置。请通过目标应用发送一条不含私人内容的短消息，核对本机地址、模型和回复，有调用记录时一并核对。成功后告诉我怎样选用。无法操作这台电脑时，请给出对应版本的界面步骤。",
    environment ? "\n\n" + environment : "",
  ].join("") : [
    "Help me connect IdleToken on this computer to my usual app. Ask which app I mean if I have not named it.",
    claude ? 'Create a separate Claude Code launch profile named “IdleToken Local” using the ' + shell + " environment below."
      : 'Create an OpenAI-compatible profile named “IdleToken Local” using ' + address + " and model " + pin.modelId + ".",
    "Preserve existing settings and defaults. Use loopback only. Keep network ports closed and credentials private. Do not reuse credentials from other services.",
    pin.authRequired ? "For authentication, reference the local IDLETOKEN_API_TOKEN environment variable without reading, printing or saving its value." : "",
    "For the connection check only, add the request header X-IdleToken-Local-Only: 1. If the app cannot set it, first verify that the request will stay local. Leave my forwarding settings unchanged.",
    "Send a short, non-private message through the target app. Check the local address, model and reply, and the matching request record if available. Explain how to select this profile. If you cannot operate this computer, give the steps for my version of the app.",
  ].filter(Boolean).join(" ") + (environment ? "\n\n" + environment : "");
  return { address, fields, environment, shell, prompt };
}
