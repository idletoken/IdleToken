import { useEffect, useState } from "react";
import { useI18n } from "./i18n";
import { validApiToken } from "./localHealth";

// Existing credentials are never placed in this field. Clearing a draft,
// dismissing the page or losing focus cannot disable authentication.
export function LocalTokenSetting({ configured, disabled, onChange }: {
  configured: boolean;
  disabled: boolean;
  onChange: (apiToken: string) => void | Promise<void>;
}) {
  const zh = useI18n().lang === "zh";
  const [draft, edit] = useState("");
  const [saving, setSaving] = useState(false);
  const [result, notice] = useState<"failed" | "set" | "off">();
  useEffect(() => { if (disabled) { edit(""); notice(undefined); } }, [disabled]);
  const invalid = !!draft && (draft.trim() !== draft || !validApiToken(draft));
  const apply = async (value: string) => {
    if (disabled || saving || (value && invalid)) return;
    setSaving(true);
    try {
      await onChange(value);
      edit("");
      notice(value ? "set" : "off");
    } catch { notice("failed"); }
    finally { setSaving(false); }
  };
  const label = zh ? "本机 API 令牌" : "Local API token";
  return <section className="local-token-setting" aria-label={label}>
    <label>{label}
      <input type="password" className="field__input" autoComplete="new-password" spellCheck={false}
        placeholder={configured ? zh ? "已设置，输入新令牌可替换" : "Set. Enter a new token to replace it"
          : zh ? "可选" : "Optional"}
        value={draft} disabled={disabled || saving} aria-invalid={invalid}
        onChange={e => { edit(e.target.value); notice(undefined); }} />
    </label>
    <div>
      <button className="btn-secondary" type="button" disabled={disabled || saving || !draft || invalid}
        onClick={() => void apply(draft)}>{zh ? "设置令牌" : "Set token"}</button>
      <button className="linkbtn" type="button" disabled={disabled || saving || !!draft}
        onClick={() => void apply("")}>{zh ? "关闭本机鉴权" : "Turn off local authentication"}</button>
    </div>
    <p className="setting-hint" role="status">
      {disabled ? zh ? "请先停止服务，再修改令牌。" : "Stop the service before editing the token."
        : invalid ? zh ? "请移除首尾空格和控制字符，令牌最长 4096 字节。"
          : "Remove surrounding spaces and control characters. Maximum 4096 bytes."
        : result === "failed" ? zh ? "设置未保存，请重试。" : "Could not save this setting. Retry."
        : result === "off" ? zh ? "下次启动服务时将关闭本机鉴权。" : "Local authentication will be off at the next start."
        : result === "set" ? zh ? "已设置。重新打开客户端后需再次输入。" : "Set. Enter it again after reopening the app."
        : zh ? "新令牌仅在本次打开客户端期间有效。请在调用应用里通过环境变量 IDLETOKEN_API_TOKEN 引用。"
          : "New tokens last for this session. In other apps, reference the IDLETOKEN_API_TOKEN environment variable."}
      {!disabled && !invalid && /[^\x00-\x7f]/.test(draft) && <><br />{zh
        ? "部分应用只接受英文字母、数字和英文符号。此检查在本机完成，不显示或修改令牌。"
        : "Some apps only accept English letters, digits and basic punctuation. This local check never displays or changes your token."}</>}
    </p>
  </section>;
}
