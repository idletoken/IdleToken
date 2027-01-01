// Markdown rendering for assistant replies.
//
// WHY (2026-08-11). The thread rendered replies as `white-space: pre-wrap`
// plain text, so every model answer arrived full of literal `**bold**`,
// `### heading` and `* item` — the single thing that made the chat read as
// unfinished next to ChatGPT/Claude/Gemini, all of which render markdown.
//
// WHY A LIBRARY. Hand-rolling looks like an afternoon (bold, headings, fences)
// and then never ends: nested lists, fences containing backticks, tables,
// links, escaping. And a hand-rolled renderer that reaches for
// dangerouslySetInnerHTML turns model output into an XSS vector in a desktop
// app that also holds the user's local settings. react-markdown builds a React
// tree and never touches innerHTML, so untrusted text stays text — raw HTML in
// the reply is inert by default because we do not enable rehype-raw.
//
// StreamingMarkdown keeps the changing tail out of the full GFM parser.
// Once settled the whole reply is parsed together, including references and
// lists that span multiple blocks.
import { memo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { copyText } from "./copyText";
import { useI18n } from "./i18n";

// Text-only hosts can remove the browser launcher and image renderer at build time.
declare const __TEXT_ONLY_CHAT__: boolean;
const textOnly = typeof __TEXT_ONLY_CHAT__ !== "undefined" && __TEXT_ONLY_CHAT__;

function CodeBlock(props: { text: string; lang: string }) {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  return (
    <div className="md-code">
      <div className="md-code__bar">
        <span className="md-code__lang">{props.lang || "text"}</span>
        <button
          className="md-code__copy"
          onClick={() => {
            void copyText(props.text).then(
              () => { setCopied(true); setTimeout(() => setCopied(false), 1400); },
              () => {},   // clipboard denied: stay silent rather than claim success
            );
          }}
        >
          {copied ? t("chat.copied") : t("chat.copy")}
        </button>
      </div>
      <pre><code>{props.text}</code></pre>
    </div>
  );
}

/** Assistant text as markdown. Memoised on the text so an unrelated re-render
 *  (a sibling message streaming) does not re-parse every finished message. */
const Markdown = memo(function Markdown(props: { text: string }) {
  return (
    <div className="md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          // Fenced blocks get the bar + copy button; inline code stays inline.
          code({ className, children, ...rest }) {
            const text = String(children ?? "");
            // react-markdown 10 drops the `inline` prop: a fenced block is the
            // one whose parent is <pre>, which shows up here as a trailing
            // newline plus (usually) a language class. Checking for the newline
            // keeps single-line fences working too, since remark always ends a
            // fence's content with one.
            const lang = /language-(\w+)/.exec(className || "")?.[1] ?? "";
            const fenced = lang !== "" || text.includes("\n");
            if (!fenced) return <code className="md-inline" {...rest}>{children}</code>;
            return <CodeBlock text={text.replace(/\n$/, "")} lang={lang} />;
          },
          // <pre> is emitted around our own block, which already renders one.
          pre({ children }) { return <>{children}</>; },
          // Links open in the system browser, never navigate the app shell —
          // a model-authored href that replaced the window would strand the
          // user in a page with no way back to the client.
          a({ href, children }) {
            if (textOnly) return <span>{children}</span>;
            return (
              <a href={href} target="_blank" rel="noreferrer noopener"
                 onClick={(e) => {
                   e.preventDefault();
                   if (!href || !/^https?:\/\//i.test(href)) return;
                   void import("@tauri-apps/plugin-shell")
                     .then((m) => m.open(href))
                     .catch(() => window.open(href, "_blank", "noopener"));
                 }}>
                {children}
              </a>
            );
          },
          // Remote images are NOT loaded (2026-08-20, audit A-P2-3).
          //
          // A reply is untrusted text, and `![](https://someone/pixel.png)` in
          // one turns this window into a beacon: the fetch happens with no
          // interaction, and it tells whoever owns that host that this machine
          // read this reply — from the product whose entire claim is that
          // nothing about a conversation leaves the machine. There is nothing
          // the model can legitimately illustrate an answer with, either: it
          // has no images to serve.
          //
          // The CSP in tauri.conf.json (`img-src 'self' data:`) is the
          // backstop; this renderer is the part that says so out loud instead
          // of leaving a silently broken image icon. `data:` images — the ones
          // that arrive inside the reply and need no network — still render.
          img({ src, alt }) {
            if (textOnly) return <span>{alt || ""}</span>;
            const inline = typeof src === "string" && src.startsWith("data:");
            if (inline) return <img src={src} alt={alt ?? ""} className="md-img" />;
            return (
              <span className="md-img-blocked" title={typeof src === "string" ? src : undefined}>
                {alt ? `🖼 ${alt}` : "🖼"}
              </span>
            );
          },
          table({ children }) { return <div className="md-tablewrap"><table>{children}</table></div>; },
        }}
      >
        {props.text}
      </ReactMarkdown>
    </div>
  );
});

/** Only split for display during generation. Completed blocks are memoised.
 *  Keep blank lines inside fenced code, including partially received fences.
 *  The mutable tail stays React text, so it cannot load links, HTML or images. */
export const StreamingMarkdown = memo(function StreamingMarkdown({ text }: { text: string }) {
  const blocks = [];
  let start = 0;
  let fence: { marker: string; lang: string } | undefined;
  const finish = (end: number) => {
    const block = text.slice(start, end);
    if (block.trim()) blocks.push(<Markdown key={start} text={block} />);
    start = end;
  };
  for (const line of text.matchAll(/^ {0,3}(`{3,}|~{3,})([^\n]*)\n|^[ \t]*\n/gm)) {
    const pos = line.index!;
    const end = pos + line[0].length;
    const [, marker, info] = line;
    if (fence) {
      if (marker?.startsWith(fence.marker) && !info.trim()) {
        blocks.push(<CodeBlock key={start} lang={fence.lang} text={text.slice(start, pos).replace(/\r?\n$/, "")} />);
        start = end;
        fence = undefined;
      }
    } else if (marker) {
      finish(pos);
      fence = { marker, lang: info.trim().split(/\s+/, 1)[0] };
      start = end;
    } else {
      finish(end);
    }
  }
  const tail = text.slice(start);
  if (fence) blocks.push(<CodeBlock key={start} lang={fence.lang} text={tail} />);
  else if (tail) blocks.push(<div key={start} className="chat-msg__text">{tail}</div>);
  return <div className="md-stream">{blocks}</div>;
});

export default Markdown;
