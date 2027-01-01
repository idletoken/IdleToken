import { unzipSync } from "fflate";
import { AttachmentError } from "./chatFiles";

// Only extract text. No rendering, macros, external relationships, OCR,
// remote lookups or password prompts. The caller also checks UTF-8 bytes.
export async function extract(data: Uint8Array, format: string, limit: number): Promise<string> {
  const parts: string[] = [];
  function add(text: string) {
    limit -= text.length + (parts.length ? 1 : 0);
    if (limit < 0) throw new AttachmentError("budget");
    parts.push(text);
  }
  if (format === "pdf") {
    const pdf = await import("pdfjs-dist/legacy/build/pdf.mjs");
    pdf.GlobalWorkerOptions.workerSrc = new URL("pdfjs-dist/legacy/build/pdf.worker.min.mjs", import.meta.url).href;
    const job = pdf.getDocument({ data, isEvalSupported: false, useWorkerFetch: false,
      disableFontFace: true, useSystemFonts: false, useWasm: false, isImageDecoderSupported: false });
    try {
      const doc = await job.promise;
      if (doc.numPages > 500) throw new AttachmentError("budget");
      for (let n = 1; n <= doc.numPages; n++) {
        const page = await doc.getPage(n);
        const { items } = await page.getTextContent();
        let text = "";
        for (const item of items) if ("str" in item) {
          text += item.str + (item.hasEOL ? "\n" : "");
          if (text.length > limit) throw new AttachmentError("budget");
        }
        if (text.trim()) add(text.trim());
        page.cleanup();
      }
    } finally {
      await job.destroy();
    }
    return parts.join("\n");
  }

  const wanted = format === "docx" ? /^word\/document\.xml$/ : format === "pptx"
    ? /^ppt\/slides\/slide\d+\.xml$/ : /^xl\/(sharedStrings|worksheets\/sheet\d+)\.xml$/;
  let expanded = 0, count = 0;
  const entries = unzipSync(data, { filter(entry) {
    if (!wanted.test(entry.name)) return false;
    expanded += entry.originalSize;
    if (++count > 512 || expanded > 16 * 1024 * 1024) throw new AttachmentError("budget");
    return entry.originalSize > 0;
  } });
  function parse(bytes: Uint8Array) {
    const xml = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    if (/<!DOCTYPE|<!ENTITY/i.test(xml)) throw new AttachmentError("read");
    const doc = new DOMParser().parseFromString(xml, "application/xml");
    if (doc.querySelector("parsererror")) throw new AttachmentError("read");
    return doc;
  }
  const nodes = (el: Document | Element, tag: string) => Array.from(el.getElementsByTagNameNS("*", tag));
  const runs = (el: Element) => nodes(el, "t").map(t => t.textContent ?? "").join("");
  const shared = entries["xl/sharedStrings.xml"];
  const strings = shared ? nodes(parse(shared), "si").map(runs) : [];
  for (const path of Object.keys(entries).sort((a,b) => a.localeCompare(b, "en", { numeric: true }))) {
    if (path === "xl/sharedStrings.xml") continue;
    const doc = parse(entries[path]);
    if (format === "xlsx") {
      for (const row of nodes(doc, "row")) {
        let line = "";
        for (const cell of nodes(row, "c")) {
          const type = cell.getAttribute("t");
          const value = nodes(cell, "v")[0]?.textContent ?? "";
          const text = type === "s" ? strings[Number(value)] ?? "" : type === "inlineStr" ? runs(cell) : value;
          line += (line ? "\t" : "") + text;
          if (line.length > limit) throw new AttachmentError("budget");
        }
        if (line.trim()) add(line);
      }
    } else {
      for (const p of nodes(doc, "p")) {
        const text = runs(p);
        if (text.trim()) add(text);
      }
    }
  }
  return parts.join("\n");
}
