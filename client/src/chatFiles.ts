import { attachmentFromFile, isAcceptedImage, MAX_IMAGE_BYTES, type Attachment } from "./images";

export type ChatDocument = { name: string; text?: string };
export type PendingFile = (Attachment & { kind: "image" }) |
  { kind: "document"; name: string; text: string; bytes: number };

export const MAX_FILES = 8;
export const TEXT_BUDGET = 256 * 1024;
const OFFICE = /\.(docx|xlsx|pptx)$/i;
const PICTURE = /\.(png|jpe?g|gif|webp)$/i;
const BLOCKED = /\.(doc|xls|ppt|exe|dll|dmg|bin|zip|tar|gz|rar|7z|mp[34]|mov|avi|wav|heic|bmp|tiff?)$/i;
export const fileAccept = "text/*,.md,.csv,.tsv,.json,.jsonl,.yaml,.yml,.log,.xml,.py,.js,.ts,.tsx,.rs,.c,.cpp,.h,.go,.sh,.sql,.pdf,.docx,.xlsx,.pptx";
export const pictureAccept = "image/png,image/jpeg,image/webp,image/gif";

// A paste event owns its file handles only during dispatch. Some WebViews
// populate both lists, others just one. Never read a pasted path or URL.
export function pastedFiles(data: DataTransfer): File[] {
  if (data.files?.length) return Array.from(data.files);
  return Array.from(data.items ?? [], item => item.kind === "file" ? item.getAsFile() : null)
    .filter((f): f is File => f !== null);
}

export type FileIssue = "count" | "size" | "budget" | "image" | "unsupported" | "read" | "empty" | "pdfText";
export class AttachmentError extends Error {
  constructor(readonly issue: FileIssue) { super(issue); }
}
const messages: Record<FileIssue, [string, string]> = {
  count: ["Up to 8 files per message", "每条消息最多添加 8 个文件"],
  size: ["Each file must be 20 MiB or smaller", "单个文件不能超过 20 MiB"],
  budget: ["Use a shorter excerpt (256 KiB of text per message)", "附件正文合计不能超过 256 KiB，请选取部分内容"],
  image: ["This model cannot read images", "当前模型不支持图片"],
  unsupported: ["Use text, code, PDF, DOCX, XLSX or PPTX files", "请使用文本、代码、PDF、DOCX、XLSX 或 PPTX 文件"],
  read: ["Could not read the file", "无法读取文件"],
  empty: ["No readable text", "文件没有可读取的正文"],
  pdfText: ["No selectable text in the PDF", "PDF 没有可提取的文字"],
};
export function fileError(e: unknown, zh: boolean): string {
  return messages[e instanceof AttachmentError ? e.issue : "read"][zh ? 1 : 0];
}

function decodeText(data: Uint8Array): string {
  const encoding = data[0] === 255 && data[1] === 254 ? "utf-16le"
    : data[0] === 254 && data[1] === 255 ? "utf-16be" : "utf-8";
  try {
    const text = new TextDecoder(encoding, { fatal: true }).decode(data);
    if (!/[\x00-\x08\x0b\x0e-\x1f]/.test(text)) return text;
  } catch { /* binary or unsupported encoding */ }
  throw new AttachmentError("unsupported");
}

export async function readAttachment(file: File, vision: boolean, remaining: number): Promise<PendingFile> {
  const name = file.name.replace(/[\r\n\x00-\x1f]/g, " ");
  if (!file.size) throw new AttachmentError("empty");
  if (file.size > MAX_IMAGE_BYTES) throw new AttachmentError("size");
  const imageExt = PICTURE.exec(name)?.[1].toLowerCase();
  if (isAcceptedImage(file.type) || imageExt) {
    if (!vision) throw new AttachmentError("image");
    const picture = isAcceptedImage(file.type) ? file : new File([file], name,
      { type: "image/" + (imageExt === "jpg" ? "jpeg" : imageExt) });
    return { kind: "image", ...await attachmentFromFile(picture), name };
  }
  if (BLOCKED.test(name) || /^(image|audio|video)\//.test(file.type)) throw new AttachmentError("unsupported");
  const pdf = /\.pdf$/i.test(name) || file.type === "application/pdf";
  const office = OFFICE.exec(name)?.[1].toLowerCase();
  if (!pdf && !office && file.size > remaining * 2 + 2) throw new AttachmentError("budget");
  const data = new Uint8Array(await file.arrayBuffer());
  const text = pdf || office
    ? await (await import("./chatDocuments")).extract(data, pdf ? "pdf" : office!, remaining)
    : decodeText(data);
  if (!text.trim()) throw new AttachmentError(pdf ? "pdfText" : "empty");
  const bytes = new TextEncoder().encode(text).length;
  if (bytes > remaining) throw new AttachmentError("budget");
  return { kind: "document", name, text, bytes };
}

// Keep document bodies out of the saved transcript. Serialize only at send
// time, in the user's turn, so filenames or content cannot create new roles.
export function withDocuments(turn: { text: string; documents?: ChatDocument[] }): string {
  if (!turn.documents?.length) return turn.text;
  const parts = turn.documents.map(({ name, text }) => {
    const label = JSON.stringify(name).replaceAll("<", "\\u003c").replaceAll(">", "\\u003e");
    return text === undefined ? "[Attachment unavailable: " + label + "]" :
      "<attachment name=" + label + ">\n" + text.replace(/<\/attachment>/gi, "<\\/attachment>") + "\n</attachment>";
  });
  if (turn.text) parts.push(turn.text);
  return parts.join("\n\n");
}
