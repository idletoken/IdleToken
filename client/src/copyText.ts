// Call directly from a Copy button. Some desktop WebKit origins do not expose
// the async Clipboard API. Do not retry a denied write or read the clipboard.
export async function copyText(text: string): Promise<void> {
  if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text);

  // Supply only the requested plain text, without selecting chat content or
  // moving focus out of a form. A command alone does not prove data was set.
  let written = false;
  const supply = (event: ClipboardEvent) => {
    event.preventDefault();
    if (!event.clipboardData) return;
    event.clipboardData.setData("text/plain", text);
    written = true;
  };
  document.addEventListener("copy", supply, { once: true });
  try {
    if (!document.execCommand("copy") || !written) throw new Error("Clipboard unavailable");
  } finally {
    document.removeEventListener("copy", supply);
  }
}
