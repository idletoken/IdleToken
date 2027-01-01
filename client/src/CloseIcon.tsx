// Use the same outlines in Chromium and WebKit, even on hosts without symbol fonts.
// The enclosing controls provide the translated accessible names.
export function CloseIcon() {
  return <svg className="close-icon" width="14" height="14" viewBox="0 0 16 16" fill="none"
    stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
    <path d="m3 3 10 10M13 3 3 13" />
  </svg>;
}
