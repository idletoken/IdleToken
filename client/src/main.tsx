import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./fonts.css";
import "./styles.css";
import { App } from "./App";
import { LangContext, type Lang } from "./i18n";

const localeKey = "idletoken.local.language";
function initialLanguage(): Lang {
  try {
    const saved = localStorage.getItem(localeKey);
    if (saved === "en" || saved === "zh") return saved;
  } catch { /* Fall back to the OS language. */ }
  return navigator.language.startsWith("zh") ? "zh" : "en";
}

function Desktop() {
  const [lang, setLang] = useState(initialLanguage);
  useEffect(() => {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    try { localStorage.setItem(localeKey, lang); } catch { /* Use this session only. */ }
  }, [lang]);
  useEffect(() => {
    const query = matchMedia("(prefers-color-scheme: dark)");
    const apply = () => { document.documentElement.dataset.theme = query.matches ? "dark" : "light"; };
    apply();
    query.addEventListener("change", apply);
    return () => query.removeEventListener("change", apply);
  }, []);
  return <LangContext.Provider value={{ lang, setLang }}><App /></LangContext.Provider>;
}

createRoot(document.getElementById("root")!).render(<Desktop />);
