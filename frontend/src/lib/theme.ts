import { useEffect, useState } from "react";

export type Theme = "light" | "dark" | "system";
const KEY = "gst-theme";

function systemDark(): boolean {
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
}

function apply(theme: Theme): void {
  const dark = theme === "dark" || (theme === "system" && systemDark());
  document.documentElement.classList.toggle("dark", dark);
}

/** Theme state persisted to localStorage; follows the system when set to "system". */
export function useTheme() {
  const [theme, setThemeState] = useState<Theme>(
    () => (localStorage.getItem(KEY) as Theme) || "system",
  );

  useEffect(() => {
    apply(theme);
    localStorage.setItem(KEY, theme);
    if (theme !== "system") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => apply("system");
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [theme]);

  // cycle light → dark → system
  const cycle = () =>
    setThemeState((t) => (t === "light" ? "dark" : t === "dark" ? "system" : "light"));

  return { theme, setTheme: setThemeState, cycle };
}

// apply saved theme ASAP (called from main before render to avoid a flash)
export function initTheme(): void {
  apply((localStorage.getItem(KEY) as Theme) || "system");
}
