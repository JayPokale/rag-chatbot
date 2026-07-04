// Frontend build/authorship metadata. Values are injected at build time by Vite from
// the environment (see vite.config.ts `define`), falling back to sensible defaults so a
// dev server still shows something. The authoritative backend copy lives in
// gst_rag/version.py and is surfaced via /health.build — the About page shows both.
export const APP_META = {
  name: "GST RAG Chatbot",
  author: "Jay Pokale",
  website: "https://jaypokale.me",
  copyright: "© Jay Pokale",
  frontendVersion: (import.meta.env.VITE_APP_VERSION as string) || "0.2.0",
  buildDate: (import.meta.env.VITE_BUILD_DATE as string) || "dev",
  commit: (import.meta.env.VITE_GIT_COMMIT as string) || "dev",
};

// Transparent attribution in the browser console — no hidden behaviour, just a credit.
export function logAttribution(): void {
  const m = APP_META;
  // eslint-disable-next-line no-console
  console.info(
    `%c${m.name}%c  ${m.copyright} · ${m.website}\nv${m.frontendVersion} · build ${m.buildDate} (${m.commit})`,
    "font-weight:bold",
    "font-weight:normal;color:#888",
  );
}
