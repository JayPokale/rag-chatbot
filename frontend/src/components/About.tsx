import { useEffect, useState } from "react";
import { Scale, ExternalLink, Github, ShieldCheck, ShieldAlert } from "lucide-react";
import { healthApi, type BuildInfo } from "@/lib/api";
import { APP_META } from "@/lib/appMeta";

/** About page — transparent authorship, version, and build provenance.
 *  Shows the frontend build stamp immediately and enriches with the backend
 *  build block from /health when it resolves. */
export function About() {
  const [backend, setBackend] = useState<BuildInfo | null>(null);
  const [legalOk, setLegalOk] = useState<boolean | null>(null);

  useEffect(() => {
    healthApi()
      .then((h) => {
        if (h.build) setBackend(h.build);
        if (typeof h.legal_files_ok === "boolean") setLegalOk(h.legal_files_ok);
      })
      .catch(() => void 0);
  }, []);

  const rows: [string, string][] = [
    ["Project", APP_META.name],
    ["Author", APP_META.author],
    ["Copyright", APP_META.copyright],
    ["Backend version", backend?.version ?? "…"],
    ["Frontend version", APP_META.frontendVersion],
    ["License", backend?.license ?? "Proprietary — see LICENSE"],
    ["Build date", backend?.build_date ?? APP_META.buildDate],
    ["Git commit", backend?.git_commit ?? APP_META.commit],
  ];

  return (
    <div className="mx-auto w-full max-w-2xl px-4 py-10">
      <div className="bg-card/95 backdrop-blur rounded-2xl border p-6 sm:p-8">
        <div className="flex items-center gap-3">
          <span className="grid size-11 place-items-center rounded-xl bg-brand text-brand-fg">
            <Scale className="size-6" />
          </span>
          <div>
            <h1 className="text-xl font-semibold tracking-tight">
              {APP_META.name.replace("RAG", "")}
              <span className="text-gradient font-bold">RAG</span>
            </h1>
            <p className="text-sm text-muted-foreground">
              Grounded question-answering for Indian GST law
            </p>
          </div>
        </div>

        <dl className="mt-6 grid grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
          {rows.map(([k, v]) => (
            <div key={k} className="flex items-baseline justify-between gap-3 border-b border-border/40 py-1.5">
              <dt className="text-xs uppercase tracking-wide text-muted-foreground">{k}</dt>
              <dd className="truncate text-right font-mono text-sm">{v}</dd>
            </div>
          ))}
        </dl>

        {legalOk !== null && (
          <div
            className={`mt-5 flex items-center gap-2 rounded-lg border p-3 text-sm ${
              legalOk
                ? "border-green-500/30 bg-green-500/5 text-[var(--color-success)]"
                : "border-amber-500/30 bg-amber-500/5 text-amber-700 dark:text-amber-300"
            }`}
          >
            {legalOk ? <ShieldCheck className="size-4" /> : <ShieldAlert className="size-4" />}
            {legalOk
              ? "Distribution integrity: LICENSE and NOTICE present."
              : "Distribution integrity: a required legal file (LICENSE / NOTICE) is missing."}
          </div>
        )}

        <div className="mt-6 flex flex-wrap gap-3">
          <a
            href={APP_META.website}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-sm transition-colors hover:bg-accent"
          >
            <ExternalLink className="size-3.5" /> {APP_META.website.replace("https://", "")}
          </a>
          <span className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs text-muted-foreground">
            <Github className="size-3.5" /> Open-source models only
          </span>
        </div>

        <p className="mt-6 text-xs leading-relaxed text-muted-foreground">
          {APP_META.copyright}. Licensed under the terms in the LICENSE file. This software
          provides informational assistance on GST matters and is not legal or financial
          advice. Authorship and copyright notices are displayed transparently and verified
          at startup only to confirm the distribution is complete — see
          docs/legal-verification.md.
        </p>
      </div>
    </div>
  );
}
