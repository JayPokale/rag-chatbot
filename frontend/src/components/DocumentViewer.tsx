import { useEffect, useState } from "react";
import { X, ExternalLink, FileText, Loader2, Sparkles } from "lucide-react";
import { getSection, getDocument, type RenderedSection } from "@/lib/api";
import { cn } from "@/lib/utils";

export interface DocRequest {
  docId: string;
  focusChunkId?: string | null;
  label: string;
}

export function DocumentViewer({ request, onClose }: { request: DocRequest | null; onClose: () => void }) {
  const [sec, setSec] = useState<RenderedSection | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const open = request !== null;

  // Esc to close
  useEffect(() => {
    if (!open) return;
    const h = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", h);
    return () => document.removeEventListener("keydown", h);
  }, [open, onClose]);

  // fetch on request change — prefer the LLM-cleaned section endpoint; fall back
  // to the first section of the document when no specific chunk was cited.
  useEffect(() => {
    if (!request) return;
    let cancelled = false;
    setSec(null);
    setErr(null);
    setLoading(true);

    const load = async (): Promise<RenderedSection> => {
      let chunkId = request.focusChunkId;
      if (!chunkId) {
        const doc = await getDocument(request.docId);
        chunkId = doc.sections[0]?.chunk_ids[0];
        if (!chunkId) throw new Error("no section found");
      }
      return getSection(request.docId, chunkId);
    };

    load()
      .then((s) => !cancelled && setSec(s))
      .catch((e) => !cancelled && setErr(e instanceof Error ? e.message : "failed to load"))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [request]);

  return (
    <>
      {/* backdrop */}
      <div
        className={cn(
          "fixed inset-0 z-50 bg-black/50 transition-opacity duration-200",
          open ? "opacity-100" : "pointer-events-none opacity-0",
        )}
        onClick={onClose}
      />
      {/* panel */}
      <aside
        className={cn(
          "fixed inset-y-0 right-0 z-50 flex w-full max-w-xl flex-col border-l bg-card shadow-2xl transition-transform duration-300 ease-out",
          open ? "translate-x-0" : "translate-x-full",
        )}
        role="dialog"
        aria-modal="true"
      >
        {/* header */}
        <div className="flex items-start justify-between gap-3 border-b px-5 py-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-brand">
              <FileText className="size-3" />
              Cited section{sec?.doc_type ? ` · ${sec.doc_type}` : ""}
            </div>
            <h3 className="mt-1 truncate text-sm font-semibold">{sec?.title ?? request?.label ?? "Section"}</h3>
            {sec?.effective_date && (
              <p className="mt-0.5 text-xs text-muted-foreground">Effective {sec.effective_date}</p>
            )}
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {sec?.source_url && (
              <a
                href={sec.source_url}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center gap-1 rounded-md border px-2 py-1 text-xs text-brand transition-colors hover:bg-accent"
                title="Open original source"
              >
                source <ExternalLink className="size-3" />
              </a>
            )}
            <button
              onClick={onClose}
              aria-label="Close"
              className="grid size-8 place-items-center rounded-md border text-muted-foreground transition-colors hover:text-foreground"
            >
              <X className="size-4" />
            </button>
          </div>
        </div>

        {/* body */}
        <div className="flex-1 overflow-y-auto px-5 py-4">
          {loading && (
            <div className="flex items-center justify-center gap-2 py-16 text-sm text-muted-foreground">
              <Loader2 className="size-4 animate-spin" /> cleaning section…
            </div>
          )}
          {err && <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-300">{err}</div>}
          {sec && !loading && (
            <div className="rounded-xl border border-[oklch(0.72_0.18_280/45%)] bg-brand/10 p-4">
              {(sec.heading || sec.section_number) && (
                <div className="mb-2 flex items-center gap-2">
                  {sec.section_number && (
                    <span className="rounded bg-brand/15 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-brand">
                      {sec.section_number}
                    </span>
                  )}
                  <span className="text-xs font-medium text-muted-foreground">{sec.heading}</span>
                </div>
              )}
              <p className="whitespace-pre-wrap text-[13.5px] leading-relaxed text-card-foreground/90">{sec.text}</p>
              {sec.generated && (
                <p className="mt-3 flex items-center gap-1 font-mono text-[10px] text-muted-foreground">
                  <Sparkles className="size-3" /> AI-cleaned from source · verify against original
                </p>
              )}
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
