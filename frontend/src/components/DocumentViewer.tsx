import { useEffect, useState } from "react";
import { X, ExternalLink, FileText, Loader2 } from "lucide-react";
import { getDocument, type GstDocument, type DocSection } from "@/lib/api";
import { cn } from "@/lib/utils";

export interface DocRequest {
  docId: string;
  focusChunkId?: string | null;
  label: string;
}

export function DocumentViewer({ request, onClose }: { request: DocRequest | null; onClose: () => void }) {
  const [doc, setDoc] = useState<GstDocument | null>(null);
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

  // fetch on request change
  useEffect(() => {
    if (!request) return;
    let cancelled = false;
    setDoc(null);
    setErr(null);
    setLoading(true);
    getDocument(request.docId)
      .then((d) => !cancelled && setDoc(d))
      .catch((e) => !cancelled && setErr(e instanceof Error ? e.message : "failed to load"))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [request]);

  // the cited provision (fall back to first section if the chunk isn't matched)
  let cited: DocSection | undefined;
  if (doc) {
    cited =
      doc.sections.find((s) => s.chunk_ids.includes(request?.focusChunkId ?? "")) ?? doc.sections[0];
  }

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
              Cited section{doc?.doc_type ? ` · ${doc.doc_type}` : ""}
            </div>
            <h3 className="mt-1 truncate text-sm font-semibold">{doc?.title ?? request?.label ?? "Section"}</h3>
            {doc?.effective_date && (
              <p className="mt-0.5 text-xs text-muted-foreground">Effective {doc.effective_date}</p>
            )}
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {doc?.source_url && (
              <a
                href={doc.source_url}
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
              <Loader2 className="size-4 animate-spin" /> loading section…
            </div>
          )}
          {err && <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-300">{err}</div>}
          {doc && !loading && !cited && (
            <p className="py-10 text-center text-sm text-muted-foreground">Section not found.</p>
          )}
          {cited && !loading && (
            <div className="rounded-xl border border-[oklch(0.72_0.18_280/45%)] bg-brand/10 p-4">
              {(cited.heading || cited.section_number) && (
                <div className="mb-2 flex items-center gap-2">
                  {cited.section_number && (
                    <span className="rounded bg-brand/15 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-brand">
                      {cited.section_number}
                    </span>
                  )}
                  <span className="text-xs font-medium text-muted-foreground">{cited.heading}</span>
                </div>
              )}
              <p className="whitespace-pre-wrap text-[13.5px] leading-relaxed text-card-foreground/90">{cited.text}</p>
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
