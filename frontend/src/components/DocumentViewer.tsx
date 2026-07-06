import { useEffect, useState } from "react";
import { X, ExternalLink, FileText, Sparkles, AlertCircle } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { getSection, getDocument, type RenderedSection } from "@/lib/api";
import { DocSkeleton } from "@/components/Skeleton";

export interface DocRequest {
  docId: string;
  focusChunkId?: string | null;
  label: string;
}

const isHttp = (u?: string | null): u is string => !!u && /^https?:\/\//i.test(u);

type State =
  | { phase: "loading" }
  | { phase: "error"; message: string }
  | { phase: "ready"; section: RenderedSection; nearest: boolean };

/** Slide-over panel showing a cited section's text (LLM-cleaned by the backend,
 *  raw passthrough when the LLM is offline). Fetches fresh on every request. */
export function DocumentViewer({ request, onClose }: { request: DocRequest | null; onClose: () => void }) {
  const [state, setState] = useState<State>({ phase: "loading" });
  const open = request !== null;

  // Esc to close
  useEffect(() => {
    if (!open) return;
    const h = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", h);
    return () => document.removeEventListener("keydown", h);
  }, [open, onClose]);

  // Fetch the cited section. When no specific chunk was cited we resolve the
  // document's first section instead and flag it "nearest" so the panel is
  // honest about not pinpointing the exact clause.
  useEffect(() => {
    if (!request) return;
    let cancelled = false;
    setState({ phase: "loading" });

    (async () => {
      let chunkId = request.focusChunkId;
      let nearest = false;
      if (!chunkId) {
        nearest = true;
        const doc = await getDocument(request.docId);
        chunkId = doc.sections[0]?.chunk_ids[0];
        if (!chunkId) throw new Error("This source has no readable section.");
      }
      const section = await getSection(request.docId, chunkId);
      return { section, nearest };
    })()
      .then((r) => !cancelled && setState({ phase: "ready", ...r }))
      .catch(
        (e) =>
          !cancelled &&
          setState({ phase: "error", message: e instanceof Error ? e.message : "Failed to load section." }),
      );

    return () => {
      cancelled = true;
    };
  }, [request]);

  const section = state.phase === "ready" ? state.section : null;

  return (
    <AnimatePresence>
      {open && (
      <div className="fixed inset-0 z-50" key="doc-viewer">
      {/* backdrop */}
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        transition={{ duration: 0.2 }}
        className="absolute inset-0 bg-black/50 backdrop-blur-[2px]"
        onClick={onClose}
      />
      {/* panel */}
      <motion.aside
        initial={{ x: "100%" }}
        animate={{ x: 0 }}
        exit={{ x: "100%" }}
        transition={{ type: "spring", stiffness: 340, damping: 36 }}
        className="absolute inset-y-0 right-0 flex w-full max-w-xl flex-col border-l bg-card pop-shadow"
        role="dialog"
        aria-modal="true"
      >
        {/* header */}
        <div className="flex items-start justify-between gap-3 border-b px-5 py-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-brand">
              <FileText className="size-3" />
              Cited section{section?.doc_type ? ` · ${section.doc_type}` : ""}
            </div>
            <h3 className="mt-1 truncate text-sm font-semibold">
              {section?.title ?? request?.label ?? "Section"}
            </h3>
            {section?.effective_date && (
              <p className="mt-0.5 text-xs text-muted-foreground">Effective {section.effective_date}</p>
            )}
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {isHttp(section?.source_url) && (
              <a
                href={section!.source_url!}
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
          {state.phase === "loading" && <DocSkeleton />}

          {state.phase === "error" && (
            <div className="flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive">
              <AlertCircle className="mt-0.5 size-4 shrink-0" />
              <span>{state.message}</span>
            </div>
          )}

          {state.phase === "ready" && (
            <>
              {state.nearest && (
                <p className="mb-3 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-300">
                  No exact clause was pinpointed — showing the document's opening section.
                </p>
              )}
              <div className="rounded-xl border border-[var(--color-ring)] bg-brand/10 p-4">
                {(state.section.heading || state.section.section_number) && (
                  <div className="mb-2 flex items-center gap-2">
                    {state.section.section_number && (
                      <span className="rounded bg-brand/15 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-brand">
                        {state.section.section_number}
                      </span>
                    )}
                    {state.section.heading && (
                      <span className="text-xs font-medium text-muted-foreground">{state.section.heading}</span>
                    )}
                  </div>
                )}
                <p className="whitespace-pre-wrap text-[13.5px] leading-relaxed text-card-foreground/90">
                  {state.section.text}
                </p>
                {state.section.generated && (
                  <p className="mt-3 flex items-center gap-1 font-mono text-[10px] text-muted-foreground">
                    <Sparkles className="size-3" /> AI-cleaned from source · verify against original
                  </p>
                )}
              </div>
            </>
          )}
        </div>
      </motion.aside>
      </div>
      )}
    </AnimatePresence>
  );
}
