import { ExternalLink, ScrollText } from "lucide-react";
import type { Citation } from "@/lib/api";
import type { DocRequest } from "@/components/DocumentViewer";

const isHttp = (u?: string | null): u is string => !!u && /^https?:\/\//i.test(u);

/** One citation row. Self-contained so the list stays dumb. */
function SourceRow({ c, onOpenDoc }: { c: Citation; onOpenDoc: (req: DocRequest) => void }) {
  // doc_type + effective_date are the only doc-level fields that read cleanly on
  // scanned PDFs; section_number / notification are whole-PDF artifacts -> skip.
  const meta = [c.doc_type, c.effective_date].filter(Boolean).join(" · ");

  return (
    <li className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border bg-secondary/40 px-3 py-2 text-sm transition-colors hover:border-[oklch(0.72_0.18_280/40%)]">
      <span className="font-mono font-semibold text-brand">{c.marker}</span>

      <span className="flex min-w-0 flex-1 basis-40 flex-col">
        <span className="truncate">{c.label}</span>
        {meta && <span className="font-mono text-[10px] text-muted-foreground">{meta}</span>}
      </span>

      <div className="flex shrink-0 items-center gap-1.5">
        {c.doc_id && (
          <button
            type="button"
            onClick={() => onOpenDoc({ docId: c.doc_id!, focusChunkId: c.chunk_id, label: c.label })}
            className="inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs text-muted-foreground transition-colors hover:border-[oklch(0.72_0.18_280/50%)] hover:text-foreground"
            title="View the cited section"
          >
            <ScrollText className="size-3" /> View section
          </button>
        )}
        {isHttp(c.source_url) && (
          <a
            href={c.source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs text-brand transition-colors hover:bg-accent"
            title="Open original source"
          >
            Source <ExternalLink className="size-3" />
          </a>
        )}
      </div>
    </li>
  );
}

/** Citations panel under an answer. Renders nothing when there are no sources. */
export function Sources({
  citations,
  onOpenDoc,
}: {
  citations: Citation[];
  onOpenDoc: (req: DocRequest) => void;
}) {
  if (!citations?.length) return null;

  return (
    <div className="mt-4 flex flex-col gap-2">
      <h4 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
        Sources
      </h4>
      <ul className="flex flex-col gap-2">
        {citations.map((c, i) => (
          <SourceRow key={`${c.marker}-${c.chunk_id ?? i}`} c={c} onOpenDoc={onOpenDoc} />
        ))}
      </ul>
    </div>
  );
}
