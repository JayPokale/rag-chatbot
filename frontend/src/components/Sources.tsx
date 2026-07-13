import { BookOpen, ExternalLink } from "lucide-react";
import type { Citation } from "@/lib/api";
import type { DocRequest } from "@/components/DocumentViewer";

const isHttp = (u?: string | null): u is string => !!u && /^https?:\/\//i.test(u);

const CHIP =
  "inline-flex max-w-full items-center gap-1.5 rounded-full border border-brand/25 " +
  "bg-brand/10 px-3 py-1 font-mono text-xs text-brand transition-colors " +
  "hover:border-brand/40 hover:bg-brand/20 active:scale-[0.98]";

/** Reference chips under an answer — the "GST References" box. A chip opens the
 *  cited section in the document viewer; a web-only citation opens its URL.
 *  Renders nothing when there are no sources. Doc-level meta (type · date) moves
 *  into the hover title so the chips stay scannable. */
export function Sources({
  citations,
  onOpenDoc,
}: {
  citations: Citation[];
  onOpenDoc: (req: DocRequest) => void;
}) {
  if (!citations?.length) return null;

  return (
    <div className="mt-4 rounded-xl border border-brand/20 bg-brand/5 px-3.5 py-3">
      <h4 className="flex items-center gap-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-brand">
        <BookOpen className="size-3.5" /> GST References
      </h4>
      <ul className="mt-2.5 flex flex-wrap gap-2">
        {citations.map((c, i) => {
          const meta = [c.doc_type, c.effective_date].filter(Boolean).join(" · ");
          const title = meta ? `${c.label} — ${meta}` : c.label;
          return (
            <li key={`${c.marker}-${c.chunk_id ?? i}`} className="max-w-full">
              {c.doc_id ? (
                <button
                  type="button"
                  onClick={() =>
                    onOpenDoc({ docId: c.doc_id!, focusChunkId: c.chunk_id, label: c.label })
                  }
                  className={CHIP}
                  title={title}
                >
                  <BookOpen className="size-3 shrink-0" />
                  <span className="truncate">{c.label}</span>
                  <span className="opacity-50">{c.marker}</span>
                </button>
              ) : isHttp(c.source_url) ? (
                <a
                  href={c.source_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className={CHIP}
                  title={title}
                >
                  <ExternalLink className="size-3 shrink-0" />
                  <span className="truncate">{c.label}</span>
                </a>
              ) : (
                <span className={`${CHIP} cursor-default`} title={title}>
                  <BookOpen className="size-3 shrink-0" />
                  <span className="truncate">{c.label}</span>
                  <span className="opacity-50">{c.marker}</span>
                </span>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
