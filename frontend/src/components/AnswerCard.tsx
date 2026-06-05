import { useState } from "react";
import { ThumbsUp, ThumbsDown, ExternalLink, ShieldCheck, ShieldAlert, GitBranch, Clock, ScrollText } from "lucide-react";
import type { Answer } from "@/lib/api";
import { feedbackApi } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import type { DocRequest } from "@/components/DocumentViewer";
import { cn } from "@/lib/utils";

function splitWarning(text: string): [string, string | null] {
  const idx = text.indexOf("\n\n⚠");
  if (idx === -1) return [text, null];
  return [text.slice(0, idx), text.slice(idx).trim()];
}

function confColor(c: number) {
  if (c >= 0.6) return "#3fb950";
  if (c >= 0.4) return "#d29922";
  return "#f85149";
}

export function AnswerCard({ answer, onOpenDoc }: { answer: Answer; onOpenDoc: (req: DocRequest) => void }) {
  const [fb, setFb] = useState<null | boolean>(null);
  const [body, warn] = splitWarning(answer.text || "");
  const grounded = !warn && !answer.abstained;
  const pct = Math.max(0, Math.min(1, answer.confidence));

  function vote(helpful: boolean) {
    setFb(helpful);
    feedbackApi(answer.query, answer.text, helpful).catch(() => {});
  }

  return (
    <div className="animate-fade-up glass w-full rounded-2xl border p-5">
      <div className="prose-chat whitespace-pre-wrap text-[15px] leading-relaxed text-card-foreground">{body}</div>

      {warn && (
        <div className="mt-3 flex gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-sm text-amber-300">
          <ShieldAlert className="mt-0.5 size-4 shrink-0" />
          <span className="whitespace-pre-wrap">{warn.replace(/^⚠\s*/, "")}</span>
        </div>
      )}

      {/* meta */}
      <div className="mt-4 flex flex-wrap items-center gap-2 border-t pt-4">
        <Badge variant="secondary" className="font-mono uppercase tracking-wide">
          {answer.route}
        </Badge>
        {grounded && (
          <Badge variant="outline" className="border-green-500/40 text-green-400">
            <ShieldCheck className="size-3" /> grounded
          </Badge>
        )}
        {answer.abstained && (
          <Badge variant="outline" className="border-amber-500/40 text-amber-300">
            abstained
          </Badge>
        )}
        {answer.debated && (
          <Badge variant="outline" className="border-fuchsia-500/40 text-fuchsia-300">
            <GitBranch className="size-3" /> debated
          </Badge>
        )}
        {answer.as_of && (
          <Badge variant="outline" className="text-muted-foreground">
            <Clock className="size-3" /> as of {answer.as_of}
          </Badge>
        )}
        <div className="ml-auto flex items-center gap-2" title="Retrieval confidence">
          <div className="h-1.5 w-20 overflow-hidden rounded-full bg-secondary">
            <div className="h-full rounded-full" style={{ width: `${pct * 100}%`, background: confColor(pct) }} />
          </div>
          <span className="text-xs tabular-nums text-muted-foreground">{Math.round(pct * 100)}%</span>
        </div>
      </div>

      {/* citations */}
      {answer.citations?.length > 0 && (
        <div className="mt-4 flex flex-col gap-2">
          <h4 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
            Sources
          </h4>
          {answer.citations.map((c, i) => (
            <div
              key={i}
              className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border bg-secondary/40 px-3 py-2 text-sm transition-colors hover:border-[oklch(0.72_0.18_280/40%)]"
            >
              <span className="font-mono font-semibold text-brand">{c.marker}</span>
              <span className="flex min-w-0 flex-1 basis-40 flex-col">
                <span>{c.label}</span>
                {(() => {
                  // Keep only reliable fields: doc_type + date. section_number /
                  // notification are doc-level artifacts on scanned PDFs and read
                  // as noise; the clean provision already lives in the label.
                  const meta = [c.doc_type, c.effective_date].filter(Boolean);
                  return meta.length ? (
                    <span className="font-mono text-[10px] text-muted-foreground">
                      {meta.join(" · ")}
                    </span>
                  ) : null;
                })()}
              </span>
              <div className="flex shrink-0 items-center gap-1.5">
                {c.doc_id && (
                  <button
                    onClick={() => onOpenDoc({ docId: c.doc_id!, focusChunkId: c.chunk_id, label: c.label })}
                    className="inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs text-muted-foreground transition-colors hover:border-[oklch(0.72_0.18_280/50%)] hover:text-foreground"
                    title="View the cited section"
                  >
                    <ScrollText className="size-3" /> View section
                  </button>
                )}
                {c.source_url && (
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
            </div>
          ))}
        </div>
      )}

      {/* feedback */}
      <div className="mt-4 flex items-center gap-2">
        <span className="text-xs text-muted-foreground">Helpful?</span>
        <button
          onClick={() => vote(true)}
          disabled={fb !== null}
          className={cn(
            "grid size-8 place-items-center rounded-lg border text-muted-foreground transition-colors hover:text-foreground disabled:opacity-60",
            fb === true && "border-green-500 text-green-400",
          )}
        >
          <ThumbsUp className="size-4" />
        </button>
        <button
          onClick={() => vote(false)}
          disabled={fb !== null}
          className={cn(
            "grid size-8 place-items-center rounded-lg border text-muted-foreground transition-colors hover:text-foreground disabled:opacity-60",
            fb === false && "border-red-500 text-red-400",
          )}
        >
          <ThumbsDown className="size-4" />
        </button>
        {fb !== null && <span className="text-xs text-muted-foreground">logged — thanks</span>}
      </div>
    </div>
  );
}
