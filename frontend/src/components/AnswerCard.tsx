import { useCallback } from "react";
import { ShieldCheck, Globe, BookOpen, Calculator, Receipt, RefreshCw } from "lucide-react";
import type { Answer, Citation } from "@/lib/api";
import type { DocRequest } from "@/components/DocumentViewer";
import { Sources } from "@/components/Sources";
import { Markdown } from "@/components/Markdown";
import { CopyButton } from "@/components/CopyButton";
import { formatTime } from "@/lib/utils";

function splitNote(text: string): [string, string | null] {
  const idx = text.indexOf("\n\n⚠");
  if (idx === -1) return [text, null];
  return [text.slice(0, idx), text.slice(idx).trim()];
}

const ROUTE_TAG: Record<string, { icon: typeof BookOpen; label: string; tone?: string }> = {
  web: { icon: Globe, label: "Official source" },
  internet: { icon: Globe, label: "From the internet", tone: "text-warning" },
  general: { icon: BookOpen, label: "General knowledge" },
  provision: { icon: ShieldCheck, label: "From documents" },
  multi_hop: { icon: ShieldCheck, label: "From documents" },
  procedural: { icon: ShieldCheck, label: "From documents" },
  rate: { icon: Receipt, label: "Rate schedule" },
  computation: { icon: Calculator, label: "Computed" },
};

export function AnswerCard({
  answer,
  onOpenDoc,
  at,
  onRegenerate,
}: {
  answer: Answer;
  onOpenDoc: (req: DocRequest) => void;
  at?: number;
  /** present only on the latest answer while idle — regenerates it in place */
  onRegenerate?: () => void;
}) {
  const [body, note] = splitNote(answer.text || "");
  const tag = ROUTE_TAG[answer.route];
  const time = formatTime(at);

  // clicking a [n] marker in the body opens the same viewer as its reference chip
  const openCitation = useCallback(
    (c: Citation) => {
      if (c.doc_id) onOpenDoc({ docId: c.doc_id, focusChunkId: c.chunk_id, label: c.label });
    },
    [onOpenDoc],
  );

  return (
    <div className="group/answer w-full rounded-3xl border border-border/60 bg-card p-5 card-shadow transition-shadow duration-300 hover:shadow-(--shadow-pop) sm:p-6">
      <Markdown text={body} citations={answer.citations} onCite={openCitation} />

      {note && (
        <p className="mt-3 whitespace-pre-wrap border-t pt-3 text-xs text-muted-foreground">
          {note.replace(/^⚠\s*/, "")}
        </p>
      )}

      <Sources citations={answer.citations ?? []} onOpenDoc={onOpenDoc} />

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t pt-2.5">
        <div className="flex items-center gap-3 text-[11px] text-muted-foreground">
          {tag && (
            <span className={`inline-flex items-center gap-1.5 ${tag.tone ?? ""}`}>
              <tag.icon className="size-3.5" />
              {tag.label}
            </span>
          )}
          {answer.as_of && <span>· as of {answer.as_of}</span>}
          {time && <span>· {time}</span>}
        </div>
        <div className="flex items-center gap-0.5 opacity-0 transition-opacity duration-200 focus-within:opacity-100 group-hover/answer:opacity-100">
          <CopyButton text={answer.text} label="Copy response" />
          {onRegenerate && (
            <button
              type="button"
              onClick={onRegenerate}
              aria-label="Regenerate response"
              title="Regenerate response"
              className="inline-flex items-center gap-1.5 rounded-md px-1.5 py-1 text-xs text-muted-foreground transition-all hover:bg-accent hover:text-foreground active:scale-95"
            >
              <RefreshCw className="size-3.5" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
