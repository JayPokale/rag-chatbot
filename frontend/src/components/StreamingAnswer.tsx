import { useEffect, useRef, useState } from "react";
import { Brain, ChevronDown, Loader2 } from "lucide-react";
import type { StreamStatus } from "@/lib/api";
import { ActivityTrail } from "@/components/ActivityTrail";
import { AnswerSkeleton } from "@/components/Skeleton";
import { Markdown } from "@/components/Markdown";
import { cn } from "@/lib/utils";

/** Live reasoning trace (thinking mode), Claude/ChatGPT-style: a small
 *  "Thinking…" row that shimmers while the model reasons; the trace itself is
 *  COLLAPSED by default and only unfolds when the row is clicked, in a small
 *  muted font. Ephemeral by construction: it lives in App state (never the
 *  chat store) and unmounts with the draft turn, so it can neither persist
 *  nor sync. */
function ThinkingPanel({ text, live }: { text: string; live: boolean }) {
  const [open, setOpen] = useState(false);
  const bodyRef = useRef<HTMLDivElement>(null);

  // follow the tail while streaming, but only when the user has it open
  useEffect(() => {
    const el = bodyRef.current;
    if (el && live && open) el.scrollTop = el.scrollHeight;
  }, [text, live, open]);

  // fold the scaffolding away once real answer tokens take over
  useEffect(() => {
    if (!live) setOpen(false);
  }, [live]);

  return (
    <div className="w-full">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium text-muted-foreground hover:bg-accent hover:text-foreground"
      >
        <Brain className={cn("size-3.5", live && "animate-pulse text-brand")} />
        {live ? <span className="shimmer-text">Thinking…</span> : "Thought process"}
        <ChevronDown
          className={cn("size-3.5 transition-transform duration-300", open && "rotate-180")}
        />
      </button>
      <div className="collapse-grid" data-open={open || undefined}>
        <div>
          <div
            ref={bodyRef}
            className="mt-1.5 max-h-40 overflow-y-auto whitespace-pre-wrap rounded-xl bg-muted/60 px-3.5 py-2.5 text-[11px] leading-4 text-muted-foreground"
          >
            {text}
          </div>
        </div>
      </div>
    </div>
  );
}

/** The in-flight answer as a visible PROCESS, not a fake final answer:
 *  - activity trail / skeleton until anything streams;
 *  - collapsed "Thinking…" dropdown (thinking mode) that expands on click;
 *  - the streaming draft under a stage header that keeps updating (retrieval,
 *    writing, mid-answer route pivots like "switching to official sources…"),
 *    so a stalled caret always says WHY it is stalled.
 *  The `final` event replaces all of this with the real AnswerCard. */
export function StreamingAnswer({
  text,
  steps,
  thinking,
}: {
  text: string;
  steps: StreamStatus[];
  thinking?: string;
}) {
  if (!text && !thinking) {
    return steps.length > 0 ? <ActivityTrail steps={steps} /> : <AnswerSkeleton />;
  }
  const stage = steps.length > 0 ? steps[steps.length - 1] : undefined;
  return (
    <div className="flex w-full flex-col gap-2.5">
      {thinking ? <ThinkingPanel text={thinking} live={!text} /> : null}
      {text ? (
        <div
          className="streaming w-full overflow-hidden rounded-2xl bg-card card-shadow"
          aria-live="polite"
          aria-busy="true"
        >
          {stage && (
            <div className="flex items-center gap-2 border-b bg-muted/40 px-5 py-2.5 text-xs text-muted-foreground sm:px-6">
              <Loader2 className="size-3.5 shrink-0 animate-spin text-brand" />
              <span className="shimmer-text truncate font-medium">{stage.label}</span>
            </div>
          )}
          <div className="p-5 sm:p-6">
            <Markdown text={text} />
          </div>
        </div>
      ) : null}
    </div>
  );
}
