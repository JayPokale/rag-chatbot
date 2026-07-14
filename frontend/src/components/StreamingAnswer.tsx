import { useEffect, useRef, useState } from "react";
import { Brain, ChevronDown, Loader2 } from "lucide-react";
import type { StreamStatus } from "@/lib/api";
import { ActivityTrail } from "@/components/ActivityTrail";
import { AnswerSkeleton } from "@/components/Skeleton";
import { Markdown } from "@/components/Markdown";
import { cn } from "@/lib/utils";

/** Live reasoning trace (thinking mode). Ephemeral by construction: it lives in
 *  App state (never the chat store) and unmounts with the draft turn, so it can
 *  neither persist nor sync. Follows its own tail while streaming and glides
 *  closed once real answer tokens take over (collapse-grid animates the height). */
function ThinkingPanel({ text, live }: { text: string; live: boolean }) {
  const [open, setOpen] = useState(true);
  const bodyRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = bodyRef.current;
    if (el && live) el.scrollTop = el.scrollHeight;
  }, [text, live]);

  // the trace is scaffolding, not the answer — get it out of the way on handoff
  useEffect(() => {
    if (!live) setOpen(false);
  }, [live]);

  return (
    <div className="w-full overflow-hidden rounded-3xl border border-dashed border-brand/25 bg-brand/[0.04]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-4.5 py-3 text-left text-xs font-medium text-muted-foreground hover:text-foreground"
      >
        <Brain className={cn("size-3.5", live && "animate-pulse text-brand")} />
        {live ? <span className="shimmer-text">Thinking…</span> : "Thought process"}
        <ChevronDown
          className={cn("ml-auto size-3.5 transition-transform duration-300", open && "rotate-180")}
        />
      </button>
      <div className="collapse-grid" data-open={open || undefined}>
        <div>
          <div
            ref={bodyRef}
            className="max-h-44 overflow-y-auto whitespace-pre-wrap border-t border-dashed border-brand/20 px-4.5 py-3 text-xs leading-5 text-muted-foreground"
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
 *  - live reasoning trace (thinking mode) in its own collapsible panel;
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
    <div className="flex w-full flex-col gap-3">
      {thinking ? <ThinkingPanel text={thinking} live={!text} /> : null}
      {text ? (
        <div
          className="streaming w-full overflow-hidden rounded-3xl border border-border/60 bg-card card-shadow"
          aria-live="polite"
          aria-busy="true"
        >
          {stage && (
            <div className="flex items-center gap-2 border-b border-dashed bg-muted/40 px-5 py-2.5 text-xs text-muted-foreground sm:px-6">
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
