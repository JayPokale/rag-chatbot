import { useEffect, useRef, useState } from "react";
import { Brain, ChevronDown, Loader2 } from "lucide-react";
import type { StreamStatus } from "@/lib/api";
import { ActivityTrail } from "@/components/ActivityTrail";
import { AnswerSkeleton } from "@/components/Skeleton";
import { Markdown } from "@/components/Markdown";
import { cn } from "@/lib/utils";

/** Live reasoning trace (thinking mode). Ephemeral by construction: it lives in
 *  App state (never the chat store) and unmounts with the draft turn, so it can
 *  neither persist nor sync. Follows its own tail while streaming and collapses
 *  once real answer tokens take over. */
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
    <div className="w-full overflow-hidden rounded-2xl border border-dashed bg-muted/30">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-4 py-2.5 text-left text-xs font-medium text-muted-foreground transition-colors hover:text-foreground"
      >
        <Brain className={cn("size-3.5", live && "animate-pulse text-brand")} />
        {live ? "Thinking…" : "Thought process"}
        <ChevronDown
          className={cn("ml-auto size-3.5 transition-transform", open && "rotate-180")}
        />
      </button>
      {open && (
        <div
          ref={bodyRef}
          className="max-h-40 overflow-y-auto whitespace-pre-wrap border-t px-4 py-3 text-xs leading-5 text-muted-foreground"
        >
          {text}
        </div>
      )}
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
          className="streaming w-full overflow-hidden rounded-2xl border bg-card card-shadow"
          aria-live="polite"
          aria-busy="true"
        >
          {stage && (
            <div className="flex items-center gap-2 border-b border-dashed bg-muted/30 px-5 py-2 text-xs text-muted-foreground sm:px-6">
              <Loader2 className="size-3.5 shrink-0 animate-spin" />
              <span className="truncate">{stage.label}</span>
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
