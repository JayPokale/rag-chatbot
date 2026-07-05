import type { StreamStatus } from "@/lib/api";
import { ActivityTrail } from "@/components/ActivityTrail";
import { AnswerSkeleton } from "@/components/Skeleton";
import { Markdown } from "@/components/Markdown";

/** The in-flight answer: the retrieval activity trail until the first token
 *  arrives, then live-rendered markdown with a blinking caret at the tail.
 *  Falls back to a content-shaped skeleton when no status events came yet. */
export function StreamingAnswer({ text, steps }: { text: string; steps: StreamStatus[] }) {
  if (!text) {
    return steps.length > 0 ? <ActivityTrail steps={steps} /> : <AnswerSkeleton />;
  }
  return (
    <div
      className="streaming w-full rounded-2xl border bg-card p-5 card-shadow sm:p-6"
      aria-live="polite"
      aria-busy="true"
    >
      <Markdown text={text} />
    </div>
  );
}
