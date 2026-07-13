import { lazy, Suspense } from "react";
import type { Citation } from "@/lib/api";

// The markdown pipeline (remark/rehype/highlight.js) is ~2/3 of the app bundle;
// splitting it keeps the first paint light. Until the chunk lands (one tick on a
// warm cache) the raw text shows preformatted, so nothing flashes empty.
const Renderer = lazy(() => import("@/components/MarkdownRenderer"));

export function Markdown({
  text,
  citations,
  onCite,
}: {
  text: string;
  citations?: Citation[];
  onCite?: (c: Citation) => void;
}) {
  return (
    <Suspense
      fallback={
        <div className="prose-chat whitespace-pre-wrap text-[15px] leading-7 text-card-foreground">
          {text}
        </div>
      }
    >
      <Renderer text={text} citations={citations} onCite={onCite} />
    </Suspense>
  );
}
