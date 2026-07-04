import { ShieldCheck, Globe, BookOpen } from "lucide-react";
import type { Answer } from "@/lib/api";
import type { DocRequest } from "@/components/DocumentViewer";
import { Sources } from "@/components/Sources";

function splitNote(text: string): [string, string | null] {
  const idx = text.indexOf("\n\n⚠");
  if (idx === -1) return [text, null];
  return [text.slice(0, idx), text.slice(idx).trim()];
}

// Minimal source label per route (no confidence score — removed per product decision).
function routeTag(route: string): { icon: typeof BookOpen; label: string } | null {
  switch (route) {
    case "web":
      return { icon: Globe, label: "Official source" };
    case "general":
      return { icon: BookOpen, label: "General" };
    case "provision":
    case "multi_hop":
    case "procedural":
    case "rate":
    case "computation":
      return { icon: ShieldCheck, label: "From documents" };
    default:
      return null;
  }
}

export function AnswerCard({ answer, onOpenDoc }: { answer: Answer; onOpenDoc: (req: DocRequest) => void }) {
  const [body, note] = splitNote(answer.text || "");
  const tag = routeTag(answer.route);

  return (
    <div className="animate-fade-up w-full rounded-2xl border border-border/60 bg-card/40 p-5 sm:p-6">
      <div className="prose-chat whitespace-pre-wrap text-[15px] leading-7 text-card-foreground">
        {body}
      </div>

      {note && (
        <p className="mt-3 whitespace-pre-wrap border-t border-border/40 pt-3 text-xs text-muted-foreground">
          {note.replace(/^⚠\s*/, "")}
        </p>
      )}

      <Sources citations={answer.citations ?? []} onOpenDoc={onOpenDoc} />

      {(tag || answer.as_of) && (
        <div className="mt-4 flex items-center gap-3 text-[11px] text-muted-foreground">
          {tag && (
            <span className="inline-flex items-center gap-1.5">
              <tag.icon className="size-3.5" />
              {tag.label}
            </span>
          )}
          {answer.as_of && <span>as of {answer.as_of}</span>}
        </div>
      )}
    </div>
  );
}
