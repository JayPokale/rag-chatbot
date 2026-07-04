import { ShieldCheck, GitBranch, Clock } from "lucide-react";
import type { Answer } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import type { DocRequest } from "@/components/DocumentViewer";
import { Sources } from "@/components/Sources";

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
  const [body, note] = splitWarning(answer.text || "");
  // grounded = a cited corpus answer; general/web answers are honest, not "grounded"
  const grounded = !note && !answer.abstained && !["general", "web"].includes(answer.route);
  const pct = Math.max(0, Math.min(1, answer.confidence));

  return (
    <div className="animate-fade-up glass w-full rounded-2xl border p-5">
      <div className="prose-chat whitespace-pre-wrap text-[15px] leading-relaxed text-card-foreground">{body}</div>

      {note && (
        <p className="mt-3 whitespace-pre-wrap border-t pt-3 text-xs text-muted-foreground">
          {note.replace(/^⚠\s*/, "")}
        </p>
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
      <Sources citations={answer.citations ?? []} onOpenDoc={onOpenDoc} />
    </div>
  );
}
