import { ShieldCheck, Globe, BookOpen, Calculator, Receipt } from "lucide-react";
import type { Answer } from "@/lib/api";
import type { DocRequest } from "@/components/DocumentViewer";
import { Sources } from "@/components/Sources";

function splitNote(text: string): [string, string | null] {
  const idx = text.indexOf("\n\n⚠");
  if (idx === -1) return [text, null];
  return [text.slice(0, idx), text.slice(idx).trim()];
}

// Minimal, inline markdown → HTML: **bold**, `code`, bullets, paragraphs. No deps.
function renderBody(text: string): string {
  const esc = (s: string) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (s: string) =>
    esc(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`(.+?)`/g, "<code>$1</code>")
      .replace(/\[(\d+)\]/g, '<sup class="text-brand font-semibold">[$1]</sup>');
  const lines = text.split("\n");
  let html = "";
  let inList = false;
  for (const raw of lines) {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*[-*•]\s+(.*)/);
    if (bullet) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${inline(bullet[1])}</li>`;
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      if (line.trim()) html += `<p>${inline(line)}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html;
}

const ROUTE_TAG: Record<string, { icon: typeof BookOpen; label: string }> = {
  web: { icon: Globe, label: "Official source" },
  general: { icon: BookOpen, label: "General knowledge" },
  provision: { icon: ShieldCheck, label: "From documents" },
  multi_hop: { icon: ShieldCheck, label: "From documents" },
  procedural: { icon: ShieldCheck, label: "From documents" },
  rate: { icon: Receipt, label: "Rate schedule" },
  computation: { icon: Calculator, label: "Computed" },
};

export function AnswerCard({ answer, onOpenDoc }: { answer: Answer; onOpenDoc: (req: DocRequest) => void }) {
  const [body, note] = splitNote(answer.text || "");
  const tag = ROUTE_TAG[answer.route];

  return (
    <div className="animate-fade-up w-full rounded-2xl border bg-card p-5 card-shadow sm:p-6">
      <div
        className="prose-chat text-[15px] leading-7 text-card-foreground"
        dangerouslySetInnerHTML={{ __html: renderBody(body) }}
      />

      {note && (
        <p className="mt-3 whitespace-pre-wrap border-t pt-3 text-xs text-muted-foreground">
          {note.replace(/^⚠\s*/, "")}
        </p>
      )}

      <Sources citations={answer.citations ?? []} onOpenDoc={onOpenDoc} />

      {(tag || answer.as_of) && (
        <div className="mt-4 flex items-center gap-3 border-t pt-3 text-[11px] text-muted-foreground">
          {tag && (
            <span className="inline-flex items-center gap-1.5">
              <tag.icon className="size-3.5" />
              {tag.label}
            </span>
          )}
          {answer.as_of && <span>· as of {answer.as_of}</span>}
        </div>
      )}
    </div>
  );
}
