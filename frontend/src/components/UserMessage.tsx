import { useState, type KeyboardEvent } from "react";
import { Pencil, Check, X } from "lucide-react";
import { formatTime } from "@/lib/utils";

/** A user's message bubble with inline edit. Editing resubmits from this point and
 *  invalidates everything after it (context-poisoning guard). */
export function UserMessage({
  text,
  at,
  disabled,
  onEdit,
}: {
  text: string;
  at?: number;
  disabled?: boolean;
  onEdit: (newText: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(text);
  const time = formatTime(at);

  const commit = () => {
    const v = value.trim();
    setEditing(false);
    if (v && v !== text) onEdit(v);
    else setValue(text);
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); commit(); }
    if (e.key === "Escape") { setValue(text); setEditing(false); }
  };

  if (editing) {
    return (
      <div className="flex justify-end">
        <div className="w-full max-w-[85%] rounded-3xl border border-brand/25 bg-card p-2.5 pop-shadow">
          <textarea
            autoFocus
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={onKey}
            rows={Math.min(6, value.split("\n").length + 1)}
            className="w-full resize-none rounded-xl bg-transparent px-2.5 py-1.5 text-sm leading-relaxed outline-none"
          />
          <div className="flex justify-end gap-1.5 pt-1">
            <button onClick={() => { setValue(text); setEditing(false); }}
              className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs text-muted-foreground hover:bg-accent hover:text-foreground">
              <X className="size-3" /> Cancel
            </button>
            <button onClick={commit}
              className="inline-flex items-center gap-1 rounded-lg bg-brand px-3 py-1.5 text-xs font-medium text-brand-fg hover:opacity-90 active:scale-95">
              <Check className="size-3" /> Save & resend
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="group flex flex-col items-end">
      <div className="flex items-start justify-end gap-2">
        {!disabled && (
          <button
            onClick={() => { setValue(text); setEditing(true); }}
            aria-label="Edit message"
            title="Edit — regenerates from here"
            className="mt-1.5 grid size-7 shrink-0 translate-x-1 place-items-center rounded-lg text-muted-foreground opacity-0 hover:bg-accent hover:text-foreground focus-visible:translate-x-0 focus-visible:opacity-100 group-hover:translate-x-0 group-hover:opacity-100"
          >
            <Pencil className="size-3.5" />
          </button>
        )}
        <div className="bubble-user max-w-[85%] whitespace-pre-wrap rounded-3xl rounded-br-lg px-4.5 py-3 text-sm leading-relaxed card-shadow">
          {text}
        </div>
      </div>
      {time && (
        <span className="mt-1.5 pr-1.5 text-[10px] tracking-wide text-muted-foreground opacity-0 transition-opacity duration-300 group-hover:opacity-100">
          {time}
        </span>
      )}
    </div>
  );
}
