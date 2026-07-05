import { useRef, useState, type KeyboardEvent } from "react";
import { ArrowUp, Square, Brain } from "lucide-react";
import { cn } from "@/lib/utils";

export function Composer({
  onSubmit,
  onStop,
  busy,
  autoFocus,
  thinking,
  onToggleThinking,
}: {
  onSubmit: (value: string) => void;
  onStop?: () => void;
  busy: boolean;
  autoFocus?: boolean;
  thinking?: boolean;
  onToggleThinking?: () => void;
}) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  const send = () => {
    const v = value.trim();
    if (!v || busy) return; // can't send while a reply is generating
    onSubmit(v);
    setValue("");
    if (ref.current) ref.current.style.height = "auto";
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send(); // no-ops while busy — user may type but not send
    }
  };

  const autosize = () => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  };

  const canSend = !busy && value.trim().length > 0;

  return (
    <div className="flex items-end gap-2 rounded-2xl border bg-card/70 p-2 backdrop-blur transition-colors focus-within:border-[oklch(0.72_0.18_280/55%)]">
      {onToggleThinking && (
        <button
          type="button"
          onClick={onToggleThinking}
          aria-pressed={!!thinking}
          title={thinking ? "Extended thinking ON — reasons before answering (slower, better on hard questions)" : "Extended thinking OFF — fast answers"}
          className={cn(
            "grid size-9 shrink-0 place-items-center rounded-xl border transition-colors",
            thinking
              ? "border-brand/50 bg-brand/15 text-brand"
              : "text-muted-foreground hover:text-foreground",
          )}
        >
          <Brain className="size-4" />
        </button>
      )}
      <textarea
        ref={ref}
        rows={1}
        value={value}
        autoFocus={autoFocus}
        onChange={(e) => {
          setValue(e.target.value);
          autosize();
        }}
        onKeyDown={onKey}
        placeholder={busy ? "Type your next question…" : "Ask about GST law, rates, or cross-references…"}
        className="max-h-[200px] flex-1 resize-none bg-transparent px-2 py-1.5 text-sm outline-none placeholder:text-muted-foreground"
      />
      {busy ? (
        <button
          onClick={onStop}
          aria-label="Stop generating"
          title="Stop generating"
          className="grid size-9 shrink-0 place-items-center rounded-xl bg-foreground text-background transition-colors hover:bg-foreground/90"
        >
          <Square className="size-3.5 fill-current" />
        </button>
      ) : (
        <button
          onClick={send}
          disabled={!canSend}
          aria-label="Send"
          className={cn(
            "grid size-9 shrink-0 place-items-center rounded-xl transition-colors",
            canSend
              ? "bg-foreground text-background hover:bg-foreground/90"
              : "cursor-not-allowed bg-secondary text-muted-foreground",
          )}
        >
          <ArrowUp className="size-4" />
        </button>
      )}
    </div>
  );
}
