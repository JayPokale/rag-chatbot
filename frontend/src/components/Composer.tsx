import { useRef, useState, type KeyboardEvent } from "react";
import { ArrowUp } from "lucide-react";
import { cn } from "@/lib/utils";

export function Composer({
  onSubmit,
  busy,
  autoFocus,
}: {
  onSubmit: (value: string) => void;
  busy: boolean;
  autoFocus?: boolean;
}) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  const send = () => {
    const v = value.trim();
    if (!v || busy) return;
    onSubmit(v);
    setValue("");
    if (ref.current) ref.current.style.height = "auto";
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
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
      <textarea
        ref={ref}
        rows={1}
        value={value}
        autoFocus={autoFocus}
        disabled={busy}
        onChange={(e) => {
          setValue(e.target.value);
          autosize();
        }}
        onKeyDown={onKey}
        placeholder="Ask about GST law, rates, or cross-references…"
        className="max-h-[200px] flex-1 resize-none bg-transparent px-2 py-1.5 text-sm outline-none placeholder:text-muted-foreground disabled:opacity-50"
      />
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
    </div>
  );
}
