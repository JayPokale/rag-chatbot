import { useRef, useState, type KeyboardEvent } from "react";
import { ArrowUp, Square, Sparkles } from "lucide-react";
import { cn } from "@/lib/utils";

const MAX_CHARS = 4000;

export function Composer({
  onSubmit,
  onStop,
  busy,
  disabled,
  autoFocus,
  thinking,
  onToggleThinking,
}: {
  onSubmit: (value: string) => void;
  onStop?: () => void;
  busy: boolean;
  /** offline / hard-disabled — input stays visible but can't send */
  disabled?: boolean;
  autoFocus?: boolean;
  thinking?: boolean;
  onToggleThinking?: () => void;
}) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  const send = () => {
    const v = value.trim();
    if (!v || busy || disabled) return;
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

  const canSend = !busy && !disabled && value.trim().length > 0;
  const nearLimit = value.length > MAX_CHARS * 0.9;

  return (
    <div
      className={cn(
        "rounded-3xl border bg-card card-shadow transition-[border-color,box-shadow] duration-300",
        "focus-within:border-ring/50 focus-within:shadow-[0_0_0_4px_color-mix(in_oklch,var(--color-brand)_10%,transparent),var(--shadow-pop)]",
        disabled && "opacity-60",
      )}
    >
      <textarea
        ref={ref}
        rows={1}
        value={value}
        autoFocus={autoFocus}
        disabled={disabled}
        maxLength={MAX_CHARS}
        aria-label="Message"
        onChange={(e) => {
          setValue(e.target.value.slice(0, MAX_CHARS));
          autosize();
        }}
        onKeyDown={onKey}
        placeholder={disabled ? "Offline — reconnect to ask" : "Ask about GST law, rates, or cross-references…"}
        className="block max-h-[200px] w-full resize-none rounded-t-3xl bg-transparent px-4.5 pt-4 pb-2 text-[15px] leading-relaxed outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed"
      />
      <div className="flex items-center justify-between gap-2 px-2.5 pb-2.5">
        {onToggleThinking ? (
          <button
            type="button"
            onClick={onToggleThinking}
            disabled={disabled}
            aria-pressed={!!thinking}
            title={thinking ? "Extended thinking ON — reasons before answering" : "Extended thinking OFF"}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors active:scale-95",
              thinking
                ? "border-brand/40 bg-brand/10 text-brand"
                : "text-muted-foreground hover:bg-accent hover:text-foreground",
            )}
          >
            <Sparkles className="size-3.5" /> Think
          </button>
        ) : (
          <span />
        )}
        <div className="flex items-center gap-2">
          {nearLimit && (
            <span
              className={cn(
                "font-mono text-[11px]",
                value.length >= MAX_CHARS ? "text-destructive" : "text-muted-foreground",
              )}
              aria-live="polite"
            >
              {value.length.toLocaleString()}/{MAX_CHARS.toLocaleString()}
            </span>
          )}
          {busy ? (
            <button
              onClick={onStop}
              aria-label="Stop generating"
              title="Stop generating"
              className="grid size-9 place-items-center rounded-full bg-foreground text-background hover:scale-105 active:scale-95"
            >
              <Square className="size-3.5 fill-current" />
            </button>
          ) : (
            <button
              onClick={send}
              disabled={!canSend}
              aria-label="Send"
              className={cn(
                "grid size-9 place-items-center rounded-full",
                canSend
                  ? "bg-brand text-brand-fg shadow-[0_2px_12px_color-mix(in_oklch,var(--color-brand)_35%,transparent)] hover:scale-105 hover:opacity-95 active:scale-95"
                  : "cursor-not-allowed bg-secondary text-muted-foreground",
              )}
            >
              <ArrowUp className="size-[18px]" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
