import { useEffect } from "react";
import { Undo2, X } from "lucide-react";

interface Props {
  message: string;
  onUndo: () => void;
  onDismiss: () => void;
  timeoutMs?: number;
}

/** Transient toast with an Undo action. Auto-dismisses (default 6s). Used after a chat
 *  deletion so the action is reversible. aria-live=polite so screen readers announce it. */
export function UndoToast({ message, onUndo, onDismiss, timeoutMs = 6000 }: Props) {
  useEffect(() => {
    const t = setTimeout(onDismiss, timeoutMs);
    return () => clearTimeout(t);
  }, [onDismiss, timeoutMs]);

  return (
    <div
      role="status"
      aria-live="polite"
      className="animate-fade-up fixed bottom-4 left-1/2 z-[110] flex -translate-x-1/2 items-center gap-3 rounded-xl border bg-card px-4 py-2.5 text-sm shadow-2xl"
    >
      <span className="text-card-foreground">{message}</span>
      <button
        onClick={onUndo}
        className="inline-flex items-center gap-1 rounded-lg bg-brand px-2.5 py-1 text-xs font-medium text-white transition-colors hover:bg-brand/90"
      >
        <Undo2 className="size-3.5" /> Undo
      </button>
      <button
        aria-label="Dismiss"
        onClick={onDismiss}
        className="grid size-6 place-items-center rounded text-muted-foreground hover:text-foreground"
      >
        <X className="size-3.5" />
      </button>
    </div>
  );
}
