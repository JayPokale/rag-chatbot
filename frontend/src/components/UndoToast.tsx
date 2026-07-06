import { useEffect } from "react";
import { Undo2, X } from "lucide-react";
import { motion } from "motion/react";

interface Props {
  message: string;
  onUndo: () => void;
  onDismiss: () => void;
  timeoutMs?: number;
}

/** Transient toast with an Undo action. Auto-dismisses (default 6s). Used after a chat
 *  deletion so the action is reversible. aria-live=polite so screen readers announce it.
 *  Rendered inside an AnimatePresence in App so it springs in and out. */
export function UndoToast({ message, onUndo, onDismiss, timeoutMs = 6000 }: Props) {
  useEffect(() => {
    const t = setTimeout(onDismiss, timeoutMs);
    return () => clearTimeout(t);
  }, [onDismiss, timeoutMs]);

  return (
    <motion.div
      role="status"
      aria-live="polite"
      initial={{ opacity: 0, y: 24, scale: 0.96, x: "-50%" }}
      animate={{ opacity: 1, y: 0, scale: 1, x: "-50%" }}
      exit={{ opacity: 0, y: 16, scale: 0.97, x: "-50%" }}
      transition={{ type: "spring", stiffness: 380, damping: 30 }}
      className="fixed bottom-4 left-1/2 z-[110] flex items-center gap-3 rounded-xl border bg-card px-4 py-2.5 text-sm pop-shadow"
    >
      <span className="text-card-foreground">{message}</span>
      <button
        onClick={onUndo}
        className="inline-flex items-center gap-1 rounded-lg bg-brand px-2.5 py-1 text-xs font-medium text-brand-fg transition-all hover:opacity-90 active:scale-95"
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
    </motion.div>
  );
}
