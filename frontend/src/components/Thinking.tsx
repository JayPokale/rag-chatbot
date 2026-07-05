import { Loader2 } from "lucide-react";

export function Thinking() {
  return (
    <div className="flex w-full items-center gap-3 rounded-2xl border bg-card px-5 py-4">
      <Loader2 className="size-4 animate-spin text-brand" />
      <span className="shimmer-text text-sm font-medium">Working on your answer…</span>
    </div>
  );
}
