/** Content-shaped skeleton while the first answer streams. Respects reduced-motion. */
export function AnswerSkeleton() {
  return (
    <div className="w-full animate-pulse rounded-2xl border bg-card p-5 sm:p-6" aria-hidden="true">
      <div className="space-y-2.5">
        <div className="h-3.5 w-11/12 rounded bg-muted" />
        <div className="h-3.5 w-full rounded bg-muted" />
        <div className="h-3.5 w-4/5 rounded bg-muted" />
        <div className="h-3.5 w-2/3 rounded bg-muted" />
      </div>
      <div className="mt-5 flex gap-2 border-t pt-4">
        <div className="h-4 w-24 rounded bg-muted" />
        <div className="h-4 w-16 rounded bg-muted" />
      </div>
    </div>
  );
}
