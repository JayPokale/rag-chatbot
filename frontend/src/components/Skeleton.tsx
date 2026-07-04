/** Content-shaped skeleton for the answer card while the first response is in flight.
 *  Respects prefers-reduced-motion (the pulse is CSS-driven and disabled by the utility). */
export function AnswerSkeleton() {
  return (
    <div className="glass w-full animate-pulse rounded-2xl border p-5" aria-hidden="true">
      <div className="space-y-2.5">
        <div className="h-3.5 w-11/12 rounded bg-secondary" />
        <div className="h-3.5 w-full rounded bg-secondary" />
        <div className="h-3.5 w-4/5 rounded bg-secondary" />
        <div className="h-3.5 w-2/3 rounded bg-secondary" />
      </div>
      <div className="mt-4 flex gap-2 border-t pt-4">
        <div className="h-5 w-16 rounded-full bg-secondary" />
        <div className="h-5 w-20 rounded-full bg-secondary" />
        <div className="ml-auto h-5 w-12 rounded-full bg-secondary" />
      </div>
    </div>
  );
}
