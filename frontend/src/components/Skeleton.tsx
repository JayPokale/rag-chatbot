/** Content-shaped skeletons with a moving highlight sweep (see .skeleton in
 *  index.css). Reduced-motion users get a static block. */

export function AnswerSkeleton() {
  return (
    <div className="w-full rounded-2xl border bg-card p-5 card-shadow sm:p-6" aria-hidden="true">
      <div className="space-y-2.5">
        <div className="skeleton h-3.5 w-11/12" />
        <div className="skeleton h-3.5 w-full" />
        <div className="skeleton h-3.5 w-4/5" />
        <div className="skeleton h-3.5 w-2/3" />
      </div>
      <div className="mt-5 flex gap-2 border-t pt-4">
        <div className="skeleton h-4 w-24" />
        <div className="skeleton h-4 w-16" />
      </div>
    </div>
  );
}

/** Loading state for the cited-section slide-over. */
export function DocSkeleton() {
  return (
    <div className="rounded-xl border p-4" aria-hidden="true">
      <div className="skeleton mb-3 h-4 w-40" />
      <div className="space-y-2.5">
        <div className="skeleton h-3 w-full" />
        <div className="skeleton h-3 w-11/12" />
        <div className="skeleton h-3 w-full" />
        <div className="skeleton h-3 w-3/4" />
        <div className="skeleton h-3 w-5/6" />
      </div>
    </div>
  );
}
