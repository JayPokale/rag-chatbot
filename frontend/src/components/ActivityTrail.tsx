export interface ActivityStep {
  stage: string;
  label: string;
  items?: string[];
}

interface Props {
  steps: ActivityStep[];
}

export function ActivityTrail({ steps }: Props) {
  if (!steps.length) return null;
  return (
    <div
      aria-live="polite"
      role="status"
      className="bg-card/95 backdrop-blur animate-fade-up w-full rounded-2xl border px-5 py-4"
    >
      <ol className="flex flex-col">
        {steps.map((step, idx) => {
          const isActive = idx === steps.length - 1;
          return (
            <li
              key={`${step.stage}-${idx}`}
              className="animate-step-in relative flex gap-3 pb-3 last:pb-0"
            >
              {/* connector line between dots */}
              {!isActive && (
                <span
                  aria-hidden="true"
                  className="absolute left-[3.5px] top-3 h-full w-px bg-border"
                />
              )}

              {/* status dot */}
              <span className="relative mt-1 flex size-2 shrink-0 items-center justify-center">
                {isActive ? (
                  <>
                    <span
                      aria-hidden="true"
                      className="absolute size-2 rounded-full bg-brand/40 motion-reduce:hidden"
                      style={{ animation: "pulse-ring 1.6s ease-out infinite" }}
                    />
                    <span className="relative size-2 rounded-full bg-brand" />
                  </>
                ) : (
                  <span className="size-2 rounded-full bg-brand/60" />
                )}
              </span>

              {/* label + optional provision sub-list */}
              <div className="min-w-0 flex-1">
                <span
                  className={
                    isActive
                      ? "shimmer-text text-sm font-medium"
                      : "text-sm text-muted-foreground"
                  }
                >
                  {step.label}
                </span>
                {step.items && step.items.length > 0 && (
                  <ul className="mt-1 flex flex-wrap gap-1.5">
                    {step.items.map((it, j) => (
                      <li
                        key={j}
                        className="animate-fade-in rounded-md border border-brand/20 bg-brand/5 px-2 py-0.5 font-mono text-[11px] text-brand/90"
                        style={{ animationDelay: `${j * 80}ms` }}
                      >
                        {it}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
