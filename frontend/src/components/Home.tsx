import { Scale } from "lucide-react";

const SAMPLES = [
  "What are the conditions for claiming input tax credit under Section 16?",
  "Is an e-Way Bill required for goods worth ₹75,000 moved within a state?",
  "Interest on ₹1,00,000 GST paid 30 days late?",
  "Under which section can a registered person issue a credit note?",
];

export function Home({ onPick }: { onPick: (text: string) => void }) {
  return (
    <div className="animate-fade-up mx-auto flex max-w-2xl flex-col items-center px-4 pt-[10vh] text-center">
      <div className="mb-6 grid size-14 place-items-center rounded-2xl bg-brand/10 text-brand ring-1 ring-brand/20">
        <Scale className="size-7" />
      </div>
      <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
        GST <span className="text-gradient">Assistant</span>
      </h1>
      <p className="mt-3 max-w-md text-[15px] leading-relaxed text-muted-foreground">
        Grounded answers on India's GST — Acts, Rules, Notifications and Circulars, cited to
        the primary source. Checks official sources online when the documents fall short.
      </p>

      <div className="mt-8 grid w-full gap-2 sm:grid-cols-2">
        {SAMPLES.map((s) => (
          <button
            key={s}
            onClick={() => onPick(s)}
            className="group rounded-xl border bg-card px-4 py-3 text-left text-sm text-card-foreground transition-all hover:border-ring/50 hover:card-shadow"
          >
            <span className="line-clamp-2 text-muted-foreground transition-colors group-hover:text-foreground">
              {s}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
