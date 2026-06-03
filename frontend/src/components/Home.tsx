import { Sparkles, ScrollText, Calculator, GitBranch } from "lucide-react";

const SAMPLES = [
  {
    icon: ScrollText,
    label: "Provision",
    text: "What is the GST treatment of input tax credit for motor vehicles?",
  },
  {
    icon: Calculator,
    label: "Rate / HSN",
    text: "GST rate on cement HSN 2523",
  },
  {
    icon: GitBranch,
    label: "Multi-hop",
    text: "Can ITC be claimed on a 7-seater car used for staff transport?",
  },
];

export function Home({ onPick }: { onPick: (text: string) => void }) {
  return (
    <div className="animate-fade-up relative mx-auto flex max-w-2xl flex-col items-center px-4 pt-[8vh] text-center">
      <div className="mb-5 inline-flex items-center gap-2 rounded-full border bg-card/50 px-4 py-1.5 text-sm backdrop-blur">
        <Sparkles className="size-3.5 text-brand" />
        <span className="text-muted-foreground">Multi-route RAG · grounded · cited</span>
      </div>

      <h1 className="text-4xl font-bold tracking-tight sm:text-5xl">
        Ask a <span className="text-gradient">GST</span> question
      </h1>
      <p className="mt-4 max-w-md text-sm leading-relaxed text-muted-foreground">
        Grounded in GST Acts, Rules and Notifications. Cited to primary source. Abstains when confidence
        is low. Open-source models only.
      </p>

      <div className="mt-8 grid w-full gap-2.5 sm:grid-cols-3">
        {SAMPLES.map((s) => (
          <button
            key={s.text}
            onClick={() => onPick(s.text)}
            className="group flex flex-col gap-2 rounded-xl border bg-card/50 p-3 text-left backdrop-blur transition-colors hover:border-[oklch(0.72_0.18_280/55%)] hover:bg-card"
          >
            <span className="inline-flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-brand">
              <s.icon className="size-3" /> {s.label}
            </span>
            <span className="text-[13px] leading-snug text-card-foreground/90 group-hover:text-foreground">
              {s.text}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
