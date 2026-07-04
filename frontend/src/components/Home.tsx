import { Sparkles } from "lucide-react";

export function Home({ onPick: _onPick }: { onPick: (text: string) => void }) {
  return (
    <div className="animate-fade-up relative mx-auto flex max-w-2xl flex-col items-center px-4 pt-[8vh] text-center">
      <div className="mb-5 inline-flex items-center gap-2 rounded-full border bg-card/50 px-4 py-1.5 text-sm backdrop-blur">
        <Sparkles className="size-3.5 text-brand" />
        <span className="text-muted-foreground">Multi-route RAG · grounded · cited</span>
      </div>

      <h1 className="text-4xl font-semibold tracking-tight sm:text-5xl">
        Ask a <span className="text-gradient">GST</span> question
      </h1>
      <p className="mt-4 max-w-md text-sm leading-relaxed text-muted-foreground">
        Grounded in GST Acts, Rules and Notifications, cited to the primary source. Checks official
        sources online when the documents fall short. Open-source models only.
      </p>
    </div>
  );
}
