export function Thinking() {
  return (
    <div className="glass flex w-full items-center gap-3 rounded-2xl border px-5 py-4">
      <div className="flex gap-1.5">
        {[0, 1, 2].map((i) => (
          <span
            key={i}
            className="size-2 rounded-full bg-brand motion-reduce:animate-none"
            style={{ animation: "blink 1.2s infinite", animationDelay: `${i * 0.2}s` }}
          />
        ))}
      </div>
      <span className="text-sm text-muted-foreground">Working on your answer…</span>
    </div>
  );
}
