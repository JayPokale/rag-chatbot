import { useEffect, useRef, useState } from "react";
import { Menu, PanelLeftClose, CircleDot, CircleOff, Plus } from "lucide-react";
import { streamQuery, healthApi } from "@/lib/api";
import { useChats, toHistory } from "@/lib/chats";
import { Sidebar } from "@/components/Sidebar";
import { Home } from "@/components/Home";
import { AnswerCard } from "@/components/AnswerCard";
import { Composer } from "@/components/Composer";
import { Thinking } from "@/components/Thinking";
import { DocumentViewer, type DocRequest } from "@/components/DocumentViewer";

export default function App() {
  const { chats, active, activeId, create, select, remove, rename, addTurn, updateLast } = useChats();
  const [busy, setBusy] = useState(false);
  const [sidebar, setSidebar] = useState(false);
  const [docReq, setDocReq] = useState<DocRequest | null>(null);
  const [health, setHealth] = useState<{ ok: boolean; chunks: number } | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    healthApi()
      .then((h) => setHealth({ ok: true, chunks: h.indexed_chunks }))
      .catch(() => setHealth({ ok: false, chunks: 0 }));
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [active?.turns.length, busy]);

  async function ask(query: string) {
    const q = query.trim();
    if (!q || busy || !active) return;
    const id = active.id;
    // snapshot prior turns BEFORE appending this exchange — that's the context
    const history = toHistory(active.turns);
    addTurn(id, { kind: "user", text: q });
    addTurn(id, { kind: "draft", text: "" }); // placeholder we stream into
    setBusy(true);
    let draft = "";
    let route: string | undefined;
    let confidence: number | undefined;
    try {
      await streamQuery(q, history, {
        onMeta: (m) => {
          route = m.route;
          confidence = m.confidence;
          updateLast(id, { kind: "draft", text: draft, route, confidence });
        },
        onToken: (t) => {
          draft += t;
          updateLast(id, { kind: "draft", text: draft, route, confidence });
        },
        onFinal: (answer) => updateLast(id, { kind: "bot", answer }),
        onError: (msg) =>
          updateLast(id, { kind: "error", text: `Stream error: ${msg}` }),
      });
    } catch (e) {
      const msg = e instanceof Error ? e.message : "unknown error";
      updateLast(id, { kind: "error", text: `Request failed: ${msg}. Is the backend running on :8000?` });
    } finally {
      setBusy(false);
    }
  }

  const empty = !active || active.turns.length === 0;

  return (
    <div className="flex h-screen overflow-hidden">
      {/* mobile sidebar overlay */}
      {sidebar && (
        <div className="fixed inset-0 z-40 bg-black/50 md:hidden" onClick={() => setSidebar(false)} />
      )}
      <div className="z-50 max-md:fixed max-md:inset-y-0 max-md:left-0">
        <Sidebar
          chats={chats}
          activeId={activeId}
          open={sidebar}
          onNew={() => {
            create();
            setSidebar(false);
          }}
          onSelect={(id) => {
            select(id);
            setSidebar(false);
          }}
          onRename={rename}
          onDelete={remove}
        />
      </div>

      {/* main column */}
      <div className="relative flex min-w-0 flex-1 flex-col">
        <div className="pointer-events-none absolute inset-x-0 top-0 -z-10 h-[60vh] bg-grid" />
        <div className="pointer-events-none absolute left-1/2 top-0 -z-10 size-[500px] -translate-x-1/2 animate-aurora rounded-full bg-brand/10 blur-[120px]" />

        {/* header */}
        <header className="flex items-center justify-between gap-3 border-b bg-background/50 px-4 py-3 backdrop-blur-xl">
          <div className="flex items-center gap-2">
            <button
              onClick={() => setSidebar((v) => !v)}
              className="grid size-8 place-items-center rounded-lg border text-muted-foreground transition-colors hover:text-foreground md:hidden"
              aria-label="Toggle sidebar"
            >
              {sidebar ? <PanelLeftClose className="size-4" /> : <Menu className="size-4" />}
            </button>
            <h2 className="truncate text-sm font-medium">{active?.title ?? "GST RAG Assistant"}</h2>
          </div>
          <div className="flex items-center gap-2">
            <div className="flex items-center gap-1.5 rounded-full border bg-card/60 px-2.5 py-1 text-xs backdrop-blur">
              {health?.ok ? (
                <>
                  <CircleDot className="size-3 text-green-400" />
                  <span className="text-muted-foreground">{health.chunks} chunks</span>
                </>
              ) : (
                <>
                  <CircleOff className="size-3 text-red-400" />
                  <span className="text-muted-foreground">{health ? "offline" : "…"}</span>
                </>
              )}
            </div>
            <button
              onClick={create}
              className="grid size-8 place-items-center rounded-lg border text-muted-foreground transition-colors hover:text-foreground md:hidden"
              aria-label="New chat"
            >
              <Plus className="size-4" />
            </button>
          </div>
        </header>

        {/* messages */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-3xl px-4 py-6">
            {empty ? (
              <Home onPick={ask} />
            ) : (
              <div className="flex flex-col gap-4">
                {active!.turns.map((t, i) => {
                  if (t.kind === "user") {
                    return (
                      <div key={i} className="flex justify-end">
                        <div className="animate-fade-up max-w-[85%] rounded-2xl rounded-br-sm bg-secondary px-4 py-2.5 text-sm text-secondary-foreground">
                          {t.text}
                        </div>
                      </div>
                    );
                  }
                  if (t.kind === "bot") return <AnswerCard key={i} answer={t.answer} onOpenDoc={setDocReq} />;
                  if (t.kind === "draft") {
                    if (!t.text) return <Thinking key={i} />; // pre-first-token
                    return (
                      <div key={i} className="animate-fade-up rounded-2xl border bg-card/60 px-4 py-3">
                        <div className="mb-1.5 flex items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-brand">
                          <span className="inline-block size-1.5 animate-pulse rounded-full bg-brand" />
                          drafting{t.route ? ` · ${t.route}` : ""} · verifying after
                        </div>
                        <p className="whitespace-pre-wrap text-sm leading-relaxed text-card-foreground/90">
                          {t.text}
                          <span className="ml-0.5 inline-block h-4 w-1.5 -translate-y-px animate-pulse bg-brand/70 align-middle" />
                        </p>
                      </div>
                    );
                  }
                  return (
                    <div
                      key={i}
                      className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-300"
                    >
                      {t.text}
                    </div>
                  );
                })}
              </div>
            )}
            {empty && busy && (
              <div className="mx-auto mt-6 max-w-3xl">
                <Thinking />
              </div>
            )}
          </div>
        </div>

        {/* composer */}
        <div className="border-t bg-background/50 backdrop-blur-xl">
          <div className="mx-auto w-full max-w-3xl px-4 py-4">
            <Composer onSubmit={ask} busy={busy} autoFocus />
            <p className="mt-2 text-center text-[11px] text-muted-foreground">
              Informational only, not legal advice. Verify against the cited primary source.
            </p>
          </div>
        </div>
      </div>

      <DocumentViewer request={docReq} onClose={() => setDocReq(null)} />
    </div>
  );
}
