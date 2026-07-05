import { useCallback, useEffect, useRef, useState } from "react";
import { Menu, PanelLeftClose, CircleDot, CircleOff, Plus, ArrowLeft } from "lucide-react";
import { streamQuery, healthApi, type StreamStatus, type ChatMsg } from "@/lib/api";
import { useChats, toHistory, type Chat } from "@/lib/chats";
import { Sidebar } from "@/components/Sidebar";
import { Home } from "@/components/Home";
import { AnswerCard } from "@/components/AnswerCard";
import { UserMessage } from "@/components/UserMessage";
import { Composer } from "@/components/Composer";
import { Thinking } from "@/components/Thinking";
import { ActivityTrail } from "@/components/ActivityTrail";
import { DocumentViewer, type DocRequest } from "@/components/DocumentViewer";
import { About } from "@/components/About";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import { UndoToast } from "@/components/UndoToast";
import { AnswerSkeleton } from "@/components/Skeleton";
import { ThemeToggle } from "@/components/ThemeToggle";
import { logAttribution } from "@/lib/appMeta";

type PendingDelete = { ids: string[]; label: string };
type Removed = { chat: Chat; index: number }[];

export default function App() {
  const {
    chats, active, activeId, create, select, remove, removeMany, restore,
    rename, addTurn, updateLast, removeLast, editTurn,
  } = useChats();
  const [busy, setBusy] = useState(false);
  const [sidebar, setSidebar] = useState(false);
  const [view, setView] = useState<"chat" | "about">("chat");
  const [thinking, setThinking] = useState(() => localStorage.getItem("gst-thinking") === "1");
  const [docReq, setDocReq] = useState<DocRequest | null>(null);
  const [steps, setSteps] = useState<StreamStatus[]>([]);
  const [health, setHealth] = useState<{ ok: boolean; chunks: number } | null>(null);
  const [pendingDelete, setPendingDelete] = useState<PendingDelete | null>(null);
  const [undo, setUndo] = useState<{ message: string; removed: Removed } | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const inflightId = useRef<string>("");

  useEffect(() => {
    logAttribution();          // transparent authorship credit in the console
    healthApi()
      .then((h) => setHealth({ ok: true, chunks: h.indexed_chunks }))
      .catch(() => setHealth({ ok: false, chunks: 0 }));
  }, []);

  // confirm-then-delete, with Undo. requestDelete opens the dialog; confirmDelete runs it.
  const requestDelete = useCallback((ids: string[]) => {
    if (!ids.length) return;
    const label = ids.length === 1
      ? (chats.find((c) => c.id === ids[0])?.title ?? "this chat")
      : `${ids.length} chats`;
    setPendingDelete({ ids, label });
  }, [chats]);

  const confirmDelete = useCallback(() => {
    if (!pendingDelete) return;
    const removed = pendingDelete.ids.length === 1
      ? remove(pendingDelete.ids[0])
      : removeMany(pendingDelete.ids);
    setUndo({
      message: pendingDelete.ids.length === 1
        ? "Chat deleted." : `${pendingDelete.ids.length} chats deleted.`,
      removed,
    });
    setPendingDelete(null);
  }, [pendingDelete, remove, removeMany]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [active?.turns.length, busy]);

  // Keyboard shortcuts: Ctrl/Cmd+B new chat, Ctrl/Cmd+/ focus composer, Esc closes
  // dialogs / the About view. Ignored while typing in an input (except Escape).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = /^(INPUT|TEXTAREA)$/.test((e.target as HTMLElement)?.tagName ?? "");
      if (e.key === "Escape") {
        if (pendingDelete) setPendingDelete(null);
        else if (view === "about") setView("chat");
        return;
      }
      if (typing) return;
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "b") {
        e.preventDefault();
        create();
        setView("chat");
      } else if (mod && e.key === "/") {
        e.preventDefault();
        document.querySelector<HTMLTextAreaElement>("textarea")?.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [create, pendingDelete, view]);

  // Stream one query for chat `id` with the given prior `history`, appending a draft
  // placeholder that becomes the final answer. Shared by ask() and editMessage().
  async function runQuery(id: string, q: string, history: ChatMsg[]) {
    addTurn(id, { kind: "draft", text: "" });
    setBusy(true);
    setSteps([]);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    inflightId.current = id;
    try {
      await streamQuery(
        q,
        history,
        {
          onFinal: (answer) => updateLast(id, { kind: "bot", answer }),
          onError: (msg) => updateLast(id, { kind: "error", text: `Stream error: ${msg}` }),
          onStatus: (s) =>
            setSteps((prev) => {
              const next = [...prev];
              if (next.length && next[next.length - 1].stage === s.stage) next[next.length - 1] = s;
              else next.push(s);
              return next;
            }),
        },
        ctrl.signal,
        thinking,
      );
    } catch (e) {
      const msg = e instanceof Error ? e.message : "unknown error";
      updateLast(id, { kind: "error", text: `Request failed: ${msg}. Is the backend running?` });
    } finally {
      if (abortRef.current === ctrl) abortRef.current = null;
      setBusy(false);
    }
  }

  async function ask(query: string) {
    const q = query.trim();
    if (!q || busy || !active) return;
    const id = active.id;
    const history = toHistory(active.turns);   // context = prior turns
    addTurn(id, { kind: "user", text: q });
    await runQuery(id, q, history);
  }

  // Edit a user message at `index`: truncate everything after it, then regenerate using
  // ONLY the context before the edit (prevents stale/poisoned context influencing the reply).
  async function editMessage(index: number, newText: string) {
    if (busy || !active) return;
    const q = newText.trim();
    if (!q) return;
    const id = active.id;
    const history = editTurn(id, index, q);    // drops later turns, returns clean prior context
    await runQuery(id, q, history);
  }

  function stop() {
    abortRef.current?.abort();
    abortRef.current = null;
    // drop the in-progress draft placeholder — whole answer or nothing
    if (inflightId.current) removeLast(inflightId.current);
    setSteps([]);
    setBusy(false);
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
            setView("chat");
            setSidebar(false);
          }}
          onRename={rename}
          onDelete={(id) => requestDelete([id])}
          onDeleteMany={requestDelete}
          onAbout={() => {
            setView("about");
            setSidebar(false);
          }}
        />
      </div>

      {/* main column */}
      <div className="relative flex min-w-0 flex-1 flex-col">
        {/* header */}
        <header className="flex items-center justify-between gap-3 border-b bg-background/80 px-4 py-2.5 backdrop-blur-xl">
          <div className="flex items-center gap-2">
            <button
              onClick={() => setSidebar((v) => !v)}
              className="grid size-9 place-items-center rounded-lg text-muted-foreground transition-colors hover:bg-accent hover:text-foreground md:hidden"
              aria-label="Toggle sidebar"
            >
              {sidebar ? <PanelLeftClose className="size-[18px]" /> : <Menu className="size-[18px]" />}
            </button>
            {view === "about" ? (
              <button
                onClick={() => setView("chat")}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground"
              >
                <ArrowLeft className="size-4" /> Back to chat
              </button>
            ) : (
              <h2 className="truncate text-sm font-medium">{active?.title ?? "GST Assistant"}</h2>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            <div className="hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs sm:flex">
              {health?.ok ? (
                <>
                  <CircleDot className="size-3 text-[var(--color-success)]" />
                  <span className="text-muted-foreground">{health.chunks.toLocaleString()} chunks</span>
                </>
              ) : (
                <>
                  <CircleOff className="size-3 text-destructive" />
                  <span className="text-muted-foreground">{health ? "offline" : "…"}</span>
                </>
              )}
            </div>
            <ThemeToggle />
            <button
              onClick={create}
              className="grid size-9 place-items-center rounded-lg text-muted-foreground transition-colors hover:bg-accent hover:text-foreground md:hidden"
              aria-label="New chat"
            >
              <Plus className="size-[18px]" />
            </button>
          </div>
        </header>

        {/* messages */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto">
          {view === "about" ? (
            <About />
          ) : (
          <div className="mx-auto w-full max-w-3xl px-4 py-6">
            {empty ? (
              <Home onPick={ask} />
            ) : (
              <div className="flex flex-col gap-4">
                {active!.turns.map((t, i) => {
                  if (t.kind === "user") {
                    return (
                      <UserMessage
                        key={i}
                        text={t.text}
                        disabled={busy}
                        onEdit={(newText) => editMessage(i, newText)}
                      />
                    );
                  }
                  if (t.kind === "bot") return <AnswerCard key={i} answer={t.answer} onOpenDoc={setDocReq} />;
                  if (t.kind === "draft") {
                    // Never show partial text — the animated trail runs until the whole
                    // answer is ready (then this turn becomes a `bot` and the trail vanishes).
                    return steps.length > 0
                      ? <ActivityTrail key={i} steps={steps} />
                      : <Thinking key={i} />; // fallback: no status events yet (old server)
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
                {steps.length > 0 ? <ActivityTrail steps={steps} /> : <AnswerSkeleton />}
              </div>
            )}
          </div>
          )}
        </div>

        {/* composer (hidden on the About view) */}
        {view === "chat" && (
          <div className="border-t bg-background/50 backdrop-blur-xl">
            <div className="mx-auto w-full max-w-3xl px-4 py-4">
              <Composer
                onSubmit={ask}
                onStop={stop}
                busy={busy}
                autoFocus
                thinking={thinking}
                onToggleThinking={() =>
                  setThinking((v) => {
                    localStorage.setItem("gst-thinking", v ? "0" : "1");
                    return !v;
                  })
                }
              />
              <p className="mt-2 text-center text-[11px] text-muted-foreground">
                Informational only, not legal advice. Verify against the cited primary source.
                {" · "}
                <button onClick={() => setView("about")} className="underline hover:text-foreground">
                  About
                </button>
              </p>
            </div>
          </div>
        )}
      </div>

      <DocumentViewer request={docReq} onClose={() => setDocReq(null)} />

      <ConfirmDialog
        open={!!pendingDelete}
        title={pendingDelete && pendingDelete.ids.length > 1 ? "Delete chats?" : "Delete chat?"}
        message={
          pendingDelete
            ? `"${pendingDelete.label}" will be removed. You can undo this right after.`
            : ""
        }
        confirmLabel="Delete"
        onConfirm={confirmDelete}
        onCancel={() => setPendingDelete(null)}
      />

      {undo && (
        <UndoToast
          message={undo.message}
          onUndo={() => {
            restore(undo.removed);
            setUndo(null);
          }}
          onDismiss={() => setUndo(null)}
        />
      )}
    </div>
  );
}
