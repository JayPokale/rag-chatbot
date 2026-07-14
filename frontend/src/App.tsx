import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { AnimatePresence, motion } from "motion/react";
import { PanelLeft, CircleDot, CircleOff, Plus, ArrowLeft, ArrowDown, WifiOff, RefreshCw } from "lucide-react";
import { streamQuery, healthApi, type StreamStatus, type ChatMsg } from "@/lib/api";
import { useChats, toHistory, type Chat } from "@/lib/chats";
import { cn } from "@/lib/utils";
import { Sidebar } from "@/components/Sidebar";
import { Home } from "@/components/Home";
import { AnswerCard } from "@/components/AnswerCard";
import { UserMessage } from "@/components/UserMessage";
import { Composer } from "@/components/Composer";
import { StreamingAnswer } from "@/components/StreamingAnswer";
import { DocumentViewer, type DocRequest } from "@/components/DocumentViewer";
import { About } from "@/components/About";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import { UndoToast } from "@/components/UndoToast";
import { ThemeMenu } from "@/components/ThemeMenu";
import { logAttribution } from "@/lib/appMeta";

type PendingDelete = { ids: string[]; label: string };
type Removed = { chat: Chat; index: number }[];

const COLLAPSE_KEY = "gst-sidebar-collapsed";

export default function App() {
  const {
    chats, active, activeId, create, select, remove, removeMany, restore,
    rename, addTurn, updateLast, removeLast, editTurn,
  } = useChats();
  const [busy, setBusy] = useState(false);
  const [mobileSidebar, setMobileSidebar] = useState(false);
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem(COLLAPSE_KEY) === "1");
  const [view, setView] = useState<"chat" | "about">("chat");
  const [thinking, setThinking] = useState(() => localStorage.getItem("gst-thinking") === "1");
  const [docReq, setDocReq] = useState<DocRequest | null>(null);
  const [steps, setSteps] = useState<StreamStatus[]>([]);
  // live reasoning trace for the in-flight answer. Deliberately NOT in the chat
  // store: it must never persist to chats.json or sync across devices.
  const [thoughts, setThoughts] = useState("");
  const [health, setHealth] = useState<{ ok: boolean; chunks: number } | null>(null);
  const [online, setOnline] = useState(() => navigator.onLine);
  const [pendingDelete, setPendingDelete] = useState<PendingDelete | null>(null);
  const [undo, setUndo] = useState<{ message: string; removed: Removed } | null>(null);
  const [stick, setStick] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const abortRef = useRef<AbortController | null>(null);
  const inflightId = useRef<string>("");

  useEffect(() => {
    logAttribution();          // transparent authorship credit in the console
    const check = () =>
      healthApi()
        .then((h) => setHealth({ ok: true, chunks: h.indexed_chunks }))
        .catch(() => setHealth({ ok: false, chunks: 0 }));
    check();
    // the backend can come and go independently of the browser's connectivity —
    // re-check periodically and when the network returns so the chip stays honest
    const t = setInterval(check, 30_000);
    window.addEventListener("online", check);
    return () => {
      clearInterval(t);
      window.removeEventListener("online", check);
    };
  }, []);

  // browser connectivity — pauses the composer and shows a banner while offline
  useEffect(() => {
    const on = () => setOnline(true);
    const off = () => setOnline(false);
    window.addEventListener("online", on);
    window.addEventListener("offline", off);
    return () => {
      window.removeEventListener("online", on);
      window.removeEventListener("offline", off);
    };
  }, []);

  const toggleSidebar = useCallback(() => {
    if (window.matchMedia("(min-width: 768px)").matches) {
      setCollapsed((v) => {
        localStorage.setItem(COLLAPSE_KEY, v ? "0" : "1");
        return !v;
      });
    } else {
      setMobileSidebar((v) => !v);
    }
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

  // Auto-scroll that respects the reader: stick to the bottom only while the user
  // is already there; scrolling up during a stream stays put (jump button appears).
  const onScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 96;
    stickRef.current = nearBottom;
    setStick(nearBottom);
  }, []);

  const scrollToBottom = useCallback((behavior: ScrollBehavior = "smooth") => {
    const el = scrollRef.current;
    el?.scrollTo({ top: el.scrollHeight, behavior });
    stickRef.current = true;
    setStick(true);
  }, []);

  useEffect(() => {
    if (stickRef.current) {
      // instant while streaming (smooth queuing lags behind fast tokens)
      scrollToBottom(busy ? "auto" : "smooth");
    }
  }, [active?.turns, busy, scrollToBottom]);

  // switching chats always lands at the latest message
  useEffect(() => {
    scrollToBottom("auto");
  }, [activeId, view, scrollToBottom]);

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
  // that fills with tokens as they arrive and becomes the final answer. Shared by
  // ask(), editMessage() and regenerate().
  async function runQuery(id: string, q: string, history: ChatMsg[]) {
    addTurn(id, { kind: "draft", text: "" });
    setBusy(true);
    setSteps([]);
    setThoughts("");
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    inflightId.current = id;

    // token flushes are coalesced per animation frame — one render per frame, not per SSE chunk
    let draft = "";
    let think = "";
    let raf = 0;
    let rafT = 0;
    const flush = () => {
      raf = 0;
      updateLast(id, { kind: "draft", text: draft });
    };
    const flushThink = () => {
      rafT = 0;
      setThoughts(think);
    };
    const settle = () => {
      if (raf) cancelAnimationFrame(raf);
      if (rafT) cancelAnimationFrame(rafT);
      raf = 0;
      rafT = 0;
    };

    try {
      await streamQuery(
        q,
        history,
        {
          onToken: (t) => {
            draft += t;
            if (!raf) raf = requestAnimationFrame(flush);
          },
          onThink: (t) => {
            think += t;
            if (!rafT) rafT = requestAnimationFrame(flushThink);
          },
          onFinal: (answer) => {
            settle();
            setThoughts("");
            updateLast(id, { kind: "bot", answer, at: Date.now() });
          },
          onError: (msg) => {
            settle();
            updateLast(id, { kind: "error", text: `Stream error: ${msg}` });
          },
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
      settle();
      const msg = e instanceof Error ? e.message : "unknown error";
      updateLast(id, { kind: "error", text: `Request failed: ${msg}. Is the backend running?` });
    } finally {
      settle();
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

  // Regenerate the last answer (or retry the last error): drop it, keep the user
  // message, and re-run with the context that preceded that message.
  async function regenerate() {
    if (busy || !active) return;
    const turns = active.turns;
    const last = turns[turns.length - 1];
    const user = turns[turns.length - 2];
    if (!last || (last.kind !== "bot" && last.kind !== "error")) return;
    if (!user || user.kind !== "user") return;
    const id = active.id;
    const history = toHistory(turns.slice(0, turns.length - 2));
    removeLast(id);
    await runQuery(id, user.text, history);
  }

  function stop() {
    abortRef.current?.abort();
    abortRef.current = null;
    // drop the in-progress draft placeholder — whole answer or nothing
    if (inflightId.current) removeLast(inflightId.current);
    setSteps([]);
    setThoughts("");
    setBusy(false);
  }

  const empty = !active || active.turns.length === 0;
  const lastIdx = (active?.turns.length ?? 0) - 1;

  return (
    <div className="flex h-screen overflow-hidden">
      {/* mobile sidebar overlay */}
      <AnimatePresence>
        {mobileSidebar && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 z-40 bg-black/50 md:hidden"
            onClick={() => setMobileSidebar(false)}
          />
        )}
      </AnimatePresence>
      <div
        className={cn(
          "z-50 max-md:fixed max-md:inset-y-0 max-md:left-0",
          "md:overflow-hidden md:transition-[width] md:duration-200 md:ease-out",
          collapsed ? "md:w-0" : "md:w-64",
        )}
      >
        <Sidebar
          chats={chats}
          activeId={activeId}
          open={mobileSidebar}
          onNew={() => {
            create();
            setView("chat");
            setMobileSidebar(false);
          }}
          onSelect={(id) => {
            select(id);
            setView("chat");
            setMobileSidebar(false);
          }}
          onRename={rename}
          onDelete={(id) => requestDelete([id])}
          onDeleteMany={requestDelete}
          onAbout={() => {
            setView("about");
            setMobileSidebar(false);
          }}
        />
      </div>

      {/* main column */}
      <div className="relative flex min-w-0 flex-1 flex-col">
        {/* header */}
        <header className="flex items-center justify-between gap-3 border-b bg-background/80 px-4 py-2.5 backdrop-blur-xl">
          <div className="flex items-center gap-2">
            <button
              onClick={toggleSidebar}
              className="grid size-9 place-items-center rounded-lg text-muted-foreground transition-colors hover:bg-accent hover:text-foreground active:scale-95"
              aria-label="Toggle sidebar"
              aria-expanded={!collapsed || mobileSidebar}
            >
              <PanelLeft className="size-[18px]" />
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
            <ThemeMenu />
            <button
              onClick={create}
              className="grid size-9 place-items-center rounded-lg text-muted-foreground transition-colors hover:bg-accent hover:text-foreground active:scale-95 md:hidden"
              aria-label="New chat"
            >
              <Plus className="size-[18px]" />
            </button>
          </div>
        </header>

        <AnimatePresence>
          {!online && (
            <motion.div
              role="status"
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
              className="overflow-hidden border-b border-amber-500/30 bg-amber-500/10 text-xs text-amber-700 dark:text-amber-300"
            >
              <div className="flex items-center justify-center gap-2 px-4 py-1.5">
                <WifiOff className="size-3.5" /> You're offline — sending is paused until the connection returns.
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* messages */}
        <div ref={scrollRef} onScroll={onScroll} className="flex-1 overflow-y-auto">
          {view === "about" ? (
            <About />
          ) : (
          <div className="mx-auto w-full max-w-4xl px-4 py-6">
            {empty ? (
              <Home onPick={ask} />
            ) : (
              <div className="flex flex-col gap-4">
                {active!.turns.map((t, i) => {
                  const isLast = i === lastIdx;
                  let body: ReactNode;
                  if (t.kind === "user") {
                    body = (
                      <UserMessage
                        text={t.text}
                        at={t.at}
                        disabled={busy}
                        onEdit={(newText) => editMessage(i, newText)}
                      />
                    );
                  } else if (t.kind === "bot") {
                    body = (
                      <AnswerCard
                        answer={t.answer}
                        at={t.at}
                        onOpenDoc={setDocReq}
                        onRegenerate={isLast && !busy ? regenerate : undefined}
                      />
                    );
                  } else if (t.kind === "draft") {
                    body = <StreamingAnswer text={t.text} steps={steps} thinking={thoughts} />;
                  } else {
                    body = (
                      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-destructive">
                        <span>{t.text}</span>
                        {isLast && !busy && (
                          <button
                            onClick={regenerate}
                            className="inline-flex items-center gap-1.5 rounded-lg border border-destructive/40 px-2.5 py-1 text-xs font-medium transition-colors hover:bg-destructive/15 active:scale-95"
                          >
                            <RefreshCw className="size-3" /> Try again
                          </button>
                        )}
                      </div>
                    );
                  }
                  return (
                    <motion.div
                      key={i}
                      initial={{ opacity: 0, y: 14, scale: 0.985 }}
                      animate={{ opacity: 1, y: 0, scale: 1 }}
                      transition={{ type: "spring", stiffness: 300, damping: 30 }}
                      className="cv-auto"
                    >
                      {body}
                    </motion.div>
                  );
                })}
              </div>
            )}
          </div>
          )}
        </div>

        {/* jump to latest — appears when the reader scrolled up */}
        <AnimatePresence>
          {view === "chat" && !empty && !stick && (
            <motion.button
              initial={{ opacity: 0, y: 8, scale: 0.9, x: "-50%" }}
              animate={{ opacity: 1, y: 0, scale: 1, x: "-50%" }}
              exit={{ opacity: 0, y: 8, scale: 0.9, x: "-50%" }}
              transition={{ type: "spring", stiffness: 400, damping: 28 }}
              onClick={() => scrollToBottom("smooth")}
              aria-label="Scroll to latest message"
              className="absolute bottom-32 left-1/2 z-10 grid size-9 place-items-center rounded-full border bg-card text-muted-foreground pop-shadow transition-colors hover:text-foreground"
            >
              <ArrowDown className="size-4" />
            </motion.button>
          )}
        </AnimatePresence>

        {/* composer (hidden on the About view) */}
        {view === "chat" && (
          <div className="border-t bg-background/50 backdrop-blur-xl">
            <div className="mx-auto w-full max-w-4xl px-4 py-4">
              <Composer
                onSubmit={ask}
                onStop={stop}
                busy={busy}
                disabled={!online}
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

      <AnimatePresence>
        {undo && (
          <UndoToast
            key="undo"
            message={undo.message}
            onUndo={() => {
              restore(undo.removed);
              setUndo(null);
            }}
            onDismiss={() => setUndo(null)}
          />
        )}
      </AnimatePresence>
    </div>
  );
}
