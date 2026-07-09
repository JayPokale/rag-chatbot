import { useCallback, useEffect, useState } from "react";
import type { Answer, ChatMsg } from "@/lib/api";

// `at` is stamped when the turn is added; optional so chats saved before the
// field existed still parse.
export type Turn = (
  | { kind: "user"; text: string }
  | { kind: "bot"; answer: Answer }
  | { kind: "draft"; text: string }
  | { kind: "error"; text: string }
) & { at?: number };

export interface Chat {
  id: string;
  title: string;
  turns: Turn[];
  createdAt: number;
}

const KEY = "gst-rag-chats-v1";

function uid(): string {
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
}

function load(): Chat[] {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return JSON.parse(raw) as Chat[];
  } catch {
    /* ignore corrupt storage */
  }
  return [];
}

function persist(chats: Chat[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(chats));
  } catch {
    /* quota / private mode — non-fatal */
  }
}

export function newChat(): Chat {
  return { id: uid(), title: "New chat", turns: [], createdAt: Date.now() };
}

// --- server mirror ---------------------------------------------------------
// Chats are shared across every logged-in tester: GET /chats on mount merges the
// server's copy with localStorage; every local change PUTs back (the server merges
// by id, so parallel browsers don't clobber each other). All calls fail soft —
// offline dev or an expired session just falls back to local-only behaviour.

function lastAt(c: Chat): number {
  return c.turns[c.turns.length - 1]?.at ?? c.createdAt;
}

/** Union by id; when both sides have a chat, the one with the newer last turn wins. */
function mergeChats(a: Chat[], b: Chat[]): Chat[] {
  const byId = new Map<string, Chat>();
  for (const c of [...a, ...b]) {
    const prev = byId.get(c.id);
    if (!prev || lastAt(c) > lastAt(prev)) byId.set(c.id, c);
  }
  return [...byId.values()].sort((x, y) => y.createdAt - x.createdAt);
}

async function fetchServerChats(): Promise<Chat[]> {
  const r = await fetch("/chats");
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

let pushTimer: ReturnType<typeof setTimeout> | undefined;

function pushServerChats(chats: Chat[]): void {
  clearTimeout(pushTimer);
  pushTimer = setTimeout(() => {
    // in-flight drafts are transient UI state; empty shells stay local-only
    const clean = chats
      .map((c) => ({ ...c, turns: c.turns.filter((t) => t.kind !== "draft") }))
      .filter((c) => c.turns.length > 0);
    if (!clean.length) return;
    fetch("/chats", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(clean),
    }).catch(() => {
      /* offline / logged out — localStorage still has it */
    });
  }, 800);
}

function deleteServerChats(ids: string[]): void {
  for (const id of ids) {
    fetch(`/chats/${encodeURIComponent(id)}`, { method: "DELETE" }).catch(() => {
      /* non-fatal */
    });
  }
}

/** Resolved (user/bot) turns -> LLM-style history for the backend. Drafts/errors
 *  are dropped; only completed exchanges carry context. Bounded to the last few. */
export function toHistory(turns: Turn[], max = 6): ChatMsg[] {
  const msgs: ChatMsg[] = [];
  for (const t of turns) {
    if (t.kind === "user") msgs.push({ role: "user", content: t.text });
    else if (t.kind === "bot") msgs.push({ role: "assistant", content: t.answer.text });
  }
  return msgs.slice(-max);
}

// --- URL <-> active-chat id (?c=<id>), no router dependency ---
function idFromUrl(): string {
  try {
    return new URLSearchParams(window.location.search).get("c") || "";
  } catch {
    return "";
  }
}

function writeUrl(id: string): void {
  try {
    const u = new URL(window.location.href);
    if (u.searchParams.get("c") === id) return;
    u.searchParams.set("c", id);
    window.history.pushState({ c: id }, "", u);
  } catch {
    /* non-fatal */
  }
}

/** Chat-session store backed by localStorage. */
export function useChats() {
  const [chats, setChats] = useState<Chat[]>(() => {
    const existing = load();
    return existing.length ? existing : [newChat()];
  });
  const [activeId, setActiveId] = useState<string>(() => "");

  // pick an active chat once on mount: prefer the id in the URL (?c=) when it
  // points at a real chat, else the most recent one.
  useEffect(() => {
    setActiveId((cur) => {
      if (cur) return cur;
      const fromUrl = idFromUrl();
      if (fromUrl && chats.some((c) => c.id === fromUrl)) return fromUrl;
      return chats[0]?.id || "";
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // keep the URL in sync with the active chat + react to back/forward.
  useEffect(() => {
    if (activeId) writeUrl(activeId);
  }, [activeId]);

  useEffect(() => {
    const onPop = () => {
      const id = idFromUrl();
      if (id) setActiveId(id);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // pull the shared server history once on mount and merge it in (server wins on
  // newer last-turn). Failure = not logged in / offline -> stay local-only.
  useEffect(() => {
    fetchServerChats()
      .then((server) => {
        if (server.length) setChats((prev) => mergeChats(prev, server));
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    persist(chats);
    pushServerChats(chats); // debounced; server merges by id
  }, [chats]);

  const active = chats.find((c) => c.id === activeId) ?? chats[0];

  const create = useCallback(() => {
    const c = newChat();
    setChats((prev) => [c, ...prev]);
    setActiveId(c.id);
  }, []);

  const select = useCallback((id: string) => setActiveId(id), []);

  // Remove one or many chats. Returns the removed chats (with their original index) so
  // the caller can offer Undo. A brand-new empty chat is created if the list would empty.
  const removeMany = useCallback(
    (ids: string[]): { chat: Chat; index: number }[] => {
      const set = new Set(ids);
      let removed: { chat: Chat; index: number }[] = [];
      deleteServerChats(ids); // Undo re-PUTs them via the persist effect
      setChats((prev) => {
        removed = prev
          .map((c, index) => ({ chat: c, index }))
          .filter(({ chat }) => set.has(chat.id));
        const next = prev.filter((c) => !set.has(c.id));
        const safe = next.length ? next : [newChat()];
        if (set.has(activeId)) setActiveId(safe[0].id);
        return safe;
      });
      return removed;
    },
    [activeId],
  );

  const remove = useCallback(
    (id: string) => removeMany([id]),
    [removeMany],
  );

  // Re-insert previously removed chats at their original positions (Undo).
  const restore = useCallback((items: { chat: Chat; index: number }[]) => {
    if (!items.length) return;
    setChats((prev) => {
      const next = [...prev];
      // insert in ascending index order so positions stay correct
      [...items]
        .sort((a, b) => a.index - b.index)
        .forEach(({ chat, index }) => {
          if (!next.some((c) => c.id === chat.id)) {
            next.splice(Math.min(index, next.length), 0, chat);
          }
        });
      return next;
    });
    setActiveId(items[0].chat.id);
  }, []);

  const rename = useCallback((id: string, title: string) => {
    const t = title.trim();
    if (!t) return;
    setChats((prev) => prev.map((c) => (c.id === id ? { ...c, title: t } : c)));
  }, []);

  const addTurn = useCallback((id: string, turn: Turn) => {
    setChats((prev) =>
      prev.map((c) => {
        if (c.id !== id) return c;
        const title =
          c.turns.length === 0 && turn.kind === "user"
            ? turn.text.slice(0, 40) + (turn.text.length > 40 ? "…" : "")
            : c.title;
        return { ...c, title, turns: [...c.turns, { ...turn, at: turn.at ?? Date.now() }] };
      }),
    );
  }, []);

  // Replace the last turn of a chat — used to update a streaming draft in place
  // and to swap it for the final verified answer.
  const updateLast = useCallback((id: string, turn: Turn) => {
    setChats((prev) =>
      prev.map((c) => {
        if (c.id !== id || c.turns.length === 0) return c;
        const turns = c.turns.slice(0, -1);
        const prev = c.turns[c.turns.length - 1];
        turns.push({ ...turn, at: turn.at ?? prev.at ?? Date.now() });
        return { ...c, turns };
      }),
    );
  }, []);

  // Drop the last turn — used on Stop to remove the in-progress draft placeholder
  // (we show the whole answer or nothing, so a cancelled draft leaves no remnant).
  const removeLast = useCallback((id: string) => {
    setChats((prev) =>
      prev.map((c) =>
        c.id === id && c.turns.length ? { ...c, turns: c.turns.slice(0, -1) } : c,
      ),
    );
  }, []);

  // Chat editing: replace the user message at `index` with `text` and DROP every turn
  // after it (the now-stale answer + any later turns). Returns the history (turns BEFORE
  // the edited message) so the caller can regenerate with clean, un-poisoned context.
  const editTurn = useCallback(
    (id: string, index: number, text: string): ChatMsg[] => {
      let history: ChatMsg[] = [];
      setChats((prev) =>
        prev.map((c) => {
          if (c.id !== id) return c;
          const before = c.turns.slice(0, index);           // untouched earlier context
          history = toHistory(before);
          const edited: Turn = { kind: "user", text, at: Date.now() };
          return { ...c, turns: [...before, edited] };       // everything after is invalidated
        }),
      );
      return history;
    },
    [],
  );

  return { chats, active, activeId, create, select, remove, removeMany, restore,
           rename, addTurn, updateLast, removeLast, editTurn };
}
