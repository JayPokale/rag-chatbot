import { useCallback, useEffect, useState } from "react";
import type { Answer, ChatMsg } from "@/lib/api";

export type Turn =
  | { kind: "user"; text: string }
  | { kind: "bot"; answer: Answer }
  | { kind: "draft"; text: string; route?: string; confidence?: number }
  | { kind: "error"; text: string };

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

  useEffect(() => persist(chats), [chats]);

  const active = chats.find((c) => c.id === activeId) ?? chats[0];

  const create = useCallback(() => {
    const c = newChat();
    setChats((prev) => [c, ...prev]);
    setActiveId(c.id);
  }, []);

  const select = useCallback((id: string) => setActiveId(id), []);

  const remove = useCallback(
    (id: string) => {
      setChats((prev) => {
        const next = prev.filter((c) => c.id !== id);
        const safe = next.length ? next : [newChat()];
        if (id === activeId) setActiveId(safe[0].id);
        return safe;
      });
    },
    [activeId],
  );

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
        return { ...c, title, turns: [...c.turns, turn] };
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
        turns.push(turn);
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

  return { chats, active, activeId, create, select, remove, rename, addTurn, updateLast, removeLast };
}
