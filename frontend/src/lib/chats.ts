import { useCallback, useEffect, useState } from "react";
import type { Answer } from "@/lib/api";

export type Turn =
  | { kind: "user"; text: string }
  | { kind: "bot"; answer: Answer }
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

/** Chat-session store backed by localStorage. */
export function useChats() {
  const [chats, setChats] = useState<Chat[]>(() => {
    const existing = load();
    return existing.length ? existing : [newChat()];
  });
  const [activeId, setActiveId] = useState<string>(() => "");

  // pick an active chat once on mount
  useEffect(() => {
    setActiveId((cur) => cur || chats[0]?.id || "");
    // eslint-disable-next-line react-hooks/exhaustive-deps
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

  return { chats, active, activeId, create, select, remove, rename, addTurn };
}
