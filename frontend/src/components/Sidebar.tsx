import { useEffect, useRef, useState } from "react";
import {
  Plus, Search, MessageSquare, MoreHorizontal, Pencil, Trash2, Scale,
  CheckSquare, Square, Info, X,
} from "lucide-react";
import type { Chat } from "@/lib/chats";
import { cn } from "@/lib/utils";

interface SidebarProps {
  chats: Chat[];
  activeId: string;
  onNew: () => void;
  onSelect: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;          // App shows a confirmation, then removes
  onDeleteMany: (ids: string[]) => void;   // bulk delete (also confirmed by App)
  onAbout: () => void;
  open: boolean;
}

function Item({
  chat, active, selectMode, checked, onSelect, onToggle, onRename, onDelete,
}: {
  chat: Chat;
  active: boolean;
  selectMode: boolean;
  checked: boolean;
  onSelect: () => void;
  onToggle: () => void;
  onRename: (title: string) => void;
  onDelete: () => void;
}) {
  const [menu, setMenu] = useState(false);
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(chat.title);
  const wrap = useRef<HTMLDivElement>(null);

  useEffect(() => setValue(chat.title), [chat.title]);
  useEffect(() => {
    if (!menu) return;
    const h = (e: MouseEvent) => {
      if (!wrap.current?.contains(e.target as Node)) setMenu(false);
    };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, [menu]);

  const commit = () => {
    const t = value.trim();
    if (t && t !== chat.title) onRename(t);
    else setValue(chat.title);
    setEditing(false);
  };

  if (editing) {
    return (
      <div className="flex items-center gap-2 rounded-lg bg-accent px-2 py-1.5">
        <MessageSquare className="size-3.5 shrink-0 text-muted-foreground" />
        <input
          autoFocus
          value={value}
          aria-label="Rename chat"
          onChange={(e) => setValue(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") commit();
            if (e.key === "Escape") {
              setValue(chat.title);
              setEditing(false);
            }
          }}
          className="min-w-0 flex-1 bg-transparent text-sm outline-none"
        />
      </div>
    );
  }

  return (
    <div ref={wrap} className="group relative">
      <button
        onClick={selectMode ? onToggle : onSelect}
        aria-current={active ? "page" : undefined}
        className={cn(
          "flex w-full items-center gap-2 rounded-lg px-2 py-1.5 pr-7 text-left text-sm transition-colors",
          active && !selectMode
            ? "bg-accent text-foreground"
            : "text-muted-foreground hover:bg-accent hover:text-foreground",
        )}
      >
        {selectMode ? (
          checked ? <CheckSquare className="size-3.5 shrink-0 text-brand" /> : <Square className="size-3.5 shrink-0" />
        ) : (
          <MessageSquare className="size-3.5 shrink-0" />
        )}
        <span className="truncate">{chat.title}</span>
      </button>
      {!selectMode && (
        <button
          aria-label="Chat menu"
          onClick={(e) => {
            e.stopPropagation();
            setMenu((v) => !v);
          }}
          className={cn(
            "absolute right-1 top-1/2 grid size-6 -translate-y-1/2 place-items-center rounded text-muted-foreground opacity-0 transition-opacity hover:bg-background hover:text-foreground focus-visible:opacity-100 group-hover:opacity-100",
            menu && "opacity-100",
          )}
        >
          <MoreHorizontal className="size-3.5" />
        </button>
      )}
      {menu && (
        <div className="absolute right-1 top-full z-50 mt-1 w-36 overflow-hidden rounded-md border bg-card py-1 text-xs shadow-lg">
          <button
            onClick={() => {
              setMenu(false);
              setEditing(true);
            }}
            className="flex w-full items-center gap-2 px-3 py-1.5 text-left hover:bg-accent"
          >
            <Pencil className="size-3" /> Rename
          </button>
          <button
            onClick={() => {
              setMenu(false);
              onDelete();
            }}
            className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-destructive hover:bg-accent"
          >
            <Trash2 className="size-3" /> Delete
          </button>
        </div>
      )}
    </div>
  );
}

export function Sidebar({
  chats, activeId, onNew, onSelect, onRename, onDelete, onDeleteMany, onAbout, open,
}: SidebarProps) {
  const [q, setQ] = useState("");
  const [selectMode, setSelectMode] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());

  const shown = chats.filter((c) => !q.trim() || c.title.toLowerCase().includes(q.toLowerCase()));

  const toggle = (id: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });

  const exitSelect = () => {
    setSelectMode(false);
    setSelected(new Set());
  };

  return (
    <aside
      className={cn(
        "h-full w-64 shrink-0 flex-col border-r bg-muted/40",
        open ? "flex" : "hidden md:flex",
      )}
    >
      <div className="flex items-center gap-2.5 border-b px-4 py-3">
        <span className="grid size-7 place-items-center rounded-lg bg-gradient-to-br from-brand to-brand-2 text-brand-fg">
          <Scale className="size-4" />
        </span>
        <span className="text-sm font-semibold tracking-tight">
          GST <span className="text-gradient font-bold">RAG</span>
        </span>
      </div>

      <div className="border-b p-3">
        <button
          onClick={onNew}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-foreground px-3 py-2 text-sm font-medium text-background transition-all hover:bg-foreground/90 active:scale-[0.98]"
        >
          <Plus className="size-4" /> New chat
        </button>
        <div className="relative mt-2">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
          <input
            type="search"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Search chats…"
            aria-label="Search chats"
            className="h-8 w-full rounded-lg border bg-background pl-8 pr-2 text-xs outline-none transition-colors focus:border-[var(--color-ring)]"
          />
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto p-2">
        <div className="flex items-center justify-between px-2 py-1.5">
          <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
            {selectMode ? `${selected.size} selected` : "History"}
          </p>
          {chats.length > 0 &&
            (selectMode ? (
              <button
                onClick={exitSelect}
                className="inline-flex items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground"
              >
                <X className="size-3" /> Cancel
              </button>
            ) : (
              <button
                onClick={() => setSelectMode(true)}
                className="text-[10px] text-muted-foreground hover:text-foreground"
              >
                Select
              </button>
            ))}
        </div>
        <ul className="space-y-0.5">
          {shown.map((c) => (
            <li key={c.id}>
              <Item
                chat={c}
                active={c.id === activeId}
                selectMode={selectMode}
                checked={selected.has(c.id)}
                onSelect={() => onSelect(c.id)}
                onToggle={() => toggle(c.id)}
                onRename={(t) => onRename(c.id, t)}
                onDelete={() => onDelete(c.id)}
              />
            </li>
          ))}
          {shown.length === 0 && (
            <li className="px-2 py-3 text-center text-xs text-muted-foreground">No chats found</li>
          )}
        </ul>
      </nav>

      {selectMode && selected.size > 0 && (
        <div className="border-t p-3">
          <button
            onClick={() => {
              onDeleteMany([...selected]);
              exitSelect();
            }}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-destructive px-3 py-2 text-sm font-medium text-white transition-colors hover:bg-destructive/90"
          >
            <Trash2 className="size-4" /> Delete {selected.size} chat{selected.size > 1 ? "s" : ""}
          </button>
        </div>
      )}

      <div className="space-y-2 border-t p-3">
        <button
          onClick={onAbout}
          className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-sm text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
        >
          <Info className="size-4" /> About
        </button>
        <div className="flex items-center gap-2 rounded-lg border bg-card p-2.5 text-xs text-muted-foreground">
          <span className="size-2 rounded-full bg-green-400 shadow-[0_0_8px] shadow-green-400" />
          Open-source models only
        </div>
      </div>
    </aside>
  );
}
