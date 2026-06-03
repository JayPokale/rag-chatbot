import { useEffect, useRef, useState } from "react";
import { Plus, Search, MessageSquare, MoreHorizontal, Pencil, Trash2, Scale } from "lucide-react";
import type { Chat } from "@/lib/chats";
import { cn } from "@/lib/utils";

interface SidebarProps {
  chats: Chat[];
  activeId: string;
  onNew: () => void;
  onSelect: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;
  open: boolean;
}

function Item({
  chat,
  active,
  onSelect,
  onRename,
  onDelete,
}: {
  chat: Chat;
  active: boolean;
  onSelect: () => void;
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
        onClick={onSelect}
        className={cn(
          "flex w-full items-center gap-2 rounded-lg px-2 py-1.5 pr-7 text-left text-sm transition-colors",
          active
            ? "bg-accent text-foreground"
            : "text-muted-foreground hover:bg-accent hover:text-foreground",
        )}
      >
        <MessageSquare className="size-3.5 shrink-0" />
        <span className="truncate">{chat.title}</span>
      </button>
      <button
        aria-label="Chat menu"
        onClick={(e) => {
          e.stopPropagation();
          setMenu((v) => !v);
        }}
        className={cn(
          "absolute right-1 top-1/2 grid size-6 -translate-y-1/2 place-items-center rounded text-muted-foreground opacity-0 transition-opacity hover:bg-background hover:text-foreground group-hover:opacity-100",
          menu && "opacity-100",
        )}
      >
        <MoreHorizontal className="size-3.5" />
      </button>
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

export function Sidebar({ chats, activeId, onNew, onSelect, onRename, onDelete, open }: SidebarProps) {
  const [q, setQ] = useState("");
  const shown = chats.filter((c) => !q.trim() || c.title.toLowerCase().includes(q.toLowerCase()));

  return (
    <aside
      className={cn(
        "h-full w-64 shrink-0 flex-col border-r bg-[oklch(0.1_0.005_280)]",
        open ? "flex" : "hidden md:flex",
      )}
    >
      <div className="flex items-center gap-2 border-b px-4 py-3">
        <span className="grid size-7 place-items-center rounded-lg bg-gradient-to-br from-brand to-brand-2 text-white">
          <Scale className="size-4" />
        </span>
        <span className="text-sm font-semibold tracking-tight">
          GST <span className="text-gradient font-bold">RAG</span>
        </span>
      </div>

      <div className="border-b p-3">
        <button
          onClick={onNew}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-foreground px-3 py-2 text-sm font-medium text-background transition-colors hover:bg-foreground/90"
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
            className="h-8 w-full rounded-lg border bg-background pl-8 pr-2 text-xs outline-none transition-colors focus:border-[oklch(0.72_0.18_280/50%)]"
          />
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto p-2">
        <p className="px-2 py-1.5 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
          History
        </p>
        <ul className="space-y-0.5">
          {shown.map((c) => (
            <li key={c.id}>
              <Item
                chat={c}
                active={c.id === activeId}
                onSelect={() => onSelect(c.id)}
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

      <div className="border-t p-3">
        <div className="flex items-center gap-2 rounded-lg border bg-card p-2.5 text-xs text-muted-foreground">
          <span className="size-2 rounded-full bg-green-400 shadow-[0_0_8px] shadow-green-400" />
          Open-source models only
        </div>
      </div>
    </aside>
  );
}
