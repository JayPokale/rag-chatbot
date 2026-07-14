// API client + types mirroring gst_rag/schema.py (Answer, Citation).

export interface Citation {
  marker: string;
  label: string;
  doc_type: string;
  section_number?: string | null;
  notification_number?: string | null;
  effective_date?: string | null;
  source_url?: string | null;
  doc_id?: string | null;
  chunk_id?: string | null;
  section_path?: string | null;
}

export interface DocSection {
  section_id: string;
  section_number?: string | null;
  section_path?: string | null;
  heading: string;
  text: string;
  chunk_ids: string[];
}

export interface GstDocument {
  doc_id: string | null;
  title: string;
  doc_type?: string | null;
  source_url?: string | null;
  effective_date?: string | null;
  sections: DocSection[];
}

export interface RenderedSection {
  doc_id: string;
  title: string;
  doc_type?: string | null;
  source_url?: string | null;
  effective_date?: string | null;
  section_number?: string | null;
  section_path?: string | null;
  heading?: string | null;
  text: string;
  generated: boolean;
}

export interface Answer {
  query: string;
  route: string;
  text: string;
  citations: Citation[];
  confidence: number;
  abstained: boolean;
  debated: boolean;
  as_of?: string | null;
  disclaimer: string;
}

export interface BuildInfo {
  project: string;
  version: string;
  author: string;
  website: string;
  copyright: string;
  license: string;
  build_date: string;
  git_commit: string;
  backend_version: string;
}

export interface Health {
  status: string;
  indexed_chunks: number;
  build?: BuildInfo;
  legal_files_ok?: boolean;
}

export interface ChatMsg {
  role: "user" | "assistant";
  content: string;
}

/** Session cookie expired / browser reopened -> the API answers 401. Bounce to
 *  "/" so the auth middleware serves the login page, instead of surfacing a
 *  misleading "is the backend running?" error in the chat. */
function bounceOn401(r: Response): boolean {
  if (r.status !== 401) return false;
  window.location.href = "/";
  return true;
}

export async function queryApi(query: string, history: ChatMsg[] = []): Promise<Answer> {
  const r = await fetch("/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, history }),
  });
  if (bounceOn401(r)) return new Promise(() => {}); // page is navigating away
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export interface StreamMeta {
  route: string;
  confidence: number;
  abstained: boolean;
}

export interface StreamStatus {
  stage: string;
  label: string;
  count?: number;
  items?: string[];
}

export interface StreamHandlers {
  onMeta?: (m: StreamMeta) => void;
  onToken?: (t: string) => void;
  onFinal?: (a: Answer) => void;
  onError?: (msg: string) => void;
  onStatus?: (s: StreamStatus) => void;
  /** live reasoning trace (thinking mode) — display-only, never part of the answer */
  onThink?: (t: string) => void;
}

/** POST /query/stream and dispatch SSE events (status* -> meta -> token* -> final).
 *  Pass `signal` to cancel the request (Stop button) — an abort resolves quietly,
 *  it does NOT call onError. */
export async function streamQuery(
  query: string,
  history: ChatMsg[],
  h: StreamHandlers,
  signal?: AbortSignal,
  thinking?: boolean,
): Promise<void> {
  let r: Response;
  try {
    r = await fetch("/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, history, thinking }),
      signal,
    });
  } catch (e) {
    if ((e as Error)?.name === "AbortError") return; // user stopped — silent
    throw e;
  }
  if (bounceOn401(r)) return; // login expired — navigating to the login page
  if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);

  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    let done: boolean, value: Uint8Array | undefined;
    try {
      ({ done, value } = await reader.read());
    } catch (e) {
      if ((e as Error)?.name === "AbortError") return; // user stopped mid-stream
      throw e;
    }
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const blocks = buf.split("\n\n");
    buf = blocks.pop() ?? ""; // keep the trailing partial block
    for (const block of blocks) {
      const line = block.split("\n").find((l) => l.startsWith("data:"));
      if (!line) continue;
      let ev: { type: string; [k: string]: unknown };
      try {
        ev = JSON.parse(line.slice(5).trim());
      } catch {
        continue;
      }
      if (ev.type === "meta") h.onMeta?.(ev as unknown as StreamMeta);
      else if (ev.type === "token") h.onToken?.(ev.text as string);
      else if (ev.type === "think") h.onThink?.(ev.text as string);
      else if (ev.type === "final") h.onFinal?.(ev.answer as Answer);
      else if (ev.type === "error") h.onError?.(ev.message as string);
      else if (ev.type === "status") h.onStatus?.(ev as unknown as StreamStatus);
    }
  }
}

export async function getDocument(docId: string): Promise<GstDocument> {
  const r = await fetch(`/document/${encodeURIComponent(docId)}`);
  if (bounceOn401(r)) return new Promise(() => {});
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function getSection(docId: string, chunkId: string): Promise<RenderedSection> {
  const r = await fetch(`/section/${encodeURIComponent(docId)}/${encodeURIComponent(chunkId)}`);
  if (bounceOn401(r)) return new Promise(() => {});
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function healthApi(): Promise<Health> {
  const r = await fetch("/health");
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function feedbackApi(query: string, answer: string, helpful: boolean): Promise<void> {
  await fetch("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, answer, helpful }),
  });
}
