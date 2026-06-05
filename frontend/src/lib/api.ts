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

export interface Health {
  status: string;
  indexed_chunks: number;
}

export async function queryApi(query: string): Promise<Answer> {
  const r = await fetch("/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function getDocument(docId: string): Promise<GstDocument> {
  const r = await fetch(`/document/${encodeURIComponent(docId)}`);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function getSection(docId: string, chunkId: string): Promise<RenderedSection> {
  const r = await fetch(`/section/${encodeURIComponent(docId)}/${encodeURIComponent(chunkId)}`);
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
