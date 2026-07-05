# Architecture Review & Improvement Plan (2026-07-06)

Scope: the deliverables from the senior-architect brief — architecture review, ingestion
redesign (chunks + summaries in SQL, chunking-strategy comparison), orchestration, DB
schema, and a prioritized roadmap. Written against the *current* system (live on the H100,
20,339 chunks, local vLLM Qwen3.6-27B-FP8).

---

## 1. Ingestion redesign — chunks + summaries in SQL, then embed

### 1.1 Chunking strategy: comparison & choice

| Strategy | Fit for GST statutes | Verdict |
|---|---|---|
| **Fixed-size** | destroys section boundaries, splits a proviso from its clause, breaks citations | ✗ never for legal text |
| **Sliding-window** | overlap helps recall but still ignores structure; duplicate content bloats the index | ✗ (we use small overlap inside better methods) |
| **Semantic** (embed every sentence, cut on similarity drop) | good for *unstructured* prose; costs an embed per sentence — expensive at 100k docs | △ fallback only, for no-anchor bodies |
| **Recursive** (split on biggest separator first: Act→Chapter→Section→clause) | matches the statute hierarchy exactly; deterministic; clean citations | ✓ **primary** |
| **Hierarchical** (explicit tree, provenance IDs) | preserves Act>Chapter>Section provenance; enables precise citations | ✓ **we already do a form of this** (`parent_section_path`) |
| **Parent-child / parent-document** (index small, return large) | the single biggest quality lever for legal QA: retrieve the precise sub-clause, feed the whole section to the LLM | ✓ **already implemented** (`small_to_big` + `parent_text`) |

**Decision — keep and formalize the current hybrid:** recursive, document-type-aware
legal splitting (`chunking/legal_splitter.py`) with **parent-document retrieval**
(small-to-big), and a **semantic fallback** only for bodies with no section anchors. This
is exactly what the 2026 legal-RAG literature recommends ([Edtek](https://edtek.ai/kb/chunking-strategies-legal-reference-documents/),
[SurePrompts](https://sureprompts.com/blog/chunking-strategies-for-rag),
[Reliable Retrieval in RAG for Large Legal Datasets](https://arxiv.org/pdf/2510.06999),
[KohakuRAG hierarchical indexing](https://arxiv.org/pdf/2603.07612)). The "~12k chunks"
target is a tuning of `chunking.max_tokens` (raise from 480→~700 to land ~12k on the
non-case corpus; smaller = more chunks, higher recall, more index) — a config change, not
a rewrite.

**The one genuinely new idea worth adding: contextual + summary augmentation.** Per
[Anthropic contextual retrieval] the project already prepends an LLM context line
(`CONTEXTUAL=1`). Extend this to also generate a **1–2 sentence chunk summary** and a
**per-document summary**, persisted so retrieval can (a) embed `summary + chunk` and
(b) do summary-level routing. The brief's "summaries in a table before ingest" is the right
shape — see the schema below.

### 1.2 SQL schema (SQLite by default, Postgres when `PG_DSN` set)

```sql
-- documents: one row per source file
CREATE TABLE documents (
  doc_id        TEXT PRIMARY KEY,
  title         TEXT,
  doc_type      TEXT,              -- act | rule | notification | circular | case
  source_path   TEXT,
  source_url    TEXT,
  effective_date DATE,
  summary       TEXT,              -- LLM document-level summary (generated pre-ingest)
  n_chunks      INTEGER,
  status        TEXT DEFAULT 'pending', -- pending | summarized | embedded | failed
  created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- chunks: one row per retrievable unit, with its summary, BEFORE embedding
CREATE TABLE chunks (
  chunk_id      TEXT PRIMARY KEY,
  doc_id        TEXT REFERENCES documents(doc_id),
  seq           INTEGER,           -- order within the doc
  text          TEXT NOT NULL,     -- the chunk body
  parent_text   TEXT,              -- the whole section (parent-document retrieval)
  section_path  TEXT,              -- Act > Chapter > Section (provenance)
  context_line  TEXT,              -- Anthropic contextual line (prepended before embed)
  summary       TEXT,              -- 1-2 sentence chunk summary
  content_hash  TEXT,
  embedded      INTEGER DEFAULT 0, -- 0 until upserted into Qdrant
  UNIQUE(doc_id, content_hash)
);
CREATE INDEX idx_chunks_doc ON chunks(doc_id);
CREATE INDEX idx_chunks_embedded ON chunks(embedded);
```

### 1.3 Orchestration flow (two-phase, summary-gated)

```
Phase A — PREPARE (no embedding yet)
  for each document:
    parse (PDF/OCR) → recursive legal chunk → write chunks rows (embedded=0)
    generate doc.summary + chunk.summary + chunk.context_line via vLLM (batched, async)
    mark document.status = 'summarized'
  BARRIER: proceed only when all targeted docs are 'summarized' (or explicitly skipped)

Phase B — EMBED (only after Phase A completes)
  stream chunks WHERE embedded=0:
    embed (context_line + text) with bge-m3 (GPU-batched)
    upsert into Qdrant (dense + sparse)
    set chunks.embedded = 1 ; document.status = 'embedded'
```

Benefits: **resumable** (status columns are the manifest), **inspectable** (you can read
every chunk + summary in SQL before spending GPU on embeddings — exactly the review loop
the owner wants), and the **summary-gate** guarantees no half-summarized index.

Implementation note: this is an *additive* module (`gst_rag/ingestion/prepare.py` writing
the tables + `scripts/ingest_sql.py`), layered over the existing splitter — it does **not**
replace the working `ingest_all.sh` path, so the live index is never at risk.

---

## 2. Architecture review — issues & concrete fixes

| Area | Current | Issue | Fix (priority) |
|---|---|---|---|
| **Orchestration** | linear pipeline, web-on-miss | good; web tier only official domains | add **untrusted-web + LLM-verify** tier (see §5) — P1 |
| **Background jobs** | ingest is a blocking script | fine for batch; no queue | add a tiny job table + `status` polling (schema above) — P2 |
| **Async** | sync httpx per LLM call | contextual ingest is threaded; serve is sync | make the vLLM client `async` for concurrent chunk summaries — P2 |
| **DB design** | rates in SQL; chunks only in Qdrant | no inspectable chunk store | the `chunks`/`documents` tables above — P1 |
| **Caching** | semantic cache **now OFF** (wrong-answer risk) | was serving stale answers | keep off; if needed, exact-normalized-query cache only — done |
| **Indexing** | Qdrant dense+sparse, INT8 | solid | add `summary` payload for summary-level rerank — P3 |
| **Retrieval** | hybrid + rerank + CRAG + small-to-big | strong (hit@k ~0.94) | contextual reingest is the remaining lever — P1 |
| **Prompt mgmt** | prompts in `llm/prompts.py` | centralized, good | add prompt versioning in the query log — P3 |
| **Error handling** | graceful degradation everywhere | good | surface degraded state in `/health` (done) |
| **Observability** | `/metrics`, query log, audit | good | add per-stage latency to the query log — P2 |
| **Monitoring** | `/health` deep | good | add a `/health` uptime probe for the vLLM (done in serve script) |
| **Retries** | LLM circuit breaker + 429 retry | good | add embed-batch retry on CUDA OOM — P3 |

**Top bottleneck today:** the shared H100 (a co-tenant vLLM at 0.92 util). Not a code
problem — a resourcing one. Documented in `docs/DEPLOY_H100.md`.

---

## 3. Chat editing (implemented this cycle)

Edit any user message → truncate the conversation at that turn → resend with **only the
context before the edit**. Prevents context poisoning (a wrong earlier turn can't taint the
regenerated answer). Frontend-only + the stateless pipeline; no backend change (history is
already client-supplied per request). See `frontend/src/lib/chats.ts` `editTurn()`.

---

## 4. Frontend (rebuilt this cycle)

Minimal, premium, **light + dark** with a system-aware toggle. Design tokens rewritten
(neutral base + single indigo accent), all components restyled, skeleton loaders, empty
states, a11y labels, reduced-motion respected. Original implementation — inspired by the
patterns of Linear / Vercel / Perplexity (generous whitespace, one accent, quiet borders,
content-first) without copying any.

---

## 5. Untrusted-web + verify tier (recommended, P1 — design)

The official-domain tier is thin (gov PDFs). Add a second web tier: search the open web
(any domain), fetch the top 2–3 results, and have the LLM **cross-check** them against each
other and the retrieved corpus, emitting an answer only for claims ≥2 sources agree on —
labelled "web-sourced, verify." Trust comes from *agreement + verification*, not domain
allowlisting. Keep it behind the official tier (official first, then verified-open-web, then
general). This is the honest way to answer what gov sites don't cover.

---

## 6. Prioritized roadmap

1. **P0 (done this cycle):** repeated-answer fix, cache off, `/api` route, general-answer
   polish, frontend rebuild, chat editing.
2. **P1:** SQL chunks+summaries prepare-phase (`ingest_sql.py`); contextual reingest on the
   H100; untrusted-web verify tier.
3. **P2:** async vLLM client; per-stage latency in the query log; job-status polling.
4. **P3:** summary-level rerank; prompt versioning; embed-batch OOM retry.

Everything P1+ is additive and does not risk the live index.
