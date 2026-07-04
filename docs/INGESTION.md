# How to ingest — the complete guide

Everything needed to load documents into the GST RAG system: prerequisites, commands,
what happens internally, expected output, and recovery. Two indexes are built from two
document sets:

| Index | Source | Where | Role |
|-------|--------|-------|------|
| **Primary** | statute / rules / circulars / notifications (PDF, .md, .txt) under `data/raw/` | `qdrant_data/` | authoritative legal text |
| **Reference** | case-law markdown under `data/raw/cases_md/` | `qdrant_data_cases/` | supporting rulings, soft-discounted (`reference_weight: 0.85`) so statute always wins close calls |

---

## 1. Prerequisites

- Python **3.11+** with the repo installed editable: `pip install -e .`
- Core deps: `pip install -r requirements.txt`
- ML deps (real embeddings — **required** for a usable index):
  `pip install -r requirements-ml.txt` (bge-m3 + reranker + NLI; needs torch)
- An LLM key in `.env` (`GROQ_API_KEY=…`) **only if** using `CONTEXTUAL=1` (contextual
  retrieval calls the LLM once per chunk at ingest). Plain ingest needs no LLM.
- **OCR** (optional, for scanned PDFs): the system `tesseract` binary
  (`pacman -S tesseract tesseract-data-eng` / `apt install tesseract-ocr`) + `pytesseract`.
  If absent, scanned pages are skipped with a logged warning (ingest never crashes).

Verify the environment before a long run:

```bash
python -c "from gst_rag.embeddings import get_embedder; print('embedder real:', get_embedder().is_real)"
```

If this prints `False`, **stop** — a hash-fallback embedder builds a garbage index
(hit@k = 0). Fix torch/FlagEmbedding first. `scripts/server_ingest.sh` runs this preflight
for you and refuses to proceed on the fallback.

---

## 2. Infrastructure (optional)

The pipeline degrades gracefully — every store has an in-memory/embedded fallback, so you
can ingest with **no Docker at all** (embedded Qdrant at `qdrant_data/`, in-memory rates).

For the full stack:

```bash
make up        # qdrant · postgres · neo4j · redis (docker/docker-compose.yml)
make init      # create Postgres rate table + indexes
```

With Postgres up, extracted rates persist to the DB. Without it, they persist to
`data/rates_extracted.json` instead (see §6).

---

## 3. Local ingestion commands

```bash
# put documents under data/raw/  (PDFs, .md, .txt). Case-law .md go in data/raw/cases_md/
python scripts/ingest.py                 # incremental: only new/changed docs embed
python scripts/ingest.py --no-resume     # FRESH: rebuild from scratch (ignore the manifest)
python scripts/ingest.py data/raw/foo.pdf  # a single file / directory
```

> Embedded Qdrant is **single-writer**. Stop the API (`make serve`) before ingesting, or
> run the Qdrant server (`make up`) so ingest and API can share it.

---

## 4. Server ingestion (A100) — one command

On the compute node, with serving stopped:

```bash
# incremental (add new docs):
bash scripts/ingest_all.sh

# fresh rebuild of BOTH indexes (required after a chunker/splitter change):
FRESH=1 bash scripts/ingest_all.sh

# fresh + contextual retrieval (best recall; needs a live LLM key):
FRESH=1 CONTEXTUAL=1 bash scripts/ingest_all.sh

# rebuild statute only, resume cases:
FRESH=1 FRESH_CASES=0 bash scripts/ingest_all.sh
```

`ingest_all.sh` runs the statute pass (`server_ingest.sh`) then the case-law pass
(`reingest_cases.sh`). It builds on disk, runs the real-embedder preflight and a coverage
check, and swaps the finished index into place (old copy kept at `qdrant_data.old`).

**Timing (A100):** statute ~15–25 min (+15–40 with `CONTEXTUAL=1`); cases ~30–45 min.
Grab a 3-hour Slurm allocation.

### Contextual retrieval (`CONTEXTUAL=1`)

For each chunk, an LLM writes a one-sentence "situating" line (Act > Chapter > Section +
subject) that is prepended to the chunk's **actual text** before embedding — Anthropic's
contextual-retrieval method. This is the "summary + content" mode: one embedding per chunk,
summary glued to content, big recall win. Calls are disk-cached
(`data/.context_cache.json`), so re-runs are free. Statute only (case headnotes are already
self-describing).

### Case-law ingestion

Case markdown is chunked headnote-only (`cases_summary_only: true`) → ~1–2 chunks/case
instead of ~13, ~5× smaller index. The pass is **resumable** via
`data_cases/.ingest_manifest.json`: if the Slurm job dies, re-run `ingest_all.sh` — statute
no-ops and cases continue where they stopped.

---

## 5. OCR

Scanned or garbled PDF pages are detected (image-only pages + mojibake text layers) and
OCR'd automatically at ingest (`gst_rag/ingestion/ocr.py`). Results are cached per page in
`data/.ocr_cache.json` — committed for the known corpus, so the server needs no OCR engine
for those documents. New scanned PDFs need `tesseract` present locally; OCR them once, then
commit the updated cache.

---

## 6. Rate extraction (document-driven)

GST rates are **extracted from official rate-notification PDFs at ingest**
(`gst_rag/ingestion/rate_tables.py`) — never hand-fixed at answer time. Flow:

1. A notification PDF is parsed; schedule tables (`S.No | HSN | description | rate%`) are
   extracted with a quality gate (≥3 columns, a numeric rate, a recognizable HSN/desc).
2. Rows are persisted via `RatesDB.persist_extracted()`:
   - **with Postgres** → the `gst_rates` table (bitemporal);
   - **without Postgres** → `data/rates_extracted.json` (survives across processes, so a
     server ingest hands rates to the serving process without a DB).
3. Rows **without a notification reference are dropped** — every served rate must trace to
   a document.
4. **Supersede:** a newer notification for an HSN closes the older row's validity
   (`valid_to`), so a point-in-time query returns the rate that was in force then.

`data/rates_seed.json` is a **hand-written bootstrap for offline dev only** — used solely
when no document-extracted rates exist yet. Disable it for a pure-document deployment:

```bash
GST_RATES_SEED=off        # env, or rates.allow_seed_bootstrap: false in configs/pipeline.yaml
```

Every rate answer names its notification, e.g.
`Mobile phones (HSN 8517): 18% GST … — Notification 03/2020-CT(R), w.e.f. 2020-04-01 [1]`.

---

## 7. What happens internally (pipeline)

`scripts/ingest.py` → `gst_rag/ingestion/ingest_path()` per document:

1. **Parse** (`ingestion/parser.py`) — PyMuPDF text; bad/scanned pages → OCR
   (`ingestion/ocr.py`); layout-aware heading detection (`ingestion/layout.py`).
2. **Metadata** (`ingestion/metadata_extractor.py`) — doc type, title, effective date,
   notification number, Act namespace.
3. **Rate tables** — if a rate notification, extract + persist rates (§6).
4. **Chunk** (`chunking/legal_splitter.py`) — statute → section/rule-anchored chunks with
   full breadcrumb (`Act > Chapter > Section`); circulars → layout-heading chunks; case .md
   → headnote chunks. Amendment-marker-tolerant anchors; Act-namespaced provision keys.
5. **Contextual annotate** (optional, `chunking/contextual.py`) — one LLM context line per
   chunk before embedding.
6. **Dedup** (`ingestion/dedup.py`) — drop intra-doc repeats (headers/boilerplate).
7. **Embed** — bge-m3 dense + sparse (+ ColBERT multivectors), batched on GPU.
8. **Upsert** — into Qdrant (`vectorstore/qdrant_store.py`), payload carries parent text +
   effective/valid dates for bitemporal filtering.
9. **Graph** — provision cross-reference edges recorded (`graph/graph_store.py`).
10. A per-document entry is written to the resume **manifest**.

---

## 8. Health verification

After ingest, confirm the index:

```bash
# chunk count + backends + build/version + legal-files status
curl -s localhost:8000/health | python -m json.tool

# or offline:
python -c "from gst_rag.vectorstore import get_store; print('chunks:', get_store().count())"
```

Expected: `indexed_chunks` ≈ 3302 (statute only) or higher with cases. `build` shows the
version/commit; `legal_files_ok` should be `true`.

Run the live response battery (one query per route) after any change:

```bash
python scripts/smoke_queries.py
```

---

## 9. Common errors & troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `embedder real: False` / hit@k = 0 | torch/FlagEmbedding broken → hash fallback | `pip install -r requirements-ml.txt`; never ingest on the fallback |
| `[Errno 28] No space left on device` | `$HOME` full on the server | use `scripts/server_ingest.sh` (writes to `/dev/shm`); `BUILD=ram` |
| `indexed_chunks=0` after serving | stale `/dev/shm/qdrant_data` copy | `serve_ram.sh` re-copies; or `rm -rf /dev/shm/qdrant_data && cp -r qdrant_data /dev/shm/` |
| single-writer lock error | API running while ingesting embedded Qdrant | stop `make serve`, or run `make up` (server mode) |
| scanned PDF has no text | no OCR engine | install `tesseract`; or accept the logged skip |
| rate answer shows seed data on the server | extracted rates didn't reach serving | ensure `data/rates_extracted.json` was produced by ingest; or run Postgres; `GST_RATES_SEED=off` for pure-document |
| contextual ingest aborts | LLM throttled/down | it's strict by default (won't half-annotate); fix the key or drop `CONTEXTUAL=1` |

---

## 10. Recovery after interruption

- **Statute pass** is incremental via `data/.ingest_manifest.json` — re-run the same
  command; only new/changed docs re-embed.
- **Case pass** is resumable via `data_cases/.ingest_manifest.json` — re-run
  `ingest_all.sh`; it continues from the last completed case.
- A crash never corrupts the live index: `server_ingest.sh` builds alongside
  (`qdrant_data.new`) and swaps only on success (previous index kept at `qdrant_data.old`).
- To force a clean rebuild, add `FRESH=1` (statute) / `FRESH_CASES=1` (cases).
