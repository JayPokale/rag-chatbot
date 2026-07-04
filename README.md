<div align="center">

# ⚖️ GST RAG Chatbot

**Production-grade Retrieval-Augmented Generation for Indian GST law.**

Answers questions over GST *Acts · Rules · Notifications · Circulars · Instructions* —
with citations, confidence gating, and a faithfulness verifier.

`100% open-weight models` · `no retrain when the law changes` · `bitemporal "as-of-date" answers`

</div>

---

## ✨ Why this is not a toy RAG

GST isn't one retrieval problem — it's three. The pipeline **routes each query** to the engine that can answer it correctly:

| Query type | Engine |
| --- | --- |
| 🔎 **Provision / interpret** | Hybrid RAG (dense + sparse) — statute + case-law dual index |
| 🔢 **Rate / HSN lookup** | Text-to-SQL (exact, bitemporal) |
| 🔗 **Multi-hop / cross-ref** | Graph traversal |
| 🧮 **Computation** | Deterministic engine — interest · late fee · ITC reversal · GST-on-amount |
| 💬 **Chitchat / meta** | Direct reply (no retrieval) — greetings, "who are you", thanks |

On top of routing: a **security gate** (prompt-injection scan + PII redaction, on input *and* output),
**bitemporal law** (what was valid *then* vs *now*), **dual-index retrieval** (statute primary +
case-law reference), **HyDE** query expansion, **weighted RRF fusion**, **cross-encoder rerank**,
**small-to-big** expansion, a **CRAG corrective-retrieval loop** (grade → rewrite → re-retrieve),
**§2 definition linking**, a **local NLI faithfulness verifier** (DeBERTa-v3, zero API cost) with
**LLM-verifier + debate escalation** for ambiguous/high-value queries, a **POL gate** (policy +
bitemporal freshness + citation coverage), **confidence-gated abstention**, and **👍/👎 feedback capture**.

Knowledge lives in the vector / graph / SQL stores — **not in the model weights** — so a new
notification goes live on the next query with zero retraining.

---

## 🧱 Open stack

| Layer | Choice |
| --- | --- |
| **LLM** | COEFT gemma-4-31b (primary, when `COEFT_API_KEY` set) → Groq free tier (Llama-3.3-70B / qwen) → OpenRouter `:free` → self-host vLLM. Scorecard: gemma-4-31b 7.18/10 vs qwen3.6-27b 6.47/10 on the 49-question set. |
| **Embeddings** | `BAAI/bge-m3` — dense **+** sparse, multilingual |
| **Reranker** | `BAAI/bge-reranker-v2-m3` — cross-encoder (batched) |
| **NLI verifier** | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` — local, zero API cost; warm-loaded at API startup in daemon thread (model ID overridable via `configs/pipeline.yaml`) |
| **Vector DB** | Qdrant — hybrid, embedded-file or server (INT8 quantization) |
| **Rates DB** | Postgres — bitemporal rate/HSN table (in-memory fallback) |
| **Graph** | Neo4j / Memgraph — cross-reference graph |
| **Cache** | Redis — semantic cache |
| **OCR** | Tesseract — scanned/image-only PDFs (torch-safe) |
| **Eval** | RAGAS + 150-item golden set (`tests/eval/golden.yaml`) · provision recall@k · MRR · nDCG |

> Every external store has a **graceful in-memory fallback**, so the pipeline + tests run offline anywhere.

---

## 🗺️ Pipeline

```mermaid
flowchart TD
    Q(["User query + history"]) --> SEC["🛡️ Security gate<br/>prompt-injection scan + PII redact"]
    SEC --> MT["🔗 Multi-turn condense<br/>follow-up → standalone (no-op if no history)"]
    MT --> U["🧠 Understanding<br/>normalize · acronym/Hinglish expand<br/>classify · sections/rules · as-of date"]
    U --> R{"🧭 Router (+ complexity tier)"}

    R -->|chitchat / meta| CHAT["💬 Direct reply · no retrieval"] --> ANS
    R -->|vague topic| CLR["🙋 Clarify<br/>one question + quick-reply chips"] --> ANS
    R -->|repeat query| C[("⚡ Semantic cache<br/>cosine + route/section/as-of match")] --> ANS
    R -->|rate / HSN| SQL["🔢 Text-to-SQL<br/>bitemporal rate table"] --> GATE
    R -->|computation| COMP["🧮 Deterministic engine<br/>interest §50 · late fee §47<br/>ITC reversal R42 · GST-on-amount"] --> GATE

    R -->|multi-hop / cross-ref| DEEP["🔗 Deep retrieve<br/>decompose → per-sub rerank<br/>named-provision fetch · 2-hop graph"]
    R -->|provision / procedural| STD["📖 Definition inject §2<br/>standard single-pass"]
    DEEP --> CORE
    STD --> CORE

    subgraph CORE["🔎 Shared retrieval core — retrieval/core.py"]
        direction TB
        HYDE["🔮 HyDE augment"] --> HYB["Hybrid dense+sparse · weighted RRF<br/>DUAL INDEX: statute primary + case-law ref"]
        HYB --> RR["🎯 Cross-encoder rerank<br/>section · authority · recency boost"]
        RR --> REFP["⚖️ Reference-preference<br/>soft statute-first (sort key only)"]
        REFP --> S2B["🔭 Small-to-big → parent section"]
        S2B --> DIV["🎲 Diversify · per-provision cap"]
    end

    CORE --> CRAG{"🔄 CRAG grader<br/>rerank · coverage · term overlap"}
    CRAG -->|weak — ≤2 corrective iters| REWRITE["✏️ Rewrite · relax doc-types · HyDE variant"] --> HYB
    CRAG -->|strong| GATE

    GATE{"🚦 Confidence gate"}
    GATE -->|weak / no hits| FALL["🌐 Official-web tier (allowlist)<br/>→ 🏷️ General answer — model knowledge,<br/>clearly labelled, no fabricated citations"]
    FALL -->|LLM unavailable| AB["🛑 Honest abstain (last resort)"]
    FALL --> ANS
    GATE -->|ok| GEN["✍️ Generate<br/>grounded LLM + citations"]

    GEN --> INS{"sources don't<br/>cover question?"}
    INS -->|yes — after 1 widened retry| FALL
    INS -->|no| VFY["🔬 Verify<br/>high-conf → local NLI (DeBERTa-v3)<br/>else LLM grounding verifier"]
    VFY -->|fail / ambiguous / high-value| DEB["⚔️ Debate<br/>Llama defender · Qwen opponent · Llama judge"] --> VFY
    VFY -->|ok| CITE["📎 Citation resolver"]
    CITE --> POL{"📅 POL gate<br/>policy · bitemporal freshness · citation coverage"}
    POL -->|stale / not-in-force → block| AB
    POL -->|ok / warn-note| OUT["🧹 Output scan · redact leaked PII"]
    OUT --> ANS["📜 Answer + citations<br/>confidence + route badge + as-of<br/>disclaimer + audit JSONL"]
    AB --> ANS
```

> **Default path shown.** Off-by-default tiers (ColBERT late-interaction, rerank calibration,
> true MMR, the hierarchical controller) are eval-gated — see the **Retrieval tuning**
> section below. Named-provision fetch is ON (gap-only). Contextual retrieval is an
> ingest-time flag (`CONTEXTUAL=1`, see Quick start).

<details>
<summary><b>Text version</b></summary>

```
QUERY → SECURITY GATE (injection scan + PII redact) → MULTI-TURN CONDENSE
      → UNDERSTANDING (normalize · acronym/Hinglish expand · classify · sections/rules · as-of)
      → ROUTER (+complexity tier) ─┬─ chitchat   → DIRECT REPLY (no retrieval)
                ├─ vague topic → CLARIFY (one question + chips)
                ├─ cached      → SEMANTIC CACHE (cosine + route/section/as-of match)
                ├─ rate/HSN    → TEXT-TO-SQL (bitemporal) ─────────────┐
                ├─ computation → DETERMINISTIC ENGINE (§50/§47/R42/GST-on-amt) ─┤
                ├─ provision/procedural → DEFINITION INJECT → ┐         │
                └─ multi-hop  → DECOMPOSE + 2-HOP GRAPH ──────┤         │
                  RETRIEVAL CORE: HyDE → HYBRID (dual-index   │         │
                    statute + case-law, weighted RRF) → RERANK│         │
                    → REFERENCE-PREFERENCE (soft statute-first)         │
                    → SMALL-TO-BIG → DIVERSIFY                │         │
                  → CRAG grade ─┬─ strong ────────────────────┤         │
                                └─ weak → REWRITE/relax/HyDE (≤2) → re-retrieve
      → CONFIDENCE GATE ◄─────────────────────────────────────────────┘
          gate fail → OFFICIAL-WEB TIER (allowlist) → LABELLED GENERAL ANSWER
                      (model knowledge, "General information" banner, no fabricated
                       citations; hard abstain ONLY when even the LLM is unavailable)
      → GENERATE (grounded LLM + citations)
      → INSUFFICIENT-CONTEXT CHECK (sources don't cover → widened retry → web → labelled general)
      → VERIFY (high-conf → local NLI DeBERTa-v3 · else LLM verifier) → [DEBATE escalation]
      → CITATION RESOLVER → POL GATE (policy · bitemporal freshness · citation coverage)
      → OUTPUT SCAN (redact leaked PII) → ANSWER + citations + confidence + route badge + audit JSONL
```

</details>

### 🏷️ Answer regimes — the reader always knows the source

Every answer comes from exactly one of three regimes, and the answer *says which*:

| Regime | When | What the user sees |
|--------|------|--------------------|
| **Grounded** (default) | retrieval passes the confidence gate | statute-cited answer, `[n]` markers resolved to real provisions, NLI-verified; **never** blended with model memory |
| **Official web** | corpus miss on a fact/recency query | answer quoting a fetched page from an allowlisted official domain (cbic-gst.gov.in, gst.gov.in, …), source URL shown |
| **General** | corpus + web both miss | plain model-knowledge answer — provenance is carried by METADATA (`route="general"` UI badge + disclaimer field), never by banner text or ⚠ blocks; zero fabricated citations |

A hard abstain only happens when even the general tier can't answer (LLM down). Computation
(§50 interest, §47 late fee, Rule 42 reversal) and rate/HSN queries never reach an LLM at
all — they're answered by deterministic engines and are exact by construction.

**Hybrid questions** (law + arithmetic in one ask, e.g. *"can I claim ITC on a car, and how
much interest on ₹2,00,000 paid 45 days late?"*) use BOTH engines: the calculator answers
the numeric half exactly, retrieval answers the legal half (the calc clause is stripped
from the retrieval query — it measurably dilutes the reranker), and generation receives the
computed figures as an authoritative `[COMPUTED]` context block it must use verbatim —
the model never re-derives arithmetic (measured failure: ₹4,438.36 became "Rs 3,000").

---

## 🚀 Quick start

```bash
# 1 ─ infra (qdrant · postgres · neo4j · redis) — optional, falls back to in-memory
make up

# 2 ─ python env (.venv) + editable install
make install

# 3 ─ init stores
make init

# 4 ─ ingest docs
#     • Qdrant SERVER up (make up): ingest + API share it — run anytime.
#     • Embedded fallback (no Docker): single-writer — stop `make serve` first.
make ingest

# 5 ─ run API + docs
make serve                 # http://localhost:8000/docs

# 6 ─ check which backends are live (server vs in-memory fallback)
curl -s localhost:8000/health | python -m json.tool

# 7 ─ one-shot query
.venv/bin/python scripts/demo_query.py "your question here"

# 8 ─ response-quality smoke battery (run after ANY pipeline change)
.venv/bin/python scripts/smoke_queries.py        # 7 live queries, one per route
```

**Server (A100) full ingest — one command** (statute/PDFs → primary index, then
case-law → reference index; see `instruction.md` for the Slurm runbook):

```bash
FRESH=1 CONTEXTUAL=1 bash scripts/ingest_all.sh   # CONTEXTUAL=1 = contextual retrieval:
                                                  # an LLM-written summary line is prepended
                                                  # to each chunk's ACTUAL text before
                                                  # embedding (best recall, Anthropic method)
```

> 🔑 Put `GROQ_API_KEY` (and optional `OPENROUTER_API_KEY`) in `.env` — see `.env.example`.
> Without a key the pipeline still runs with deterministic stubs.
> Scanned PDFs need Tesseract: `sudo pacman -S tesseract tesseract-data-eng` (or your distro's equivalent).

---

## 🗄️ Datastores (production stack)

Four backends, each chosen for a different job. **Every one degrades to an in-memory /
embedded fallback** when its server is down — the app never hard-fails on a missing DB;
`/health` shows which path is live.

| Store | Role | Why this store | Down → fallback |
|-------|------|----------------|-----------------|
| **Qdrant** (primary) | dense+sparse vectors (bge-m3 hybrid) — **statute / rules / circulars** | ANN over millions of chunks | embedded file mode (`./qdrant_data`) → in-memory |
| **Qdrant** (reference) | **case-law** secondary index, same vector space | judgments reach the reranker without diluting the statute index; soft statute-first demotion | optional — `QDRANT_PATH_REF` unset → single-index, no-op |
| **Postgres** | rate/HSN facts, **bi-temporal** | exact numbers + audit "what did we know on date Y" (valid-time × transaction-time) | in-memory seed (`data/rates_seed.json`) |
| **Neo4j** | cross-reference graph (`Provision-[:REFERS_TO]->Provision`) | multi-hop "how does §16 interact with Rule 42" traversal | in-memory adjacency, **replayed from Qdrant at API startup** |
| **Redis** | semantic answer cache | repeat-query latency; RediSearch HNSW vector index (linear-scan fallback) | in-memory list |

**Startup order**

```bash
make up            # 1. start all four containers (needs Docker running)
make init          # 2. create collections / schema / indexes (idempotent)
make ingest        # 3. load corpus (shared Qdrant server = ingest while API runs)
make serve         # 4. API
curl localhost:8000/health   # 5. verify: {"backends":{"qdrant":"server","postgres":"connected",...}}
```

Containers are independent — bring up any subset; the rest stay on fallback. After
`make up`, re-ingest once: the Qdrant **server** starts empty (the embedded `./qdrant_data`
is not copied into the container volume).

**Cross-process graph note:** `index_chunk` builds the graph in the *ingest* process. With
Neo4j up it persists and the API reads it directly. With Neo4j down, the API replays the
graph from the vectors at startup (`_bootstrap_graph`) so multi-hop still works.

`/health` reports `{qdrant: server|embedded|memory, postgres: connected|memory,
redis: connected|memory, neo4j: connected|memory}`, plus `graph_provisions` and
`cache_search: redisearch|scan|memory`.

It also reports a **`models`** block exposing real-vs-fallback status:
`{embedder: real|hash, reranker: ready|absent|unprobed, nli: ready|absent|unprobed,
store_backend: server|embedded|memory}`. The embedder + store are reported cheaply;
`GET /health?deep=true` additionally force-loads and probes the reranker and NLI.
This surfaces the **silent hash-fallback** (if `FlagEmbedding`/torch are absent the
embedder returns deterministic md5 vectors and retrieval is meaningless — `embedder:
hash` makes that visible instead of hidden behind a "healthy" status). Set
`REQUIRE_REAL_MODELS=true` to make the API **refuse to boot degraded** — startup
raises if any model is in fallback or the store is in-memory. Default off, so
offline tests + demos are unaffected.

---

## ⚖️ Dual-index retrieval (statute + case-law)

GST answers cite **bare law** first, but case-law is a useful *reference* layer. Rather than
dump ~17k judgments into the statute index (and drown precise section lookups), case-law lives
in a **separate Qdrant index** on the same bge-m3 vector space:

- **Primary** (`QDRANT_PATH`, `./qdrant_data`) — Acts · Rules · Notifications · Circulars (~3.3k chunks).
- **Reference** (`QDRANT_PATH_REF`, `./qdrant_data_cases`) — case-law headnotes.

At query time `hybrid_retrieve` searches **both** and merges the pools at **equal RRF weight**, so
case candidates reach the cross-encoder. Statute priority is then applied as a *soft post-rerank
demotion* (`retrieval.reference_weight`, default `0.85`) — **on the sort key only**, so a case-only
query keeps its true relevance score for the confidence gate (it isn't pushed under the abstain
threshold just because its best hit is a case). Config:

```yaml
retrieval:
  reference_enabled: true     # query the secondary index when QDRANT_PATH_REF is set
  reference_weight: 0.85      # statute-first ordering bias (<1.0); 1.0 = no preference
```

**Headnote-only chunking** keeps the case index small. A full judgment (procedural history,
arguments, …) chunks into dozens of passages; for a *reference* corpus only the headnote / HELD
matters. `chunking.cases_summary_only` skips everything but whitelisted headings → **~1 chunk per
case** (13× smaller, far faster CPU search):

```yaml
chunking:
  cases_summary_only: true
  cases_keep_headings: []     # [] = headnote only; e.g. ["HELD"] also keeps the HELD section
```

Re-ingest the case corpus into its own index with a resumable, disk-backed run:

```bash
QDRANT_PATH=$PWD/qdrant_data_cases GST_DATA_DIR=$PWD/data_cases \
  bash scripts/reingest_cases.sh          # FRESH=1 to wipe and rebuild
```

---

## 💬 Web UI

A **lightweight** chat frontend (React + Vite + Tailwind v4 + lucide icons — no heavy UI deps)
lives in `frontend/`. It talks to the same FastAPI backend — no extra service.

```bash
make web-install           # one-time: cd frontend && npm install

make serve                 # terminal 1 — backend  (:8000)
make web-dev               # terminal 2 — Vite dev  (:5173, proxies API)

make app                   # production: build static + serve from one process (:8000)
```

**Features:** auto-routes each question · route badge · confidence ring · resolved citations with
source links · **AI-cleaned "View section"** panel (LLM tidies OCR-garbled provisions on demand) ·
abstention / debate / grounding-verifier flags · multi-chat sidebar · 👍/👎 feedback.

**Generation UX:**
- **Animated thinking trail** — while the backend processes, a live `ActivityTrail` streams real pipeline events ("Identified §16", "Found 6 passages", "Verifying…") with step-in / shimmer / pulse-ring CSS animations; trail vanishes and the full answer appears at once when done (no partial token drip)
- **Type while busy** — composer textarea stays editable; send is blocked until generation completes; placeholder shows "Type your next question…"
- **Stop button** — replaces Send while generating; aborts the stream via `AbortController`, drops the in-progress draft cleanly (whole answer or nothing), frees the composer for a new query immediately

---

## 🌐 Public demo + login gate

`scripts/serve_demo.sh` is a one-command launcher for a shared GPU/compute node: it copies the
indexes into `/dev/shm`, starts uvicorn, waits until `/health` is green, then runs a
**Cloudflare named tunnel** in the foreground (uvicorn + tunnel co-located on one node, so no
502 from a node mismatch).

A built-in **login gate** keeps the public URL from burning compute. It is **off by default**
(local dev unchanged) and turns **on automatically when `APP_PASSWORD` is set**:

```bash
export APP_USERNAME=admin APP_PASSWORD='your-pass'   # gate ON when APP_PASSWORD is set
export APP_SECRET='long-random-string'               # cookie-signing secret (auto-generated if unset)
bash scripts/serve_demo.sh
```

- Unauthenticated API calls → `401`; unauthenticated `/` → login page.
- Open paths: `/login`, `/logout`, `/health`, `/favicon.ico`, `/assets`.
- Session cookie (no `max_age`) — closing the browser forces re-login.
- Creds live in **env vars only**, never in the repo. Constant-time compare (`hmac.compare_digest`).

---

## 🌳 Project layout

```
rag-chatbot/
├── gst_rag/                     # ── core package ──
│   ├── config.py · schema.py    # settings + bitemporal metadata / chunk models
│   ├── health.py               # model/store realness report + opt-in fail-loud guard
│   ├── pipeline.py              # wires the whole query path
│   ├── ingestion/
│   │   ├── crawler.py           # walk local / remote sources
│   │   ├── parser.py            # PDF text extract + per-page quality gate
│   │   ├── ocr.py               # Tesseract OCR for scanned pages (parallel, cached)
│   │   ├── layout.py            # font/bold heading detection (layout-aware)
│   │   ├── metadata_extractor.py# title · section · notification · bitemporal dates
│   │   ├── change_detector.py   # new/changed-doc detection
│   │   └── pipeline.py          # ingest orchestration
│   ├── chunking/
│   │   ├── legal_splitter.py    # section/rule-aware hierarchy splitter
│   │   ├── tokenize.py          # real bge-m3 token budgeting
│   │   ├── semantic.py          # embedding cosine-drop splitting
│   │   ├── contextual.py        # Anthropic-style 1-line context prepend
│   │   └── markers.py           # shared heading sentinels
│   ├── embeddings/embedder.py   # bge-m3 (dense + sparse)
│   ├── vectorstore/qdrant_store.py
│   ├── query/
│   │   ├── understanding.py     # normalize · classify · acronym/Hinglish expand
│   │   ├── condense.py          # multi-turn follow-up → standalone query
│   │   ├── security.py          # SEC gate: prompt-injection scan + PII redaction
│   │   ├── router.py            # route → provision/rate/multi-hop/computation/chitchat
│   │   ├── chitchat.py          # direct reply for greetings / meta / thanks (no retrieval)
│   │   ├── decompose.py         # multi-hop sub-query planner
│   │   ├── complexity.py        # complexity gate → escalate only genuinely-complex queries
│   │   ├── controller.py        # hierarchical Self-Ask controller (bounded loop)
│   │   ├── budget.py            # per-query step/retry budget (bounds the controller)
│   │   └── definitions.py       # §2 term extraction + lookup (6.B)
│   ├── compute/                 # deterministic GST calculators (interest/late-fee/reversal)
│   │   ├── engine.py            # pure formulae: §50 interest · §47 late fee · Rule 42 · GST-on-amount
│   │   └── route.py             # detect calc intent + extract operands (abstain if unsure)
│   ├── verify/
│   │   └── pol.py               # POL gate: policy + bitemporal freshness + citation coverage
│   ├── retrieval/
│   │   ├── core.py             # shared retrieval core: retrieve(…, deep) + dual-index statute-first
│   │   ├── hybrid.py            # dense + sparse + weighted RRF · merges primary + reference index
│   │   ├── reranker.py          # cross-encoder + section-aware boost (batched)
│   │   ├── colbert.py           # ColBERT late-interaction MaxSim tier (on-the-fly)
│   │   ├── calibration.py       # logistic calibration of rerank logits → [0,1]
│   │   ├── grader.py            # CRAG quality grader: strong|weak (6.A)
│   │   └── small_to_big.py     # expand hit → parent section
│   ├── rates/                   # bitemporal Postgres + text-to-SQL
│   ├── graph/graph_store.py     # cross-reference graph (Neo4j)
│   ├── llm/
│   │   ├── client.py           # Groq → OpenRouter → stub, 429 backoff
│   │   ├── generate.py · prompts.py
│   │   ├── nli.py              # local DeBERTa-v3 NLI faithfulness verifier (4.4)
│   │   ├── verifier.py · confidence.py · debate.py
│   │   └── section_render.py    # LLM-clean a cited section for display
│   ├── ingestion/
│   │   ├── pipeline.py          # orchestration: parse → chunk → embed → upsert
│   │   ├── rate_tables.py       # pdfplumber HSN/rate schedule extraction (6.C)
│   │   └── dedup.py             # per-doc + cross-doc dedup with vector probe
│   ├── citations/resolver.py    # [n] marker → clean citation label
│   ├── cache/semantic_cache.py
│   └── api/main.py              # FastAPI service (also serves frontend/dist)
│
├── frontend/                    # ── React + Vite + Tailwind v4 chat UI ──
│   └── src/
│       ├── components/          # Sidebar · Home · Composer · AnswerCard
│       │   │                    #   Thinking · ActivityTrail · DocumentViewer
│       │   └── ui/badge.tsx     # the one kept primitive
│       ├── lib/                 # api.ts · chats.ts · utils.ts
│       └── App.tsx · main.tsx
│
├── configs/      models.yaml · pipeline.yaml
├── data/         raw/ (source PDFs · cases_md/ case-law, git-ignored) · rates_seed.json
├── scripts/      ingest · init_db · eval · demo_query · remove_doc
│                 reingest_cases.sh (case-law → ref index) · serve_demo.sh (tunnel + login gate)
│                 diag_caselaw.py (case-law retrieval diagnostic)
├── tests/
│   ├── eval/golden.yaml         # 150-item GST golden set (125 tests pass offline (Cycle 2))
│   └── test_*.py                # grader · cache · graph · RRF · NLI · pipeline
├── docker/       docker-compose.yml · Dockerfile
└── Makefile
```

---

## 📚 Research foundations

Each stage maps to a peer-reviewed paper — not ad-hoc engineering.

| Stage | Paper | Link |
| --- | --- | --- |
| Knowledge in stores, not weights | RAG for Knowledge-Intensive NLP — Lewis et al., NeurIPS 2020 | [2005.11401](https://arxiv.org/abs/2005.11401) |
| Query expansion / zero-shot dense | HyDE — Gao et al., ACL 2023 | [2212.10496](https://arxiv.org/abs/2212.10496) |
| Multi-hop graph reasoning | GraphRAG — Edge et al., Microsoft 2024 | [2404.16130](https://arxiv.org/abs/2404.16130) |
| Confidence gate + verifier + abstain | Self-RAG — Asai et al., ICLR 2024 | [2310.11511](https://arxiv.org/abs/2310.11511) |
| Eval + feedback loop | RAGAS — Es et al., EACL 2024 | [2309.15217](https://arxiv.org/abs/2309.15217) |

`idea → retrieve/HyDE → multi-hop graph → trust/abstain → eval loop.`
Router + text-to-SQL are deterministic engineering choices (no paper needed).

---

## 🔄 Updating the law (no retrain)

```
new notification → crawler detects → parse → metadata + bitemporal dates
   → legal chunk → embed (new chunks only) → upsert Qdrant
   → supersede edges in graph + rate rows in Postgres → live next query
```

The old version is flagged `is_active=false` and **kept** — so "as of date X" queries still answer correctly.

To enable contextual retrieval (Anthropic method — prepends a 1-line LLM context to each chunk before embedding for better recall), set `chunking.contextual_retrieval: true` in `configs/pipeline.yaml` (or `CONTEXTUAL_RETRIEVAL=true`) and re-ingest with a live LLM key; context is cached at `data/.context_cache.json` so 429 retries are free.

---

## 🔬 Eval harness

```bash
# Basic run (all 150 items):
.venv/bin/python scripts/eval.py

# Free-tier recommended: pace queries to avoid self-inflicted 429s:
.venv/bin/python scripts/eval.py --pace 2

# Force a baseline even from a degraded run (use sparingly):
.venv/bin/python scripts/eval.py --force-baseline

# Abort (exit 3) if the retrieval substrate is degraded (hash embedder / empty store):
.venv/bin/python scripts/eval.py --require-real
```

**Preflight** — printed before any query runs. It reports the truth of the retrieval
substrate so a meaningless run can't masquerade as a real one:

```
[eval] preflight:
        embedder       = real
        reranker       = ready
        nli            = ready
        store_backend  = embedded
        indexed_chunks = 3302
```

A `hash` embedder or `indexed_chunks = 0` makes `retrieval_hit@k` meaningless (random
vectors / nothing indexed) — the preflight flags it loudly, the report records it, and
`--require-real` turns it into a non-zero exit so CI can't pass on garbage. This guards
the failure mode where every query MISSes at `hit@k = 0` yet the verdict reads "healthy".

**Run health** — printed after every run:

```
=== RUN HEALTH ===
stub_rate       0.000  (0/150)
judge_attempts  150 / returned 148  →  failure_rate 0.013
verdict: healthy
```

If `judge_failure_rate > 0.20` or `stub_rate > 0.10`, the harness **refuses to write the baseline** and exits with code 2. Re-run when the LLM tier is healthy, or pass `--force-baseline` to override (warning still printed). On a regression check (not baseline-setting), it prints a warning but does not block.

The 150-item eval is owner-triggered — stop the API first (embedded Qdrant is single-writer), then run with `--pace 2`.

---

## 📥 Resumable ingest (100k readiness)

```bash
# Normal ingest (resumes from .ingest_manifest.json):
.venv/bin/python scripts/ingest.py

# Ingest specific path:
.venv/bin/python scripts/ingest.py data/raw/

# Start fresh (ignore prior manifest):
.venv/bin/python scripts/ingest.py --no-resume

# Re-try previously failed docs:
.venv/bin/python scripts/ingest.py --retry-failed
```

Each document is processed in an isolated `try/except` — one malformed PDF costs one document, not the whole run. Progress is written atomically to `data/.ingest_manifest.json` after each doc; a crash at doc 80,000 resumes from 80,001. Failed docs are recorded in `data/ingest_failures.json` for inspection.

---

## ⚙️ API configuration

Single-worker rule: embedded Qdrant is **single-writer**. Run one uvicorn worker (the default). Extra workers each open the embedded store independently; losers fall back to an in-memory store and lose all indexed data. Qdrant server mode lifts this constraint.

`configs/pipeline.yaml` exposes:

```yaml
api:
  max_query_chars: 2000    # queries longer than this are rejected with HTTP 413
  max_history_turns: 24    # histories longer than this are rejected with HTTP 413

trace:
  enabled: false           # per-stage JSONL tracing (gates writing)
  api_enabled: false       # expose GET /trace/{query_id}; off in prod (returns 404)
```

`/trace` returns 404 when `api_enabled` is false — the endpoint is not advertised in production.

---

## 🎛️ Retrieval tuning (advanced — default-off, eval-gated)

These knobs in `configs/pipeline.yaml` are **off by default** and meant to be flipped on
only when an eval run proves a `hit@k` / `provision_recall@k` win. Each is a safe no-op when
disabled or when the real model is absent.

| Knob | What it does | Cost |
|------|--------------|------|
| `chunking.contextual_retrieval` | Anthropic method: a 1-line LLM context prepended to each chunk **before embedding** (big recall win on bare clauses) | 1 small-LLM call/chunk at **ingest** (disk-cached); re-ingest to apply |
| `retrieval.colbert` | **ColBERT late-interaction** rerank tier — re-orders the fusion pool by token-level MaxSim using bge-m3's multi-vectors (already computed in the same forward pass, otherwise discarded), computed **on the fly** for the top candidates (no store change) | per-query compute on `colbert_candidates` (default 20) |
| `verifier.calibrate_rerank` | Maps raw cross-encoder logits to a calibrated `[0,1]` via logistic squashing (`calibrate_temp` / `calibrate_bias`) so the confidence-gate threshold means the same thing across queries; order-preserving | none (pure math) |
| `controller.enabled` · `controller.max_steps` / `max_grounding_retries` | Hierarchical Self-Ask controller (retrieve → reason → retrieve) — escalated to **only** for complexity-gated queries when `controller.enabled`. The budget **bounds** its sub-question + grounding-retry loops so they halt → abstain instead of looping. Ships **dormant**; degrades to deep retrieval without a live LLM | per-query LLM calls when on; none when off |

> ColBERT + calibration leave ranking **identical** when their flags are off — they ship dormant
> until an eval delta justifies enabling them.

**Where the optional tiers sit** (default-off, marked 🆕):

```mermaid
flowchart TD
    BOOT(["API startup"]) --> GUARD{"🔒 enforce_real_models<br/>REQUIRE_REAL_MODELS?"}
    GUARD -->|on + any model degraded| FAIL["🛑 refuse to boot<br/>(prod safety)"]
    GUARD -->|off / all real| LIVE["✅ serve · /health exposes<br/>models: embedder/reranker/nli"]

    Q(["Query"]) --> HYDE["🔮 HyDE augment"]
    HYDE --> HR["🔎 Hybrid retrieve<br/>dense + sparse · weighted RRF"]
    HR --> CB["🆕 ColBERT MaxSim tier<br/>late-interaction · on-the-fly<br/>gate: retrieval.colbert"]
    CB --> RR["🎯 Cross-encoder rerank<br/>section + authority boost"]
    RR --> CAL["🆕 Calibration<br/>logits → 0..1 logistic<br/>gate: verifier.calibrate_rerank"]
    CAL --> S2B["🔭 Small-to-big → parent section"]
    S2B --> GATE{"🚦 Confidence gate<br/>calibrated threshold"}
    GATE -->|weak| AB["🛑 Abstain → human handoff"]
    GATE -->|ok| GEN["✍️ Generate + cite"]

    BUD["QueryBudget<br/>max_steps · max_grounding_retries"] -.bounds the controller (default-off).-> HR

    classDef new fill:#fde68a,stroke:#b45309,color:#000;
    class CB,CAL,BUD new;
```

> The eval harness mirrors this path **LLM-free** and now runs a **preflight** first
> (`embedder/reranker/nli/store/indexed_chunks`) so a degraded substrate can't report a
> false `hit@k`. `--require-real` turns a degraded substrate into a non-zero exit.

---

## 🧪 Testing

```bash
pytest -q                              # full suite (core-only; ML degrades to fallbacks)
python scripts/smoke_queries.py        # live response battery, one query per route
python -m gst_rag.integrity --check    # distribution-integrity gate (LICENSE/NOTICE)
```

Coverage spans ingestion, chunking, retrieval/RRF, routing, graph + SQL retrieval, the
deterministic calculators, hybrid calc+context, the citation resolver, bitemporal rate
retrieval + document extraction, the web/orchestration tier, the API, integrity/version
metadata, and regression guards (e.g. `test_no_model_knowledge`, `test_compute_hybrid`,
`test_rates_extraction`, `test_query_log`).

**Query log** — every answered query is logged (question, full answer, route, confidence,
and the exact documents cited) to `data/query_log/<date>.jsonl` for quality review:

```bash
python scripts/show_query_log.py --full        # review recent Q/A + citations
python scripts/show_query_log.py --csv > log.csv
```

Disable with `GST_QUERY_LOG=off` or `logging.query_log: false`.

**Internet fallback** — on a corpus miss for any substantive question, the pipeline searches
**official GST domains only** (CBIC / GST portal / PIB), fetches the top result (HTML *or*
PDF — circulars are PDFs), and answers from it, clearly labelled, before falling back to
general knowledge. This is what corrects answers the corpus can't ground (e.g. "GST on free
samples" → CBIC Circular 92). Toggle with `orchestration.web_enabled` / `GST_WEB_PROVIDER`.

## 🔁 CI / CD

`.github/workflows/ci.yml` runs on every push/PR (`actions/checkout@v5`,
`setup-python@v6` — Node 24 runtimes):

- **tests** — installs core deps + `pip install -e .` (the editable install is what lets
  the `pytest` console script import the repo-root `gst_rag` package; without it, conftest
  import fails → pytest usage error, exit 4), verifies legal files, runs `pytest`.
- **preflight** — asserts the real-model guard trips when `REQUIRE_REAL_MODELS=true` and
  models are absent (prevents a silent hash-embedder index).
- **eval** — manual (`workflow_dispatch`); needs live models + a built index.

## 🏷️ Authorship & licensing

Author **Jay Pokale** · <https://jaypokale.me> · © Jay Pokale. See `LICENSE` and `NOTICE`.
Version/build/commit are surfaced in the **About page**, the footer, `/health` (`build`
block), startup logs, Docker OCI labels, and the browser console — single source of truth in
`gst_rag/version.py`. A **transparent, documented** startup check verifies `LICENSE`/`NOTICE`
ship with the distribution (`gst_rag/integrity.py`; warn by default, configurable via
`GST_LEGAL_CHECK`). It never disables the app or phones home — see
[`docs/legal-verification.md`](docs/legal-verification.md), which also covers updating the
copyright after a formal ownership transfer.

## 📥 Ingestion

Full guide: [`docs/INGESTION.md`](docs/INGESTION.md). One-command server ingest:

```bash
FRESH=1 CONTEXTUAL=1 bash scripts/ingest_all.sh   # statute → primary index, then cases → reference
```

Rates are **extracted from official notifications at ingest** (not a fixed seed) and cite
their source; `rates_seed.json` is bootstrap-only (`GST_RATES_SEED=off` for pure-document).

## ⚠️ Known limitations

- Free-tier LLM throttling (429) caps burst throughput; debate + always-on verifier are
  off by default for that reason. Self-host on the A100 to lift it.
- Contextual retrieval + case-law index need a manual server ingest (not shipped in git).
- Rate extraction depends on table quality in the source PDF; merged-cell schedules are
  skipped (logged), not guessed.
- The hierarchical controller, ColBERT, MMR, and rerank calibration are built but
  default-off pending an eval that proves each wins on this corpus.

## 🔭 Future work

Provision-version store (point-in-time amendment consolidation), Postgres-backed rate
audit trail, feedback→fine-tune loop, Langfuse tracing, and validating the dormant
retrieval tiers once a self-hosted LLM removes the eval bottleneck.

## ⚠️ Disclaimer

Generated answers are **informational, not legal advice.** Always verify against the primary source.
Low-confidence queries fall back to a clearly-labelled general answer or abstain; they never
fabricate citations.
