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
| 🔎 **Provision / interpret** | Hybrid RAG (dense + sparse) |
| 🔢 **Rate / HSN lookup** | Text-to-SQL (exact, bitemporal) |
| 🔗 **Multi-hop / cross-ref** | Graph traversal |

On top of routing: **bitemporal law** (what was valid *then* vs *now*), **small-to-big** retrieval,
**weighted RRF fusion**, **cross-encoder rerank**, a **CRAG corrective-retrieval loop** (grade → rewrite → re-retrieve),
a **local NLI faithfulness verifier** (DeBERTa-v3, zero API cost), **§2 definition linking**,
**confidence-gated abstention**, **debate escalation** for ambiguous/high-value queries, and a **feedback → fine-tune** loop.

Knowledge lives in the vector / graph / SQL stores — **not in the model weights** — so a new
notification goes live on the next query with zero retraining.

---

## 🧱 Open stack

| Layer | Choice |
| --- | --- |
| **LLM** | Llama-3.3-70B — Groq free tier (primary) → OpenRouter `:free` (fallback) → self-host vLLM |
| **Embeddings** | `BAAI/bge-m3` — dense **+** sparse, multilingual |
| **Reranker** | `BAAI/bge-reranker-v2-m3` — cross-encoder (batched) |
| **NLI verifier** | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` — local, zero API cost |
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
    Q(["User query + history"]) --> MT["🔗 Multi-turn condense<br/>resolve follow-up → standalone"]
    MT --> SEC["🛡️ Security gate<br/>prompt-injection scan"]
    SEC --> U["🧠 Understanding<br/>normalize · classify · entities<br/>acronym/Hinglish expand · as-of date"]

    U --> AMBIG{"❓ Ambiguity check"}

    AMBIG -->|fork detected| CLR["🙋 Clarify route<br/>ask ONE question<br/>quick-reply chips"]
    CLR -.answer.-> U

    AMBIG -->|clear| R{"🧭 Router<br/>provision · rate · multi-hop<br/>procedural · computation · cached"}

    R -->|repeat query| C[("⚡ Semantic cache<br/>Redis · cosine + meta-match<br/>route/sections/as-of")]
    C --> ANS

    R -->|rate / HSN| SQL["🔢 Text-to-SQL<br/>bitemporal Postgres<br/>auto-extracted rate tables"]

    R -->|computation| COMP["🧮 Computation engine<br/>interest · late fee · ITC reversal<br/>refund Rule 89(4) · pure functions"]

    R -->|provision / procedural| DEFN["📖 Definition inject<br/>§2 term lookup → append<br/>definition chunks to context"]
    DEFN --> HYDE["🔮 HyDE<br/>hypothetical statutory passage<br/>disk-cached · 70B · throttle-safe"]
    HYDE --> HR["🔎 Hybrid retrieve<br/>weighted RRF<br/>dense + sparse · bge-m3<br/>bitemporal as-of filter"]

    R -->|multi-hop / cross-ref| DECOMP["✂️ Decompose<br/>per-provision sub-queries<br/>deterministic + LLM planner"]
    DECOMP --> HYDE
    DECOMP --> GR["🔗 Graph traversal<br/>named-provision direct fetch<br/>2-hop neighbor expand<br/>per-provision diversity cap"]
    GR --> HR

    HR --> CRAG{"🔄 CRAG grader<br/>rerank score · provision coverage<br/>term overlap"}

    CRAG -->|strong| RR
    CRAG -->|weak — retry| REWRITE["✏️ Query rewrite<br/>decompose differently<br/>filter relax · multi-HyDE"]
    REWRITE --> HR
    CRAG -->|still weak after 2 iters| GATE

    HR --> RR["🎯 Cross-encoder rerank<br/>bge-reranker-v2-m3<br/>section-aware boost<br/>authority + recency boost"]

    RR --> S2B["🔭 Small-to-big<br/>expand hit → parent section"]
    S2B --> RAPTOR["🌲 RAPTOR summary layer<br/>global-intent queries<br/>chapter/section summaries"]
    RAPTOR --> MMR["🎲 MMR diversity<br/>per-provision cap<br/>all routes"]

    MMR --> GATE
    SQL --> GATE
    COMP --> GATE

    GATE{"🚦 Confidence gate"}

    GATE -->|weak| AB["🛑 Abstain → human handoff<br/>route to CA professional"]
    GATE -->|ok| NLI["🔬 NLI verifier<br/>DeBERTa-v3 always-on<br/>local · zero API cost<br/>claim-level entailment"]

    NLI -->|high confidence| GEN
    NLI -->|low confidence| LLMVER["✅ LLM verifier<br/>grounding · temporal<br/>citation resolve · span locate"]

    LLMVER -->|fail / ambiguous| DEB["⚔️ Heterogeneous debate<br/>Llama defender<br/>Qwen opponent · Llama judge"]
    DEB --> LLMVER
    LLMVER -->|pass| GEN

    GEN["✍️ Generate<br/>grounded Llama-3.3-70B<br/>structured + span citations<br/>conflict presenter<br/>point-in-time provenance"]

    GEN --> CITE["📎 Citation resolver<br/>span-level highlights<br/>clause breadcrumbs<br/>conflict / amendment flags"]

    CITE --> ANS["📜 Answer + citations<br/>confidence + route badge<br/>amendment provenance<br/>disclaimer + audit JSONL trace"]

    ANS --> FB["🔁 Feedback loop<br/>👍👎 persist server-side<br/>hard-neg mining → bge-m3 fine-tune<br/>RAGAS gate before swap"]

    FB -.improves retrieval.-> HR
    FB -.improves chunking.-> HR
```

<details>
<summary><b>Text version</b></summary>

```
QUERY → MULTI-TURN CONDENSE → SECURITY GATE
      → UNDERSTANDING (normalize · acronym expand · classify · entities · as-of date)
      → ROUTER ─┬─ provision → DEFINITION INJECT → HyDE → HYBRID RETRIEVE
                │                    → CRAG grade ─┬─ strong → RERANK → small-to-big
                │                                  └─ weak  → REWRITE → re-retrieve
                ├─ rate/HSN  → TEXT-TO-SQL (bitemporal Postgres)
                ├─ multi-hop → DECOMPOSE → GRAPH TRAVERSAL + HYBRID RETRIEVE
                └─ cached    → SEMANTIC CACHE (cosine + meta-match)
      → CONFIDENCE GATE (weak → ABSTAIN / human handoff)
      → NLI VERIFIER (DeBERTa-v3, claim-level entailment, local)
      → LLM VERIFIER → [DEBATE escalation]
      → GENERATE (grounded Llama-3.3-70B, structured + citations)
      → CITATION RESOLVER → ANSWER + citations + confidence + audit JSONL
      → FEEDBACK LOOP → hard-neg mining → embed fine-tune → RAGAS gate
```

</details>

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
| **Qdrant** | dense+sparse vectors (bge-m3 hybrid) | ANN over millions of chunks | embedded file mode (`./qdrant_data`) → in-memory |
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

---

## 🌳 Project layout

```
rag-chatbot/
├── gst_rag/                     # ── core package ──
│   ├── config.py · schema.py    # settings + bitemporal metadata / chunk models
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
│   │   ├── router.py            # route → provision / rate / multi-hop / cached
│   │   ├── decompose.py         # multi-hop sub-query planner
│   │   └── definitions.py       # §2 term extraction + lookup (6.B)
│   ├── retrieval/
│   │   ├── hybrid.py            # dense + sparse + weighted RRF fusion
│   │   ├── reranker.py          # cross-encoder + section-aware boost (batched)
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
│       │   │                    #   Thinking · DocumentViewer
│       │   └── ui/badge.tsx     # the one kept primitive
│       ├── lib/                 # api.ts · chats.ts · utils.ts
│       └── App.tsx · main.tsx
│
├── configs/      models.yaml · pipeline.yaml
├── data/         raw/ (source PDFs) · rates_seed.json
├── scripts/      ingest · init_db · eval · demo_query · remove_doc
├── tests/
│   ├── eval/golden.yaml         # 150-item GST golden set (93 tests pass offline)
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

---

## ⚠️ Disclaimer

Generated answers are **informational, not legal advice.** Always verify against the primary source.
Low-confidence queries abstain and route to human review.
