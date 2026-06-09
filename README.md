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

| Query type | Example | Engine |
| --- | --- | --- |
| 🔎 **Provision / interpret** | *"ITC treatment for motor vehicles"* | Hybrid RAG (dense + sparse) |
| 🔢 **Rate / HSN lookup** | *"GST rate on cement HSN 2523"* | Text-to-SQL (exact, bitemporal) |
| 🔗 **Multi-hop / cross-ref** | *"ITC on a 7-seater car for staff transport"* | Graph traversal |

On top of routing: **bitemporal law** (what was valid *then* vs *now*), **small-to-big** retrieval,
**cross-encoder rerank**, an **always-on faithfulness verifier**, **confidence-gated abstention**,
**debate escalation** for ambiguous/high-value queries, and a **feedback → fine-tune** loop.

Knowledge lives in the vector / graph / SQL stores — **not in the model weights** — so a new
notification goes live on the next query with zero retraining.

---

## 🧱 Open stack

| Layer | Choice |
| --- | --- |
| **LLM** | Llama-3.3-70B — Groq free tier (primary) → OpenRouter `:free` (fallback) → self-host vLLM |
| **Embeddings** | `BAAI/bge-m3` — dense **+** sparse, multilingual |
| **Reranker** | `BAAI/bge-reranker-v2-m3` — cross-encoder |
| **Vector DB** | Qdrant — hybrid, embedded-file or server |
| **Rates DB** | Postgres — bitemporal rate/HSN table (in-memory fallback) |
| **Graph** | Neo4j / Memgraph — cross-reference graph |
| **Cache** | Redis — semantic cache |
| **OCR** | Tesseract — scanned/image-only PDFs (torch-safe) |
| **Eval** | RAGAS + golden set |

> Every external store has a **graceful in-memory fallback**, so the pipeline + tests run offline anywhere.

---

## 🗺️ Pipeline

```mermaid
flowchart TD
    Q([User query]) --> U[🧠 Understanding<br/>normalize · classify · entities<br/>decompose · HyDE]
    U --> R{🧭 Router}

    R -->|provision / interpret| HR[🔎 Hybrid retrieve<br/>dense + sparse · bge-m3]
    R -->|rate / HSN| SQL[🔢 Text-to-SQL<br/>bitemporal Postgres]
    R -->|multi-hop / cross-ref| G[🔗 Graph traversal<br/>Neo4j + vector entry]
    R -->|repeat query| C[(⚡ Semantic cache<br/>Redis)]

    HR --> RR[🎯 Cross-encoder rerank<br/>bge-reranker-v2-m3]
    RR --> S2B[🔭 Small-to-big<br/>expand to parent section]

    S2B --> GATE
    SQL --> GATE
    G --> GATE
    C --> ANS

    GATE{🚦 Confidence gate} -->|weak| AB[🛑 Abstain → human handoff]
    GATE -->|ok| GEN[✍️ Generate<br/>grounded Llama-3.3-70B<br/>structured + citations]

    GEN --> VER{✅ Verifier<br/>grounding · temporal<br/>citation resolve}
    VER -->|fail / ambiguous| DEB[⚔️ Multi-agent debate]
    DEB --> VER
    VER -->|pass| ANS[📜 Answer + citations<br/>+ confidence + disclaimer<br/>+ audit log]

    ANS --> FB[🔁 Feedback loop<br/>hard-neg mining → fine-tune → RAGAS gate]
    FB -.improves.-> HR
```

<details>
<summary><b>Text version</b></summary>

```
QUERY → UNDERSTANDING (normalize · classify · entities · decompose · HyDE)
      → ROUTER ─┬─ provision → HYBRID RETRIEVE → RERANK → small-to-big
                ├─ rate/HSN  → TEXT-TO-SQL (bitemporal Postgres)
                ├─ multi-hop → GRAPH TRAVERSAL (+vector entry)
                └─ cached    → SEMANTIC CACHE
      → CONFIDENCE GATE (weak → ABSTAIN / human handoff)
      → GENERATE (grounded Llama-3.3-70B, structured + citations)
      → VERIFIER (grounding + temporal + citation resolve)
      → [DEBATE escalation]
      → ANSWER + CITATIONS + CONFIDENCE + disclaimer + audit log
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
.venv/bin/python scripts/demo_query.py "GST treatment of ITC for motor vehicles?"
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
│   ├── query/                   # understanding · router · decompose
│   ├── retrieval/
│   │   ├── hybrid.py            # dense + sparse + RRF fusion
│   │   ├── reranker.py          # cross-encoder + section-aware boost
│   │   └── small_to_big.py     # expand hit → parent section
│   ├── rates/                   # bitemporal Postgres + text-to-SQL
│   ├── graph/graph_store.py     # cross-reference graph (Neo4j)
│   ├── llm/
│   │   ├── client.py           # Groq → OpenRouter → stub, 429 backoff
│   │   ├── generate.py · prompts.py
│   │   ├── verifier.py · confidence.py · debate.py
│   │   └── section_render.py    # LLM-clean a cited section for display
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
├── eval/         golden_set.yaml · ragas_eval.py
├── scripts/      ingest · init_db · demo_query · remove_doc
├── tests/        pytest suite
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
