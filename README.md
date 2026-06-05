# GST RAG Chatbot (v2)

Production-grade Retrieval-Augmented Generation system for Indian GST.
Answers questions over GST Acts, Rules, Notifications, Circulars, FAQs, Judgments —
**no model retraining when law changes** (knowledge lives in the vector/graph/SQL stores, not weights).

**100% open-source models.** No closed APIs.

## Why this is not a toy RAG

GST is not one retrieval problem. It's three. The pipeline routes by query type:

| Query type            | Example                                   | Engine                  |
| --------------------- | ----------------------------------------- | ----------------------- |
| Provision / interpret | "ITC treatment for motor vehicles"        | Hybrid RAG (BM25+dense) |
| Rate / HSN lookup     | "GST rate on cement HSN 2523"             | Text-to-SQL (exact)     |
| Multi-hop / cross-ref | "ITC on 7-seater car for staff transport" | Graph traversal         |

Plus: bitemporal law (what was valid _then_ vs _now_), small-to-big retrieval,
cross-encoder rerank, always-on faithfulness verifier, confidence-gated abstention,
debate escalation for ambiguous/high-value queries, and a feedback→fine-tune loop.

## Open-source stack

| Component | Choice                                           |
| --------- | ------------------------------------------------ |
| LLM       | Llama-3.3-70B-Instruct:free (vLLM, OpenAI-compatible) |
| Embedding | BAAI/bge-m3 (dense + sparse, multilingual)       |
| Reranker  | BAAI/bge-reranker-v2-m3 (cross-encoder)          |
| Vector DB | Qdrant (hybrid)                                  |
| Rates DB  | Postgres (bitemporal rate/HSN table)             |
| Graph     | Neo4j / Memgraph (cross-reference graph)         |
| Cache     | Redis (semantic cache)                           |
| Serving   | vLLM / TGI                                       |
| Eval      | RAGAS + DeepEval                                 |

## Architecture

```
QUERY → UNDERSTANDING (normalize·classify·entities·decompose·HyDE)
      → ROUTER ─┬─ provision → HYBRID RETRIEVE → RERANK → small-to-big
                ├─ rate/HSN  → TEXT-TO-SQL (bitemporal Postgres)
                ├─ multi-hop → GRAPH TRAVERSAL (+vector entry)
                └─ cached    → SEMANTIC CACHE
      → CONFIDENCE GATE (weak → ABSTAIN / human handoff)
      → GENERATE (grounded Llama-3.3-70B, structured + citations)
      → VERIFIER (NLI entailment + temporal + citation resolve)
      → [DEBATE escalation 5%]
      → ANSWER + CITATIONS + CONFIDENCE + disclaimer + audit log
      → FEEDBACK LOOP → hard-neg mining → embed fine-tune → RAGAS gate
```

### Pipeline diagram

```mermaid
flowchart TD
    Q[User query] --> U[Understanding<br/>normalize · classify · entities<br/>decompose · HyDE]
    U --> R{Router}

    R -->|provision / interpret| HR[Hybrid retrieve<br/>BM25 + dense bge-m3]
    R -->|rate / HSN| SQL[Text-to-SQL<br/>bitemporal Postgres]
    R -->|multi-hop / cross-ref| G[Graph traversal<br/>Neo4j + vector entry]
    R -->|repeat query| C[Semantic cache<br/>Redis]

    HR --> RR[Cross-encoder rerank<br/>bge-reranker-v2-m3]
    RR --> S2B[Small-to-big<br/>expand to parent chunk]

    S2B --> GATE
    SQL --> GATE
    G --> GATE
    C --> ANS

    GATE{Confidence gate} -->|weak| AB[Abstain → human handoff]
    GATE -->|ok| GEN[Generate<br/>grounded Llama-3.3-70B<br/>structured + citations]

    GEN --> VER{Verifier<br/>NLI entailment · temporal<br/>citation resolve}
    VER -->|fail / ambiguous 5%| DEB[Multi-agent debate]
    DEB --> VER
    VER -->|pass| ANS[Answer + citations<br/>+ confidence + disclaimer<br/>+ audit log]

    ANS --> FB[Feedback loop<br/>hard-neg mining → embed fine-tune → RAGAS gate]
    FB -.improves.-> HR
```

## Research foundations

Architecture is not ad-hoc — each stage maps to a peer-reviewed paper.

| Pipeline stage | Paper | URL |
| -------------- | ----- | --- |
| **Core idea** — knowledge in stores not weights (no retrain on law change) | RAG for Knowledge-Intensive NLP Tasks — Lewis et al., NeurIPS 2020 | https://arxiv.org/abs/2005.11401 |
| **Understand + retrieve** — HyDE query expansion, zero-shot dense | Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE) — Gao et al., ACL 2023 | https://arxiv.org/abs/2212.10496 |
| **Multi-hop + graph traversal** — cross-reference reasoning | From Local to Global: A GraphRAG Approach — Edge et al., Microsoft 2024 | https://arxiv.org/abs/2404.16130 |
| **Confidence gate + verifier + abstain** — self-critique | Self-RAG: Retrieve, Generate, Critique — Asai et al., ICLR 2024 | https://arxiv.org/abs/2310.11511 |
| **Eval + feedback loop** — faithfulness scoring | RAGAS: Automated Evaluation of RAG — Es et al., EACL 2024 | https://arxiv.org/abs/2309.15217 |

Path: idea [1] → retrieve/HyDE [2] → multi-hop graph [3] → trust/abstain [4] → eval loop [5].
Router + text-to-SQL = engineering choices, deterministic, no paper needed.

## Quick start

```bash
# 1. infra (qdrant, postgres, neo4j, redis)
make up

# 2. python env
make install

# 3. init stores
make init

# 4. ingest sample docs
make ingest

# 5. run API
make serve            # http://localhost:8000/docs

# 6. one-shot query
python scripts/demo_query.py "What is the GST treatment of ITC for motor vehicles?"
```

## Web UI

A modern chat frontend (React + Vite + Tailwind v4 + **shadcn/ui** + **magicui**) lives in
`frontend/`. It talks to the same FastAPI backend — no extra service.

```bash
# one-time
make web-install            # cd frontend && npm install

# dev (hot reload, Vite on :5173, proxies /query·/health·/feedback to :8000)
make serve                  # terminal 1 — backend
make web-dev                # terminal 2 — http://localhost:5173

# production (build static, served by FastAPI from one process)
make app                    # web-build + serve -> http://localhost:8000
```

Features: auto-routes each question (provision / rate / multi-hop), shows the route badge,
a confidence ring, resolved citations with source links, abstention/debate flags, the
grounding-verifier warning when the answer can't be fully grounded, and 👍/👎 feedback
(posts to `/feedback`). Animated UI via magicui (`BorderBeam`, `ShimmerButton`, `Particles`,
`AnimatedShinyText`).

LLM/embeddings reach a local OpenAI-compatible endpoint (vLLM). Without it the
pipeline degrades gracefully (deterministic stubs) so structure + tests run anywhere.
Set endpoints in `.env` (see `.env.example`).

## Layout

```
gst_rag/
  config.py schema.py            # bitemporal metadata + chunk models
  ingestion/   crawl·parse·metadata·rate-table·change-detect
  chunking/    legal hierarchy-aware splitter
  embeddings/  bge-m3 (dense+sparse)
  vectorstore/ qdrant hybrid
  query/       understanding · router · decompose
  retrieval/   hybrid · reranker · small-to-big
  rates/       bitemporal Postgres + text-to-SQL
  graph/       cross-reference graph (Neo4j)
  llm/         client · prompts · generate · verifier · confidence · debate
  citations/   marker → metadata resolver
  cache/       semantic cache (redis)
  pipeline.py  wires the whole query path
  api/         FastAPI service (also serves frontend/dist)
frontend/  React + Vite + Tailwind + shadcn/ui + magicui chat UI
  src/components/ui        shadcn primitives (button · input · badge)
  src/components/magicui    animated bits (border-beam · shimmer-button · particles)
  src/components/chat       AnswerCard · TypingDots
  src/lib/api.ts            typed client mirroring schema.py
eval/  golden set + RAGAS
scripts/  ingest · init · demo
tests/
docker/  docker-compose · Dockerfile
```

## Updating law (no retrain)

New notification published → crawler detects → parse → metadata + bitemporal dates →
legal chunk → embed (new chunks only) → upsert Qdrant + supersede edges in graph +
rate rows in Postgres → live on next query. Old version flagged `is_active=false`,
kept for "as of date" queries.

## Disclaimer

Generated answers are informational, **not legal advice**. Always cite primary source.
Low-confidence queries abstain and route to human review.
