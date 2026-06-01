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
| LLM       | Llama-3.3-70B-Instruct (vLLM, OpenAI-compatible) |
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
  api/         FastAPI service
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
