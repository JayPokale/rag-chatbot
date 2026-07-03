# Scaling GST RAG beyond the single-node demo

The current deployment is a **single-node demo**: one uvicorn worker, embedded (file-mode)
Qdrant, in-process graph/rate/cache fallbacks, CPU model stages behind a process-global
lock. That is correct and cheap for a demo. This document is the migration path to
horizontal scale — **do not build it until traffic actually demands it** (premature
distribution is its own failure mode).

## The hard constraints today

1. **Embedded Qdrant is single-writer.** Extra workers each open the store independently;
   the losers silently fall back to an in-memory store and serve nothing. This is why the
   app must run with ONE uvicorn worker (see `api/main.py` top comment).
2. **CPU model stages are serialized** by `_PREDICT_LOCK` (cross-encoder) and the NLI
   model — effective concurrency through those stages is ~1.
3. **In-process state**: `/metrics` ring buffer, the rate limiter's per-IP window, and the
   in-memory graph/cache do not survive a restart or aggregate across replicas.

## Migration steps (in order)

### 1. Externalize the vector store
Run Qdrant in server mode (`docker run qdrant/qdrant`), point `QDRANT_URL` at it. This
removes the single-writer constraint and lets N stateless API replicas share one index.
Rebuild the index once against the server.

### 2. Move the model stages behind a sidecar
Put the embedder, cross-encoder reranker, and NLI verifier behind a small dedicated
inference service (one per node, GPU where available). The API replicas become pure
orchestration (I/O-bound) and scale horizontally; the `_PREDICT_LOCK` moves into the
sidecar where a batching queue replaces it.

### 3. Externalize shared state
- **Cache**: Redis (already supported — set `REDIS_URL`).
- **Rate limiter**: replace the in-memory per-IP window (`api/main.py`) with a Redis token
  bucket so the limit is global, not per-replica.
- **Metrics**: export to Prometheus/OpenTelemetry instead of the in-process `/metrics`
  ring buffer; add p99, 429 rate, and per-route LLM cost.
- **Graph**: Neo4j (already supported) so multi-hop traversal is shared, not replayed
  per-process.

### 4. Run N stateless workers behind a load balancer
Once 1–3 are done, the API is stateless: `uvicorn --workers N` or N pods behind an LB.

## Reliability additions that pair with scale
- LLM circuit breaker (done — `llm/client.py`, `LLM_CB_*`).
- Embedder serving guard (done — `api/main.py` `_guard_embedder`, `ALLOW_FAKE_EMBEDDER`).
- Per-request deadline so one slow/throttled LLM call can't pin a worker (TODO: wrap the
  pipeline call in `asyncio.wait_for` once the API path is async).
- Structured JSON logs with `query_id` correlation across replicas (partial — trace has
  `query_id`; wire it into a JSON log handler + response header).
