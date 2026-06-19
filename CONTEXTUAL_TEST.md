# Contextual Retrieval — Re-ingest A/B Test (non-destructive)

Contextual retrieval is WIRED + PROVEN (ingestion/pipeline.py:51 calls `contextualize()`
before embedding; smoke-tested — the LLM prepends a situating line to each chunk, e.g.
"This chunk belongs to … Rule 31, exemptions on casino activities. (i) purchase of…").

This is the ONE untested recall lever — it changes the INDEX, not query-time ranking, so
it can only be evaluated by re-indexing. Procedure below keeps your current index intact.

## Baseline (current index, no context) — already measured
retrieval_hit@k **0.94** · provision_recall@k **0.79** · provision_mrr **0.69**

## Steps (run from repo root; STOP the API first — single-writer store)

```bash
# 1. Re-ingest into a SEPARATE index with contextual ON (does NOT touch ./qdrant_data).
#    Needs GROQ_API_KEY. ~3302 chunks = ~3302 small-LLM calls; disk-cached at
#    data/.context_cache.json so a 429-interrupted run resumes cheaply.
CONTEXTUAL_RETRIEVAL=true QDRANT_PATH=./qdrant_data_ctx \
  .venv/bin/python scripts/ingest.py --no-resume

# 2. Eval AGAINST the contextual index (retrieval metrics are LLM-free):
QDRANT_PATH=./qdrant_data_ctx \
  .venv/bin/python scripts/eval.py --no-judge --require-real --pace 2

# 3. Compare hit@k / provision_recall@k / provision_mrr vs the baseline above.

# 4a. SHIP if better: set `chunking.contextual_retrieval: true` in configs/pipeline.yaml,
#     then re-ingest the MAIN index (CONTEXTUAL_RETRIEVAL=true scripts/ingest.py --no-resume),
#     restart the API. (The context cache makes this second pass fast.)
# 4b. DISCARD if not: rm -rf ./qdrant_data_ctx   (current index untouched).
```

## ⚠️ RESULT (2026-06-13): free-tier reingest FAILED — needs a paid/healthy LLM
Attempted the reingest. Outcome: **not feasible on the free tier.**
- Groq throttled the small model after ~**18 calls** (429), and `contextualize()` then
  abandoned the rest of the document (it `break`s on the first stub) → only 18/2127
  chunks of the statute got context. The resulting index would be ~99% un-contextualised
  → an invalid A/B. Killed + removed `./qdrant_data_ctx` (main index untouched).
- Also surfaced a REAL BUG (now fixed): the OpenRouter **small** fallback model
  `meta-llama/llama-3.1-8b-instruct:free` 404s (removed) → the whole small-model fallback
  chain was dead. Repointed to the working `llama-3.3-70b-instruct:free` in client.py.
- CONCLUSION: contextual retrieval needs ~3302 reliable small-LLM calls; the free tier
  serves ~18 before throttling. It is therefore effectively **[A100/paid-LLM]-blocked**,
  not current-hardware. Re-attempt on a paid Groq tier or a self-hosted small model
  (then it's ~minutes). The wiring + cache + procedure are all ready for that moment.

## Honest cost / caveat
- **~3302 small-LLM calls** for the first contextual pass. On the **free tier** that's
  hours of 429-throttled calls — but it is **resumable** (ingest manifest) and **cached**
  (re-runs are free). Practical overnight; instant on a healthy/paid LLM.
- Contextual retrieval is the **only** retrieval idea NOT yet disproved on this corpus —
  ColBERT/MMR/named-fetch/concept-router all measured neutral-or-negative (this corpus is
  at query-time retrieval ceiling, hit@k 0.94). Contextual changes the *index*, so it's
  the real shot at lifting recall/mrr.
- If recall/mrr don't move, that's the signal the corpus is genuinely at ceiling and the
  remaining headroom is faithfulness/answer-quality (needs a healthy LLM, not retrieval).
