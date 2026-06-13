# GST RAG — v2 Architecture TODO

Tracks the gap between the current build and the README "Target architecture (v2)".
Status: ✅ done · 🟡 built-but-off · 🟠 partial · ❌ missing · 🚧 in progress

Legend for blockers: `[now]` = current hardware/code · `[A100]` = needs GPU/paid LLM ·
`[reingest]` = needs a corpus re-ingest · `[data]` = needs external data.

---

## Implementing this pass (deterministic, current hardware)

- [x] **Ambiguity → Clarify** (❌→✅) — `query/clarify.py` `detect_ambiguity()`; bare
      topic → ONE clarifying question + quick-reply chips (`Answer.clarify_options`),
      wired in answer_query + _stream. Conservative (first-turn, <=3-word broad topic).
- [x] **Output scan** (🟠→✅) — `query/security.py` `scan_output()`; redacts PII leaked
      into the answer + flags echoed injection. Applied before the final Answer.
- [x] **Observability / SLO metrics** (🟠→✅) — `obs.py` (per-route counts, abstain/stub
      rates, latency p50/p95) + `GET /metrics`; recorded in /query.
- [x] **Amendment graph** (❌→✅) — `graph/amendments.py` `extract_amendments()` extractor
      + `GraphStore._index_amendments()`/`amendments_for()` (records amends/supersedes
      from chunk text during index AND the startup replay, so it populates from the
      EXISTING corpus — NO reingest) + POL surfaces amendment-provenance warnings on
      as-of queries (`verify/pol.py` `_amendment_notes`). Tests: test_amendments.py.
      (Value scales with how many amendment notifications are in the corpus.)

## Deferred — needs a healthy LLM tier / A100

- [ ] **Validate + enable Self-Ask controller** (🟡) `[A100]` — spike vs decompose on
      hard multi-hop items; flip `controller.enabled` on evidence.
- [ ] **Validate + enable ColBERT tier** (🟡) `[A100]` — eval hit@k/recall with the tier
      on (provision subset); flip `retrieval.colbert` on a win.
- [ ] **Validate + enable calibration** (🟡) `[A100]` — tune `calibrate_bias`/threshold on
      eval; flip `verifier.calibrate_rerank` on.
- [x] **Fix eval `_retrieve_diag` bypass** — now routes through `core.retrieve` (incl.
      ColBERT + diversify, and deep path for multi_hop), so flipping `retrieval.colbert`
      changes the eval. The gate is now trustworthy. (`scripts/eval.py`)
- [ ] **Run LLM-free retrieval eval** `[now, needs store free]` — baseline vs colbert-on
      hit@k/recall via the fixed diag. READY; needs the API stopped (single-writer store).
- [ ] **Full 150-item eval on a healthy tier** `[A100]` — establish a real baseline.

## Deferred — heavier / needs ingest changes or data

- [ ] **RAPTOR summary-first retrieve** (❌) `[reingest]`+`[A100]` — ingest-time recursive
      summary layer for global-intent queries; needs LLM summaries at ingest.
- [x] **True MMR** (🟠→✅ code) — `core.mmr_select()` (relevance×diversity via bge-m3
      vectors); gated `retrieval.mmr` (default off, `mmr_lambda` 0.5). Eval to enable.
- [x] **Multi-HyDE** (🟠→✅ code) — `hyde.hyde_passages()` + `retrieval.hyde_variants`
      (default 1 = classic; >1 adds temperature variants). Default off; throttle-bound.
- [ ] **Rate table data** (🟠) `[data]`+`[Docker]` — seed Postgres rate/HSN + historical
      rate notifications so rate + rate-history queries can answer.
- [ ] **Feedback → hard-neg mining → retrain** (🟠) `[A100]` — persist hard negatives,
      fine-tune bge-m3, RAGAS gate before swap. `/feedback` logging exists.

## Hardware / ops (not code)

- [x] **Partial latency cut** `[now]` — `rerank_candidates` 20→12, `RERANK_MAX_LENGTH`
      default 256→200, `verifier.nli_max_sentences` 12→8 (configurable). Cuts CPU rerank
      + NLI verify substantially (measure once the store is free / API stopped).
- [ ] **Reranker + NLI on GPU** `[A100]` — the full 18s rerank / 88s NLI fix; needs
      >6 GB VRAM. Current 6 GB card only partially cut (above).
- [ ] **Rotate exposed Groq API key** `[now]` (was pasted in plaintext earlier).
- [ ] **Bring up Docker DBs** `[Docker]` — Postgres/Neo4j/Redis (currently in-mem fallback).
