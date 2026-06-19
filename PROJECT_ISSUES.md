# GST RAG — Master Issues List (2026-06-13)

Consolidated from the full-eval audit, routing audit, latency profiling, and code
review this session. Status: ✅ fixed · 🟡 partial · ⏸ deferred · ❌ open.
Blockers: `[now]` current hardware · `[A100]` GPU/paid LLM · `[Docker]` · `[data]` · `[reingest]`.

---

## Measured scoreboard (trustworthy, HyDE on, 150 items)
- retrieval_hit@k **0.94** — GOOD (retrieval is NOT the problem)
- provision_recall@k **0.79** · provision_mrr **0.69** · route_accuracy **0.83** (was 0.70)
- faithfulness / answer-quality: UNMEASURED (judge 429-throttled) `[A100]`

## A. Correctness / quality
- [x] **Confidence flap (96%↔40%)** — regime now set by `reranked` flag from the pipeline. ✅
- [x] **as_of misparse** on range/comparison queries — `_RANGE_CUE`. ✅
- [x] **Routing greedy rules** (0.70→0.83) — named-section guard + tightened proc/rate/rel hints. ✅
- [🟡] **route_accuracy 0.83, ceiling ~0.85 without LLM router** — remaining 25 misroutes are the multi_hop bucket + out-of-corpus + golden-label debates. ⏸ (see F)
- [🟡] **provision_mrr 0.69** — right provision retrieved but not always rank-1. `[now]` ranking refinement open.
- [❌] **procedural recall 0.20** (n=6) — procedural retrieval weak. `[now]` open.
- [x] **Out-of-corpus verbose non-answer** — scoped abstain via `_looks_insufficient`. ✅
- [x] **Chitchat name hallucination** — prompt forbids it. ✅

## B. Performance
- [x] **CPU rerank/NLI latency** partially cut (18s→9.5s) via candidate/length/sentence caps. 🟡
- [❌] **Full latency fix** (reranker+NLI on GPU) `[A100]` — 6 GB card can't co-host with bge-m3.
- [❌] **429 throttling / faithfulness unmeasured** `[A100]` / paid LLM.

## C. Architecture / v2 (mostly done)
- [x] shared retrieval core · Self-Ask controller (off) · complexity gate · clarify · POL ·
      computation · security in+out · observability `/metrics` · amendment graph. ✅
- [⏸] **Enable + validate controller/ColBERT/calibration/MMR** `[A100]` — built, default-off,
      proven NEUTRAL on this corpus (short clean legal text); value is on harder docs.

## D. Generality / maintainability
- [❌] **GST/India hardcoding** — router keywords, acronyms, computation constants (18%/₹50/
      ₹5000), clarify topics, legal chunker, PII, amendment patterns, HyDE prompt are all
      GST-specific. Content changes = fine (re-ingest); DOMAIN change = rework. `[now]`
      FIX: externalize into `configs/domain.yaml` + `compute/rules.yaml` (domain-pack).

## E. Infra / ops
- [❌] Postgres/Neo4j/Redis down (in-mem fallback) `[Docker]`. Rate table unseeded → rate
      queries abstain `[data]`.
- [ ] Rotate exposed Groq key `[now, user]`.
- [⚠️] Embedded-Qdrant single-writer footgun — a 2nd process silently gets an empty store
      (T1 health + T2 preflight now expose it; the silent fallback itself remains).

## F. Deferred deep work (need design / LLM)
- [⏸] **Concept/LLM-based multi-hop router** — TRIED concept-co-occurrence this session →
      NET WASH (single-provision questions mention 2 concepts, e.g. "late fee for return" =
      penalty+return) → REVERTED. A real fix needs LLM-grade intent classification, not regex.
- [⏸] **RAPTOR summary-first** `[reingest][A100]` · **feedback→retrain** `[A100]`.

## G. Experiments that DIDN'T improve scores (honest negative results)
These were tried + MEASURED this session and did not help — kept dormant / reverted.
The lesson: **this corpus is at retrieval-ceiling (hit@k 0.94); query-time retrieval
tricks don't move it** — short, clean, single-act legal text where the cross-encoder is
already near-perfect.
- ❌ **Concept-based multi-hop detector** → net wash, reverted (deleted concepts.py).
- ❌ **ColBERT tier** → measured neutral (hit@k 0.80→0.80), default-off.
- ❌ **Named-provision guaranteed fetch** → HURT hit@k (0.889→0.833), recall unchanged
      (provisions already retrieved; prepended chapeau chunks displaced the relevant
      sub-clause). Default-off; code kept (may help a larger/worse-recall corpus).
- ❌ **MMR / multi-HyDE** → not separately A/B'd but same ceiling logic; default-off.
WHERE THE REAL HEADROOM IS (not query-time retrieval): faithfulness/answer-quality
`[A100]`, the multi_hop routing bucket `[LLM router]`, and (recall/mrr) **contextual
retrieval** which needs a `[reingest]` — not a query-time tweak.

---

## Recommended next (current-hardware, by value)
1. **Domain-pack externalization (D)** — biggest structural win; makes it general-purpose.
2. **provision_mrr ranking refinement (A)** — exact-provision boost / calibration tune.
3. **procedural retrieval (A)** — investigate the 0.20.
