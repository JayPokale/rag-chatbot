# Production RAG Improvement — Implementation & Before/After Report

Companion to `docs/analysis_report.md` (root causes). Status: in progress — eval numbers
appended as runs complete.

---

## Phase 3 — Retrieval (implemented)

| Change | File | Effect |
|---|---|---|
| Subsection graph fallback | `retrieval/core.py` (`_graph_ids_for`, `_prefer_subsection`) | `§9(5)`/`§34(2)`-style queries now reach their base-section node and the exact sub-clause chunk is preferred — the named-provision guarantee was silently dead for every subsection query |
| Same fallback on deep path + seeds | `retrieval/core.py` | multi_hop named fetch + graph expansion work for subsection refs |
| Concept anchors extended | `query/understanding.py` | supply→§7 (re-enabled; corpus has it), time-of-supply→§12/13, e-commerce→§52, GSTR-3B→§39+R61, annual return→§44+R80, DRC-01/02/07/08→R142, summary assessment→§64, scrutiny→§61, ARN→§25+R8 |
| Rerank depth 12→24, top-n 6→8 | `configs/pipeline.yaml` | accuracy > latency per the production brief; gold chunks at fused rank 13–24 now reach the cross-encoder |

## Phase 4 — Citation accuracy (implemented)

- **Marker renumbering** (`citations/resolver.py::resolve_and_renumber`): pruned or
  model-invented `[n]` markers are stripped from the answer text and survivors renumbered
  sequentially — the citation list and the visible markers can no longer disagree
  (the "[5] cited, 3 sources listed" class).
- **No fabricated fallback citation**: an answer with no markers only gets the top source
  attached when it actually shares ≥`citation_min_shared` content words with the answer
  (kills the "what is GST → DRC-03 apartment-rates instruction" class).
- Existing citation-overlap pruning, NLI sentence-level verification, and the POL
  citation-coverage warn are retained; POL now correctly flags the (rare) citation-less
  answer instead of the resolver inventing one.

## Phase 5 — Hallucination elimination (implemented)

- `general_fallback.enabled: false` **and** the code default flipped to false — the
  model-memory answer tier is dead unless explicitly re-enabled. The banned
  "ℹ️ General information" banner can no longer be produced on any live path.
- `generation.blend_mode: false`, `generation.general_supplement: false` — no
  model-knowledge prose woven into or appended to grounded answers.
- `SYSTEM_GROUNDED` extended: forbids "based on my knowledge / general knowledge /
  as an AI" framing so answers read as document lookups, which they are.
- Unanswerable → honest abstain: *"The requested information is not present in the
  indexed document collection…"* (config `confidence.abstain_message` + the
  insufficient-context abstain in `pipeline.py`).
- Cache quality floor: below-gate / general / web answers are never cached
  (the bad "what is GST" answer was being replayed verbatim from cache).
- Official-domain web tier retained (default on, fact-seeking queries only): it quotes a
  fetched CBIC/GST-portal page with URL + retrieval date — attributed external evidence,
  not model memory.
- Guard tests: `tests/test_no_model_knowledge.py`.

## Phase 6 — Ingestion (implemented; re-ingest in progress)

- Amendment-marker-tolerant heading anchors in `chunking/legal_splitter.py`
  (`15Section 51.`, `7[Section 74A.`, `51[Rule 80.`, `Rule 62. 19[Form…`), with the
  footnote-quote form (`"Rule 61. …`, the *repealed* text) deliberately excluded.
- Regression sentinel: `tests/test_chunker.py::test_amendment_marker_headings_detected`
  including an end-to-end no-drift assertion (Rule 80 body must not land under Rule 78).
- Server-side ingest path for new documents: `scripts/server_ingest.sh` (RAM-built,
  incremental, home-disk-safe) + instruction.md section.

## Phase 7 — Embedding evaluation (analysis)

**Recommendation: keep `BAAI/bge-m3`.** Reasoning:

1. The pipeline consumes all three of bge-m3's outputs — dense, sparse (lexical weights
   for exact section/form tokens), and multi-vectors (the ColBERT tier) — from one
   forward pass. Alternatives splinter this: `e5-mistral-7b`/`NV-Embed-v2` are dense-only
   (the sparse leg, which carries exact-ID retrieval like "DRC-01", would need a separate
   BM25 service); voyage-law-2 / Cohere embed-v4 are API-only, violating the
   open-weight/no-external-dependency constraint.
2. With the substrate healthy, measured `retrieval_hit@k` was already 0.85→1.0 on named
   provisions — the misses documented in the eval reports were traced to ingestion
   anchoring (RC-1) and routing/fallback policy (RC-2/3), not embedding quality.
3. The cheap, eval-gated upgrade path is already built in: `retrieval.colbert: true`
   re-ranks the fused pool by token-level MaxSim using bge-m3's own multi-vectors —
   zero new models, zero re-ingest. Flip it if the post-reingest eval shows residual
   paraphrase misses.

## Phase 8 — Reranking (implemented / tuned)

- `bge-reranker-v2-m3` retained (SOTA open cross-encoder for this size class).
- Depth: `rerank_candidates` 12→24; `rerank_top_n` 6→8 (recall first, then precision —
  the context selector still trims generation input to the best 5 blocks).
- Section-aware boost already pins exact `§N(sub)` matches above the pool; the
  subsection fallback (Phase 3) now feeds it the right candidates.
- `authority_boost` (act > rule > notification > circular) left off pending an A/B run.

## Phase 9 — Verification layer (verified present, gaps closed)

Answer-time chain now: insufficient-context detection → single widened retry →
NLI (DeBERTa-v3) or LLM grounding verifier (sentence-level) → optional debate →
citation resolve + renumber + overlap-prune → POL gate (citation coverage, bitemporal
freshness, amendment provenance) → PII output scan. The gap closed in this pass:
unverifiable citations now disappear *consistently* (text markers + list together), and
"sources don't cover it" declines become honest corpus-absence abstains instead of
model-memory answers.

## Phase 10 — Evaluation

- Baseline (pre-fix, from `eval-out/`): `retrieval_hit@6 = 0.85`, `citation_precision
  = 0.61`, `must_cite_recall = 0.71` (24-item run, 20260608); 68-question batch showed
  12 model-memory answers, systematic Rule-58/78 mislabels, 7 unindexed provisions.
- Post-fix runs: appended below as they complete.

## Additional root causes found during fix verification

- **RC-9 Multi-Act key collision** — the compendium holds CGST/IGST/UTGST/Compensation
  Acts back-to-back; un-namespaced keys made "time of supply" boost IGST §12 and
  "supply definition" boost Compensation §7. Fixed: Act-part detection in the splitter,
  Act-prefixed provision keys (CGST = default), Act-gated reranker boost.
- **RC-10 TOC-dedup cross-Act deletion** — longest-body dedup keyed by bare header let
  IGST §12 silently delete CGST §12 at ingest (and likely erased CGST §7). Fixed:
  dedup key is `(act_part, header)`.

Both fixes are ingest-time: they take effect on the next FRESH re-ingest (server, A100).

### Results (post-fix, old index — code-only effect)

Local smoke (RERANK_DEVICE=cuda, pre-reingest index):

| Query | Before (68-Q batch) | After (code fixes only) |
|---|---|---|
| what is section 34(2) | route `general`, conf 0.25, LLM memory | §34 chunk rank 1, grounded |
| what is section 9(5) | route `general`, LLM memory | §9 chunk in top-3, grounded |
| what is section 64 | cited Rule 99 | still misses (§64 body not in old index — needs re-ingest) |

## Response-quality pass (index-independent, 2026-07-03 evening)

- **Reserved-chunk eviction bug**: graph-fetched hits carry `score=0.0`, so the exact
  named chunk `_ensure_named_present` reserves was immediately dropped by the context
  trimmer's relevance floor (`context_min_rel × top`). The reservation now inherits the
  replaced hit's score and actually reaches generation.
- **Definitional chapeau fetch**: "what is / explain §N" now pulls the provision's
  opening chunk into the rerank pool even when a marginal sub-clause of the same section
  is already present (the "u/s 74 → appellate clause" class). Gap-only behaviour is
  unchanged for non-definitional queries.
- **Insufficient-context retry, upgraded**: the widened retry now injects the FULL
  named-provision chunk set (subsection-preferred, up to 12/section) — and the stream
  path got the same retry + the honest corpus-absence abstain (previously, with the
  fallback dead, a "sources don't cover this" draft would have shipped as the final).
- **Web tier non-answer suppression**: a fetched official page whose summary says "the
  source does not contain/answer…" now returns None and falls through to the honest
  abstain — verified live: "Rule 14A of CGST Rules" → *"not present in the indexed
  document collection"* instead of a banner-wrapped nothing.
- **"what is GST" anchor** → §9 (charging section), so the flagship demo question
  grounds instead of abstaining (fully effective after re-ingest de-pollutes `s9`).
- Prompt: definitional answers must lead with the provision's main rule, not a marginal
  sub-clause.

Live spot-checks (old index, Groq throttled): grounded §74/§9(5) answers with correct
single-source citations and no model-knowledge framing; Rule 14A → honest abstain.
Content completeness for drifted/collided provisions (§73 time limits, §9(5) e-commerce
text) remains gated on the A100 re-ingest — the code path is ready.

### Results (post-reingest) — RUN ON THE SERVER

After `FRESH=1 bash scripts/server_ingest.sh` on the A100 node:

1. Coverage (printed by the script): §51, §74A, R61, R62, R80, R142 must flip to OK;
   Rule 14A stays MISS (genuinely absent from the 2025-04 PDF edition — the honest
   "not in the indexed documents" answer is correct for it).
2. Retrieval eval (no LLM needed):
   `HF_HOME=/dev/shm/hf_cache RERANK_DEVICE=cuda python scripts/_eval_retrieval_only.py`
   — compare `retrieval_hit@6` against the 0.85 baseline.
3. Full eval (LLM required):
   `python scripts/eval.py --pace 1` — compare citation_precision (baseline 0.61) and
   must_cite_recall (baseline 0.71); expect abstain_correctness to hold ≥0.95.
