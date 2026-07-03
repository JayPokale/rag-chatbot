# plan.md — Fix answer quality + production improvements (GST RAG)

> **For the executing agent (Sonnet):** Work through phases in order. Each task states
> the file, the exact change, and the acceptance check. Do not skip acceptance checks.
> **Rules:** (1) NEVER add Co-Authored-By / "Generated with Claude" / any attribution
> to commits or PRs. (2) Do not commit or push unless the user explicitly asks. (3) Use
> only `pip` inside `.venv` (`source .venv/bin/activate`). (4) Credentials stay in
> `.env` — never hardcode. (5) Run `pytest -q` after every phase; all tests must stay
> green. (6) Case-law index stays disabled locally (`QDRANT_PATH_REF=""`). (7) Match
> the existing code style: heavy explanatory comments stating WHY, config knobs in
> `configs/pipeline.yaml` with inline comments.

---

## 0. Diagnosis (already done — do NOT re-derive, just read this)

Evidence base: `tmp/qa_results.md` (49-question batch run, qwen3.6-27b),
`tmp/model_scorecard.md` (graded vs actual law), full code reading of the pipeline,
retrieval core, API, and LLM client.

**Headline: 26 of 49 questions (53%) were answered from the model's parametric memory
(`route: general`) instead of the ingested documents — even though most of those answers
ARE in the corpus.** The router never produces "general"; it is the *fallback* label
stamped on after the grounded path gives up. Grounded answers average ~7.5/10; fallback
answers produced the worst failures (Q30: fabricated "Non-Resident Tourist Refund
Scheme", 0/10; Q24: denied §74A exists; Q13: wrong description of Rule 14A; Q8: wrong
description of §9(5)).

Two code paths dump a query into the general fallback (`gst_rag/pipeline.py`):

1. **Confidence-gate abstain** (`pipeline.py:466-475`): `score_confidence()`
   (`gst_rag/llm/confidence.py:10`) blends cross-encoder top score + spread + coverage;
   threshold `0.45` (`configs/pipeline.yaml:85`). Conceptual/definitional queries
   ("What is TDS under GST?", "Who is NRTP?", "supply definition") get low absolute
   cross-encoder scores against statute prose → conf 0.15–0.31 → abstain → parametric
   fallback. **But §51 (TDS), §52 (TCS), §27 (NRTP), §34 (credit notes) are all in the
   bare-law corpus.** The query is never anchored to its governing provision, so the
   reranker sees only fuzzy phrase similarity. (Q2 "DRC-01" scored 0.437 — lost the
   grounded answer by 0.013.)
2. **`_looks_insufficient` regex** (`pipeline.py:85-112`, used at `pipeline.py:500-505`):
   when the generator writes "the sources don't cover this", the grounded answer is
   discarded and the SAME parametric fallback fires — even at high retrieval confidence
   (Q1 conf 0.819, Q39 conf 0.782, Q24 conf 0.733 all went `general` this way). One
   generator decline == instant closed-book answer. No retry, no widened context, no
   grounding of the fallback.

**Also: the streaming path is a divergent copy-paste.** `answer_query_stream`
(`pipeline.py:592-814`) — which the React frontend actually uses — has **no
`_looks_insufficient` handling, no POL freshness gate, no output PII scan
(`scan_output`), and no `security`/`pol` fields in its audit record**, all of which the
non-stream path has. `/metrics` only records the non-stream `/query` route
(`api/main.py:231`), so production observability misses the traffic that matters. The
batch eval used the non-stream path, so qa_results *understate* what streaming users see.

Secondary causes:

3. **Concept→provision anchor table is 3 entries** (`gst_rag/query/understanding.py:104-108`
   `_CONCEPT_PROVISION`): ineligible-ITC→17(5) (x2 phrasings) and RCM-ecom→9(5). Everything
   else (TDS, TCS, NRTP, refunds, credit notes, composition, payment, due dates…) has no
   anchor. `retrieval.named_provision_fetch: true` is already ON (`pipeline.yaml:22`), and
   `names_top_provision` floors confidence at 0.7 on an exact named hit — so every concept
   added to this table gets BOTH guaranteed retrieval AND a gate floor. Highest-leverage
   fix in the plan.
4. **Corpus gaps**: CGST §7 (scope of supply) is documented missing
   (`understanding.py:99-103` comment); Rule 14A (added late 2025) postdates the
   `11-04-2025` bare law; rate-amendment notifications absent (Q20 conf 0.0); return
   due-date notifications absent (Q37).
5. **Named-section retrieval imprecision**: "what is u/s74" (Q4) — top context chunk was
   §75; answer described §75's carve-out instead of §74 (5/10). Two mechanisms can cause
   this: (a) `_merge_named_provisions` (`retrieval/core.py:95-125`) is GAP-ONLY — if any
   §74 chunk is already in the pool it adds nothing, and the reranker can still bury it;
   (b) the named fetch resolves through the GRAPH (`graph.chunk_ids_for`), so a missing
   graph node (e.g. lettered sections like 74A if the splitter heading regex
   `chunking/legal_splitter.py:27` didn't match) silently no-ops the guarantee.
6. **Model choice**: scorecard avg — qwen3.6-27b **6.47**/10 vs gemma-4-31b **7.18**/10;
   gemma won 19 head-to-head, qwen won 4; every fabrication came from qwen. `.env`
   currently pins `GST_SINGLE_MODEL=qwen/qwen3.6-27b`.
7. **Dead-end feedback loop**: `/feedback` (`api/main.py:378-384`) writes thumbs-up/down
   to the audit log; nothing anywhere consumes it, despite the docstring promising
   "hard-negative mining + embed fine-tune".

**Uncommitted work warning:** the working tree has an uncommitted blend-mode diff
(`configs/pipeline.yaml`, `llm/generate.py`, `llm/prompts.py`, `llm/verifier.py`,
`pipeline.py`, `tests/test_verifier.py`, ~140 lines). Before starting Phase 1, ask the
user to commit (or explicitly bless building on top of) this diff so there is a clean
baseline. Do not commit it yourself unasked.

---

## Phase 1 — Stop the parametric bleed (P0, answer quality)

### 1.1 Ground the general fallback ("open-book fallback")

**Problem:** `_general_fallback_answer()` (`pipeline.py:134-157`) calls
`general_answer(question)` (`llm/generate.py:60-74`) closed-book. All the worst
hallucinations came from here.
**Change:**
- `gst_rag/llm/generate.py`: give `general_answer()` an optional `hits=None` parameter.
  When hits are provided, include the top 3 retrieved chunks in the prompt under a
  clearly labelled block: *"Possibly-relevant excerpts from the official GST corpus —
  use them if they answer the question; cite nothing you don't see either here or know
  with high certainty. If an excerpt contradicts your memory, trust the excerpt."*
- `gst_rag/llm/prompts.py`: add `GENERAL_GROUNDED_TEMPLATE`; do not weaken
  `SYSTEM_GENERAL`'s no-invented-specifics language.
- `gst_rag/pipeline.py`: thread `hits` into `_general_fallback_answer` /
  `_orchestrated_fallback` at all FOUR fallback sites — non-stream `pipeline.py:471`
  and `:501` (hits in scope), stream `pipeline.py:735` (hits in scope), rate-miss
  `:432`/`:686` (pass `None`).
- `gst_rag/orchestration/orchestrator.py` (`orchestrate_fallback`): accept and forward
  the `hits` kwarg to `general_fn`.
**Acceptance:** unit test proving (a) fallback prompt contains chunk text when hits
given, (b) closed-book behavior unchanged when `hits=None`. Existing tests green.

### 1.2 Retry before surrender on `_looks_insufficient`

**Problem:** one generator decline at `pipeline.py:500` discards a high-confidence
grounded answer permanently.
**Change in `gst_rag/pipeline.py`:** when `_looks_insufficient(text)` fires AND
`confidence >= 0.55` AND more hits exist than were selected, retry `generate_answer`
ONCE with widened context (re-call `_select_context_hits` with cap
`generation.retry_max_blocks: 8`). Only if the retry also looks insufficient, proceed
to the existing fallback. Add `trace(query_id, "insufficient_retry", ...)`. Config keys
`generation.insufficient_retry: true`, `generation.retry_max_blocks: 8` in
`configs/pipeline.yaml`, commented in-file style.
**Acceptance:** unit test with a fake generator that declines once then answers —
pipeline returns the grounded answer, route is NOT `general`.

### 1.3 Expand the concept→provision anchor table (biggest single win)

**Problem:** `_CONCEPT_PROVISION` in `gst_rag/query/understanding.py:104` has 3 entries.
**Change:** extend to cover every general-routed question in `tmp/qa_results.md` whose
answer lives in the corpus. Follow the existing tuple format
`(compiled_regex, section_or_None, rule_or_None)`. Keep patterns tight (multi-word,
anchored) exactly like the existing entries. Required mappings — **verify each provision
exists in BOTH the statute index AND the graph before adding (1.5's check script); do
NOT map to a missing provision** (per the §7 warning at `understanding.py:99`):

| Concept pattern (approximate) | Section | Rule | Fixes Q# |
|---|---|---|---|
| tax deducted at source / \bTDS\b | 51 | 66 | 14, 26, 28 |
| tax collected at source / \bTCS\b | 52 | 67 | 31 |
| non[- ]resident taxable person / \bNRTP\b | 27 | — | 29, 30 |
| credit note \| debit note | 34 | 53 | 46, 48 |
| composition (scheme\|taxpayer\|levy\|composite taxpayer) | 10 | 62 | 5 |
| pay(ment)? .* (tax\|liability) / electronic (cash\|credit) ledger / UPI\|netbanking .* pay | 49 | 87 | 9, 11, 17, 18 |
| refund(s)? (of\|under\|categories\|types) | 54 | 89 | 25, 39 |
| due date(s)? .* return / when .* file .* return | 39 | 61 | 37 |
| \bDRC[- ]?\d* \| demand and recovery form | — | 142 | 2, 41 |
| threshold .* regist / who (must\|needs? to) register | 22 | — | 21, 32 |
| reverse charge (mechanism)? — general (keep the existing ecom-only pattern too) | 9(3) | — | 8 |
| types? of registration | 25 | 9 | 21, 26 |
| annual return late fee / GSTR-9C? late fee | 47 | 80 | 12 |
| interest on (late\|delayed) payment | 50 | — | 10 |

Note the anchor also raises the confidence floor: `names_top_provision`
(`confidence.py:69`) + `named_provision_floor: 0.7` fire when the top hit exactly
matches an anchored provision — this is what rescues the 0.15–0.44 confidence class.
Multi-hop side effect: two anchored concepts in one query now route `multi_hop`
(`router.py:70` counts anchored sections) — acceptable, deep retrieval is a superset.
**Acceptance:** parametrized unit test: for each row, `understand(real_question_text)`
(wordings from `tmp/qa_results.md`) yields the expected section/rule in
`qa.sections`/`qa.rules`. After Phase 2's eval run: `general` route count ≤ 12 (from 26).

### 1.4 Named-section precision (the u/s74→§75 miss)

**Problem:** query names §74; §75 chunk led the context.
**Change in `gst_rag/retrieval/core.py`** (surgical, low-risk):
- After rerank/diversify on the `deep=False` path, if `qa` named sections/rules and NO
  chunk of an exact-named provision survived into the final list, RESERVE one slot:
  fetch via `graph.chunk_ids_for([canon_ref(...)])` and replace the lowest-scored kept
  hit. Do NOT force it to position 0 (a tangential mention must not hijack rank-1);
  presence in context is what matters, and `names_top_provision` handles the gate.
- Fix the silent-graph-dependency: when `graph.chunk_ids_for` returns empty for a
  NAMED provision, log at WARNING (not debug) — "named §X has no graph node; guarantee
  inactive" — so corpus/graph gaps are visible instead of silent.
**Acceptance:** unit test with a stub store/graph: named §74, pool contains only §75 →
final context contains a §74 chunk. WARNING logged when graph lacks the node.

### 1.5 Corpus + graph coverage check, then fill the gaps

**Change:**
- Add `scripts/check_corpus_coverage.py`: for each load-bearing provision (§7, §9, §10,
  §16, §17, §22–25, §27, §31, §34, §39, §47, §49–52, §54, §73, §74, §74A, §75, §122,
  §132; Rules 9, 36, 42, 53, 61, 62, 66, 67, 80, 87, 89, 142) verify BOTH:
  (a) chunks exist in the statute index (query by the section-metadata field — find it
  in `gst_rag/vectorstore/qdrant_store.py`), and (b) `get_graph().chunk_ids_for([canon_ref(...)])`
  is non-empty (the named-fetch guarantee depends on the graph, not the store). Print a
  table; exit 1 on any miss.
- Check the splitter handles lettered sections: `chunking/legal_splitter.py:27` regex
  `(?:Section|Sec\.?)\s+(\d+[A-Z]?)\.` — confirm §74A got its OWN chunk (not folded into
  §74) by inspecting the index. If folded, fix the split and re-ingest that document.
- Re-ingest CGST §7 from the bare-law source (ingestion CLI in `gst_rag/ingestion/`).
  Then add `definition of supply / scope of supply / what is supply → §7` to
  `_CONCEPT_PROVISION` and delete the stale warning comment at `understanding.py:99-103`.
- If Rule 14A / rate notifications / due-date notifications are absent, DO NOT fabricate
  sources — list them in the script output as "user must supply CBIC source documents".
**Acceptance:** `python scripts/check_corpus_coverage.py` exits 0 except for the
user-must-supply list.

### 1.6 Switch the answering model (scorecard-driven)

**Facts:** `gst_rag/llm/client.py:102-110` — when `COEFT_API_KEY` is set, COEFT
gemma-4-31b becomes the SOLE provider and overrides `GST_SINGLE_MODEL`. The 6.47/10 qwen
run happened because COEFT was not configured and `.env` pins
`GST_SINGLE_MODEL=qwen/qwen3.6-27b`.
**Change:** in `.env` (never commit it): set `COEFT_API_KEY` if the user has one active;
otherwise clear `GST_SINGLE_MODEL` back to per-task Groq models, or leave qwen only if
the user prefers. Record the scorecard verdict as a comment in `.env` and in
`client.py`'s docstring. Fix the README model claims (it still advertises Llama-3.3-70B
as the answering model).
**Acceptance:** a smoke query via the client reports the intended model id; README
matches reality.

### 1.7 Specifics-scrubber on parametric answers

**Problem:** closed-book fallbacks (no hits) can invent section numbers (Q30-class).
**Change:** in `_general_fallback_answer` (`pipeline.py:134`), post-process `body`: if
it names `section \d+` / `rule \d+` / `GSTR-\d+` tokens that do NOT appear in the
provided hits (or any tokens, when hits are None), append one warning line:
*"⚠ Section/rule numbers above came from model memory, not the official documents —
verify before relying on them."* Reuse the `_SUPP_FORBIDDEN` regex pattern family from
`llm/generate.py:80`.
**Acceptance:** unit test: body containing "Section 999" with no hits → warning
appended; body with no specifics → untouched.

### 1.8 Unify the stream / non-stream pipeline tail (root-cause fix)

**Problem:** `answer_query` and `answer_query_stream` are ~200 duplicated lines that
have already drifted: the stream path (what the frontend uses) lacks
`_looks_insufficient` fallback, the POL gate, `scan_output` PII redaction, and
security/pol audit fields (compare `pipeline.py:497-575` vs `:773-812`).
**Change:** extract ONE shared post-generation function, e.g.
`_finalize(text, ctx, hits, qa, route_name, confidence, query, query_id) -> Answer | FallbackSignal`,
containing: insufficient-check (+1.2 retry), verify, debate, citations, verifier note,
POL gate, supplement, output scan, audit fields. `answer_query` calls it directly;
`answer_query_stream` calls it after token accumulation and emits the corrected final
answer (the streamed draft stays live/unverified — that's already the documented
contract; the `final` event simply becomes as safe as the non-stream answer). Preserve
every existing event type and ordering.
**Acceptance:** (a) a parity test: monkeypatch stages, run both paths on the same fake
inputs, assert identical final Answer fields (text, citations, pol handling, redaction);
(b) a stream test asserting the `final` answer for an insufficient-generation now routes
to fallback exactly like non-stream; (c) all existing stream tests green.

---

## Phase 2 — Measure it (eval harness; no more vibes)

### 2.1 Golden batch eval as a script

**Change:** promote `tmp/_batch_qa.py` into `scripts/eval_batch.py`:
- Input: `evals/questions.jsonl` — create from the 49 questions in `tmp/qa_results.md`,
  each `{"q": ..., "expect_route": "provision|...|any", "expect_sections": [...],
  "note": ...}` using `tmp/model_scorecard.md` for expected sections (e.g. Q14 → §51).
- Output: markdown + JSON summary with: route distribution, grounded-rate
  (non-`general`, non-abstain %), citation presence %, mean confidence,
  expected-section hit rate (expected section among cited/context chunks), and
  **per-stage latency p50/p95** aggregated from the trace files (answers currently run
  12–25s; we need to know which stage owns it before optimizing).
- **Thresholds (fail the run):** `general` ≤ 25% (goal ≤ 15%), grounded-rate ≥ 65%,
  expected-section hit ≥ 70% where expectations exist.
**Acceptance:** `python scripts/eval_batch.py` runs end-to-end; before/after table saved
to `docs/eval-baseline.md`.

### 2.2 Wire into CI (there is currently NO CI)

**Change:** add `.github/workflows/ci.yml`: (a) `pytest -q` on light requirements
(tests tolerate absent ML deps); (b) invoke the existing embedder preflight guard
(`gst_rag/health.py` / `REQUIRE_REAL_MODELS` path) so the hash-fallback-embedder
incident can never silently recur; (c) eval job `workflow_dispatch`-only (needs models
+ index). Also: generate a **pinned lockfile** (`pip-compile` or `uv pip compile` →
`requirements.lock`) — current `requirements.txt` is all `>=` floors, so today's green
CI proves nothing about tomorrow's install.
**Acceptance:** workflow file passes actionlint (or `gh workflow view`); fresh-venv
install from the lockfile + `pytest -q` green locally.

### 2.3 Close the feedback loop + stream metrics

**Change:**
- `scripts/mine_feedback.py`: parse audit JSONL for `/feedback` records
  (`api/main.py:378-384` writes them; nothing reads them today); convert thumbs-down
  into new `evals/questions.jsonl` candidates (dedup by normalized query) and a
  hard-negatives file for future reranker tuning. Print a summary.
- `api/main.py`: wrap `/query/stream` with the same `obs.record(...)` the non-stream
  route has (`main.py:231`) — record on the `final` event (route, total ms, abstained,
  stub). `/metrics` currently cannot see the endpoint real users hit.
**Acceptance:** unit test for the stream `record` call; mining script runs against a
synthetic audit file.

---

## Phase 3 — OKF knowledge layer (Google's Open Knowledge Format, June 2026)

Google released **OKF v0.1** (2026-06-12): a vendor-neutral spec for agent-consumable
knowledge — a directory of markdown files, one concept per file, YAML frontmatter, only
`type:` mandatory (optional: `title`, `description`, `resource`, `tags`, `timestamp`
ISO-8601), relative markdown links between concepts form the graph, optional `index.md`
per directory for progressive disclosure, optional `log.md` for change history. Spec +
reference tools: `github.com/GoogleCloudPlatform/knowledge-catalog`.

Why it fits: the pipeline's weakest queries are definitional/conceptual ("what is TDS",
"types of refunds") where raw statute chunks score poorly on the cross-encoder. A
curated concept layer fixes that AND doubles as human/agent documentation.

### 3.1 Generate an OKF bundle from the corpus

**Change:** new `scripts/build_okf.py` producing `knowledge/` at repo root:

```
knowledge/
├── index.md
├── sections/        # one file per CGST section in the index
│   ├── index.md
│   └── section-17-5.md ...
├── rules/           # per CGST rule
├── forms/           # GSTR-1, GSTR-3B, DRC-01, REG-01... (seed from _MULTI_TOKEN_ABBREV glosses)
└── concepts/        # ITC, RCM, TDS, TCS, NRTP, composition... (seed from ABBREV + _CONCEPT_PROVISION)
```

Frontmatter example:

```yaml
---
type: CGST Section
title: "Section 17(5) — Blocked credits"
description: Purchases on which input tax credit cannot be claimed.
tags: [itc, blocked-credit]
timestamp: 2026-07-02T00:00:00Z
---
```

Body: 3–6 sentence plain-language summary generated ONCE via the LLM client **from the
section's own chunks** (grounded generation, not memory), then markdown links to
related concepts (`[ITC](/concepts/itc.md)`, `[Section 16](/sections/section-16.md)`).
Concept files carry a `governing:` link list to their sections — making the bundle the
source of truth that `_CONCEPT_PROVISION` can later be GENERATED from (single source,
no drift).
**Acceptance:** bundle builds; every file has valid frontmatter with `type:`; a small
link-checker in the same script reports zero broken links; spot-check 5 files against
statute chunks.

### 3.2 Retrieve from the OKF layer for definitional queries

**Change:** ingest `knowledge/**/*.md` into the statute index as
`document_type: "okf_concept"` (whole-file chunks; they're small). Hybrid retrieval will
surface them naturally — they're written in the same register as user questions, so the
cross-encoder finally has something it scores high (this directly raises the gate pass
rate on the Q7/Q14/Q30 class). Citations for OKF chunks must render as
"Knowledge note — <title>" plus the linked section, never as statute text. Answer
generation must prefer statute chunks for specifics; OKF chunks are framing.
**Acceptance:** re-run 2.1 eval: mean confidence on the ~10 definitional questions
rises; `general` count drops further; no regression on provision questions.

---

## Phase 4 — Production hardening backlog (from the 8-dimension audit; AFTER quality)

Ordered; each independent:

1. **Rate limiting + request deadline** (`gst_rag/api/main.py`): token bucket per IP;
   per-request timeout so one throttled LLM call can't pin a threadpool worker.
   Refuse to start in non-dev with the shipped default `APP_SECRET`
   ("gst-demo-change-this-secret", `main.py:411`).
2. **LLM circuit breaker** (`llm/client.py`): consecutive-429/5xx counter per provider;
   open state fails fast down the fallback chain instead of burning retry sleeps
   (`LLM_MAX_RETRIES`/`LLM_RETRY_CAP` already exist — the breaker wraps them).
3. **Hash-embedder serving guard**: `health.enforce_real_models` exists but is opt-in
   (`REQUIRE_REAL_MODELS`, `main.py:44-45`). Make the API return 503 on retrieval routes
   whenever the embedder is the hash fallback unless `ALLOW_FAKE_EMBEDDER=true` (dev).
   Silent garbage retrieval was the historical P0 — a demo that lies is worse than one
   that's down.
4. **Structured logs + correlation**: emit JSON lines with `query_id` (trace already has
   it); return `X-Query-Id` response header; include `query_id` in audit records.
5. **PII in audit**: audit logs the RAW `query` (`pipeline.py:581`) even though
   `scan_input` produced `clean_query` — log the sanitized text instead.
6. **CORS + auth hygiene**: `allow_origins=["*"]` (`main.py:26-31`) next to cookie auth —
   restrict origins via env in production launches; keep dev permissive.
7. **FastAPI lifespan migration**: three deprecated `@app.on_event("startup")` hooks
   (`main.py:36,97,132`) → single lifespan context; removes deprecation warnings and
   makes startup ordering explicit (store → graph → NLI warm).
8. **Multi-worker readiness (document, don't build)**: `docs/scaling.md` — Qdrant server
   mode instead of embedded, reranker/NLI behind a small inference sidecar, N stateless
   uvicorn workers. Building it now is over-engineering for a single-node demo.
9. **Dead code**: the batched multi-hop reranker NameError found in the audit — locate in
   `gst_rag/retrieval/` (grep `rerank_batched` callers/definition), fix or delete.
   Default-off config tiers that Phase 2's eval never exercises: list them for the user;
   delete only with sign-off.

---

## Phase 5 — Deliberately NOT doing (guardrails against over-engineering)

Do not build these unless the user asks or the eval proves the need. They are listed so
you don't "improve" your way into them:

- Turning ON the Self-Ask controller, ColBERT, MMR, HyDE, or calibration flags — all
  default-off pending an eval win; Phase 2 gives you the eval to test ONE at a time.
- LLM-based query decomposition for the provision route (the deep path already
  decomposes; simple questions don't need it).
- Embedder fine-tuning on feedback data (collect first via 2.3; tune much later).
- Neo4j / Postgres / Redis production deployments — in-memory fallbacks are correct for
  the current single-node scale.
- Multilingual (Hindi/Hinglish) eval set — real need, separate effort; note it in
  README's roadmap only.
- Rewriting the frontend or the login gate.

---

## Execution order & verification loop

1. **1.3 + 1.5** (anchors + corpus/graph coverage) — pure recall wins, no behavior risk.
2. **2.1** immediately after — capture the improved baseline (and latency attribution).
3. **1.1, 1.2, 1.7** (fallback surgery) — re-run eval after each.
4. **1.8** (tail unification) — then re-run BOTH eval and full pytest; this touches the
   most code, do it with the eval safety net in place.
5. **1.4, 1.6**.
6. **2.2, 2.3** (CI, lockfile, feedback mining, stream metrics).
7. **Phase 3** (OKF).
8. **Phase 4** items 1–7 (8–9 need user sign-off).

After EVERY phase: `pytest -q` green + `python scripts/eval_batch.py` non-regressing.
Target end state on the 49-question set: `general` ≤ 15%, grounded ≥ 75%,
expected-section hit ≥ 80%, zero fabricated provisions, stream/non-stream parity
test green.
