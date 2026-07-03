# Phase 1–2: Architecture Analysis & Root-Cause Report

Date: 2026-07-03 · Benchmark: `tmp/batch_qa_user.md` (68 questions, live pipeline),
`tmp/model_scorecard.md` (49 graded), `eval-out/report-20260608T080628Z` (24-item golden run).

---

## 1. Existing architecture (verified against code, not README)

```
query → security gate → condense → normalize → understand (regex entity extraction:
sections/rules/notifications/HSN + concept→provision anchors + abbrev expansion)
→ route (rule-based: chitchat|computation|rate|multi_hop|procedural|provision)
→ [clarify | cache | rate-SQL | compute-engine]
→ retrieval core (retrieval/core.py):
    hybrid_retrieve (bge-m3 dense+sparse, weighted RRF 0.6/0.4, dual index)
    → named-provision graph fetch (gap-only) → [ColBERT off] → cross-encoder rerank
      (bge-reranker-v2-m3, section-boost via _ref_level) → reference-preference
    → small-to-big parent expansion → diversify → _ensure_named_present
→ CRAG grade→rewrite→re-retrieve (≤2 iters)
→ confidence gate (0.45 threshold; named_provision_floor 0.7)
    → below gate: orchestrated fallback = official-web tier → GENERAL LLM-KNOWLEDGE tier
→ §2 definition inject → context trim (5 blocks) → generate (blend_mode prompt)
→ insufficient-context detector → retry wider → orchestrated fallback (again)
→ NLI/LLM verify → [debate off] → resolve_citations (+prune) → POL gate → output scan
```

Stack: embedded Qdrant (3302 chunks, single 438-page bare-law PDF + ~20 circulars/
instructions), bge-m3, bge-reranker-v2-m3, DeBERTa-v3 NLI, Groq/COEFT LLM, in-memory
graph/rates/cache fallbacks. 163 offline tests.

**Strengths** (keep): hybrid RRF + cross-encoder + section-aware boost is the right
skeleton; named-provision graph fetch; CRAG loop; NLI verifier; bitemporal metadata;
route separation; the eval preflight (hash-embedder guard).

---

## 2. Root causes, ranked by blast radius

### RC-1 — Ingestion anchor loss: amendment-marker headings (CRITICAL, ~40% of failures)

`chunking/legal_splitter.py` heading regexes require clean line-start headings:

```python
_SECTION = re.compile(r"^[ \t*]*(?:Section|Sec\.?)\s+(\d+[A-Z]?)\.\s+[A-Z]", re.M)
_RULE    = re.compile(r"^[ \t*]*Rule\s+(\d+[A-Z]?)\.\s+[A-Z]", re.M)
```

The bare-law PDF prints amended/inserted provisions with footnote markers that defeat both:

| Actual PDF line | Why it's missed |
|---|---|
| `15Section 51. Tax deduction at source.-` | digits fused to "Section" |
| `7[Section 74A. Determination of tax not paid…` | `N[` bracket prefix |
| `51[Rule 80. Annual return .-` | `N[` bracket prefix |
| `17[Rule 61. Form and manner of furnishing of return.-` | `N[` bracket prefix |
| `1[Rule 59. …` / `1[Rule 142. …` | `N[` bracket prefix |
| `Rule 62. 19[Form and manner of submission…` | `N[` marker before the **title** capital |

**Verified consequences** (`scripts/check_corpus_coverage.py` + index probes):

- **Missing nodes entirely**: §51 (TDS), §74A, Rule 61 (GSTR-3B), Rule 62 (composition
  returns), Rule 80 (GSTR-9/9C), Rule 142 (DRC forms). Rule 14A is genuinely absent
  from this PDF edition (post-print insertion) — the only legitimate miss.
- **Content drift** (text glued to the previous detected anchor): Rule 59's outward-
  supplies body indexed under **"Rule 58"** (hence every GSTR-1 answer citing
  "Rule 58 — Outward Supplies Details"); Rule 80's annual-return body under
  **"Rule 78"** (hence "composite taxpayer → GSTR-9A [Rule 78]"); TDS/GSTR-7 details
  under "Rule 58"; Rule 88C content under "Rule 88"; Rule 144A under "Rule 144".

This single defect explains: DRC-01 → general fallback (Q2, Q43), GSTR-9C late-fee
errors (Q13), TDS grounding warnings (Q15), §74A → general (Q26), composition-return
wrong citations (Q5), all "Rule 58" mislabels (Q3, Q36, Q46, Q52, Q53), returns
due-dates weakness (Q37/39).

### RC-2 — General-knowledge fallback fires instead of exhaustive retrieval (CRITICAL)

`pipeline._orchestrated_fallback` → `general_answer()` produces the banned
*"ℹ️ General information — answered from general GST knowledge"* answers. It fires at
**every** abstain site (low confidence, insufficient-context, rate-miss). 12 of 68
batch answers took this path — including questions whose provisions ARE indexed
(§9(5) → Q59/Q68, §34(2) → Q50, "types of registrations" → Q22/Q25, "pay ₹18,000" →
Q18/Q19 while the same intent phrased differently hit Rule 87 fine).
Requirement: this tier must be **removed** — exhaustive retrieval, then an honest
"not in the indexed documents" statement. `blend_mode` + `general_supplement` also
weave model knowledge into grounded answers; same policy problem.

### RC-3 — Subsection queries break the named-provision guarantee (HIGH)

`canon_ref("section 9(5)") → "s9(5)"` but graph nodes are section-level (`"s9"`), so
`_merge_named_provisions` / `_ensure_named_present` silently no-op for **every**
subsection-named query (§9(5), §17(5), §34(2), §75(12)…). The §17(5) successes only
survive via the reranker text-prefix boost. §9(5)/§34(2) answers fell through to
general knowledge. Fix: fall back to the base-section node, then prefer the chunk
whose text leads with the asked subsection.

### RC-4 — Citation markers don't match the citation list (HIGH)

`resolve_citations` maps `[n] → hits[n-1]`, then **prunes** low-overlap citations but
never renumbers the `[n]` markers in the answer text. Result: answers citing `[5]`
with 1-3 listed sources (Q3, Q5, Q7 cite `[3]/[5]/[6]` against shorter lists).
Also: when the model cites nothing, the top hit is attached as `[1]` even if
unrelated (Q7 "what is GST" → DRC-03 apartment-rates instruction).

### RC-5 — Cache pins bad answers (MEDIUM)

Q7's wrong "what is GST" answer was served again for Q8 from the semantic cache.
Cache keys don't include answer quality; a low-confidence (0.456) answer below the
0.45 gate + ε was cached. Fix: only cache answers above a quality floor, and purge on
config/index change.

### RC-6 — Insufficient-context detector → fallback instead of re-retrieval (MEDIUM)

`_looks_insufficient` catches the model's "sources don't cover this" and (after one
widen-retry) goes to the general tier. For §9(5) (conf 0.741!) the right move is
targeted re-retrieval of the named provision, not model memory.

### RC-7 — Wrong-section retrievals on concept queries (MEDIUM)

"supply definition" → §174 (repeal/saving), "time of supply" → §21, "§64" → Rule 99.
Causes: §7 mapping deliberately disabled (comment claims §7 missing — coverage now
shows s7 OK, mapping never re-enabled), no concept anchors for time-of-supply
(§12-14), summary assessment (§64), ARN, e-commerce (§52+9(5)).

### RC-9 — Multi-Act key collision (CRITICAL; found during fix verification)

The compendium PDF holds the **CGST Act, CGST Rules, IGST Act/Rules, UTGST Act and the
Compensation Act back-to-back** (part titles at pp. 7/179/357/385/397/418), but
breadcrumbs and graph keys carried no Act — `s12` was simultaneously CGST §12 (time of
supply) and IGST §12 (place of supply). Consequences observed: "Time of Supply" boosted
IGST §12; "supply definition" boosted the Compensation Act's §7. Fix: Act-part detection
in the splitter (`_ACT_PARTS`, all-caps title match so in-text references can't create
boundaries), Act-prefixed provision keys (`igst:s12`; CGST = default namespace), and an
Act-preference gate on the reranker's exact-section boost (`_query_act`).

### RC-10 — TOC-dedup deletes same-numbered provisions across Acts (CRITICAL)

`_statute_segments` deduped segments by bare header ("Section 12"), keeping the longest
body — meant to kill table-of-contents stubs, it also let IGST §12's longer body
**silently delete CGST §12** (and likely how CGST §7 vanished while the Compensation
Act's §7 survived). Fix: dedup key is now `(act_part, header)`.

### RC-8 — `procedural`/`multi_hop` misroutes (LOW)

"Can i file gstr 3b without filing gstr 1" → procedural is fine, but "payment"
questions flip between multi_hop (Rule 87 ✓) and general depending on phrasing.
Multi-hop routes for single-topic questions (TDS Q15) add latency (52s) without
gain. Not the priority — route_accuracy is already 0.92-1.0 on the golden set.

---

## 3. Component verdict

| Component | Verdict |
|---|---|
| legal_splitter heading regexes | **Fix (RC-1)** — amendment-marker tolerance + re-ingest |
| general fallback / web / blend_mode | **Remove/repolicy (RC-2)** — corpus-only + honest absence |
| graph canon_ref subsection handling | **Fix (RC-3)** |
| citations/resolver renumbering | **Fix (RC-4)** |
| semantic cache policy | **Fix (RC-5)** |
| insufficient→re-retrieve escalation | **Fix (RC-6)** |
| concept→provision anchor table | **Extend (RC-7)** |
| hybrid RRF / reranker / small-to-big | Keep — tune depths (rerank_candidates 12 is thin) |
| embedder (bge-m3) | Keep — hit@k=1.0 when substrate real; no evidence a swap helps |
| eval harness | Keep — add retrieval-only + citation-accuracy metrics |

## 4. Fix order (respecting the phase plan; measured after each)

1. **Phase 3 (retrieval)**: RC-3 subsection graph fallback, RC-7 anchors, RC-6
   re-retrieval escalation, rerank depth 12→24 (accuracy > latency per requirements).
2. **Phase 4-5 (citations + hallucination)**: RC-4 renumbering + verified-citation
   filter, RC-2 policy change (corpus-first, honest absence, kill "general
   information" phrasing), RC-5 cache floor.
3. **Phase 6 (ingestion, LAST as instructed)**: RC-1 splitter fix → full re-ingest →
   coverage check → commit new `qdrant_data` (server syncs via git per instruction.md).
4. **Phases 7-10**: embedding eval (bge-m3 vs alternatives on the retrieval-only
   harness), rerank tuning, verification layer, full before/after eval.
