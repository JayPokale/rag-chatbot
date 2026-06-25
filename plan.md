# Plan — Fix grounded-answer quality (statute index, 3302 chunks)

Reproduced live against `:8000` (real bge-m3 + reranker, GPU). Web tier OFF for the grounded
pass. This plan fixes the issues in priority order; each step ends with a **live re-test** on
the running server and a unit test where it applies (standing rule: test after each step).

## Evidence (reproduced failures)

| Q | Route | Conf | Problem |
|---|---|---|---|
| Ineligible ITC | provision | 0.65 | cited **Rule 58**, missed **§17(5)** — wrong governing section |
| Supply definition | provision | 0.59 | cited §15/§2/§174, missed **§7**; verifier ⚠ flagged, shipped anyway |
| RCM §9(5) | general | 0.36 | retrieval missed → general fallback **mis-scopes 9(5)** (it's ECOs) |
| DRC-01 | provision | 0.64 | correct + honest ⚠ flag (acceptable) |
| §74 / §73 limit | provision | 0.74 / 0.76 | ✅ correct when retrieval lands the right section |
| Rule 14A / FY22-23 | general | 0.46 / 0.0 | recency gaps — web tier was off |

## Root causes

- **I1 — Retrieval recall on the GOVERNING section (PRIMARY).** Vocabulary mismatch: the
  query phrases ("ineligible ITC", "definition of supply") don't lexically match the section
  text ("input tax credit shall not be available", §7), so fusion ranks phrase-adjacent
  chunks (Rule 58, §15) above the canonical provision. Likely present-but-low-ranked, not
  absent — Step 1 confirms which.
- **I2 — Verifier warns but doesn't act.** An ungrounded core claim is shipped with a ⚠
  note instead of lowering confidence / re-retrieving / abstaining.
- **I3 — General fallback mis-scopes concepts.** The numeric guard stops invented rates, but
  not a confidently-wrong *concept* (§9(5) described as unregistered-supplier RCM).
- **I4 — Recency gaps don't use the web tier** (was off in this pass).
- **I5 — Citation label imprecision** (Rule 58 shown where Rule 59 governs GSTR-1).

## Steps

### Step 1 — Diagnostic: are the governing sections present but low-ranked, or absent?
Write `scripts/diag_retrieval.py`: run raw `retrieve()` for the 3 failing queries, print top-15
(doc/section label + dense/sparse/fused score). Decide: boost-ranking vs ingest-gap. **No code
fix until this is known.** Gate the rest of the plan on the result.

### Step 2 — I1: Concept→section anchoring (query expansion)
In `gst_rag/query/understanding.py` add a canonical-provision map ("ineligible ITC / blocked
credit"→§17(5); "supply"→§7; "reverse charge e-commerce"→§9(5); etc.) that appends the section
anchor to the expanded query so dense+sparse both surface it. If Step 1 shows ranking (not gap),
also consider a rerank boost for an exact section-number match.
**Test:** restart server, re-run Q1/Q5/Q9 live; assert §17(5)/§7/§9(5) now cited. Unit test for
the expansion map.

### Step 3 — I2: Verifier acts on an ungrounded core claim
In `gst_rag/pipeline.py`, when the verifier flags the answer's primary claim as ungrounded:
demote confidence (and let the gate re-route to abstain/general), or trigger one re-retrieve.
Never ship a ⚠-flagged *core* claim as a confident provision answer.
**Test:** re-run Q9 (supply) live; assert it no longer ships a flagged definition as provision.
Unit test the demotion logic.

### Step 4 — I4: Verify the web tier on recency queries
Restart with the web provider ON; re-run Rule 14A + FY22-23. Record whether it fetches an
official page or no-ops (PDF/scrape gap). Decide if DDG-scrape is enough or Tavily+PDF is
needed. **Test:** live run; capture route=web vs general.

### Step 5 — I3 + I5: General-fallback concept guard + citation labels
For a query naming a specific section/rule, make the general fallback more conservative (prefer
"I don't have that provision indexed" over a possibly-wrong concept). Fix the section/rule label
resolution so the cited label matches the governing provision.
**Test:** re-run Q5 (9(5)) live; unit test.

### Step 6 — Regression + full re-run
Run the unit suite (`test_orchestration`, `test_normalization`, `test_general_fallback`,
`test_confidence`, `test_tier1`, `test_citations`) + the full 11-question live batch
(`scripts/_demo_api.py`); compare before/after grades. Update this file with results.

## Findings & status

**Step 1 (diagnostic) — DONE.** Root cause sharper than first thought:
- §17(5): hybrid surfaced it at **#1**, the cross-encoder then **buried** it (preferred phrase-match Rule 58).
- §9(5): in hybrid pool at #9, reranker dropped it for near-identical §9(4); the section-boost
  parsed "9" (subsection dropped) → matched §9(3)/(4)/(5) equally; boost too weak when scores compress.
- §7: **CORPUS GAP** — CGST §7 (scope of supply) is NOT in the index at all (the only "Section 7"
  present is the GST *Compensation* Act's §7). Graph citation map is also empty (`chunk_ids_for`→[]).
  No retrieval fix applies; needs re-ingestion. Concept-map for §7 REMOVED (would mis-boost wrong Act).

**Step 2 (retrieval) — DONE, proven live:**
- `reranker._SEC_Q` now captures subsections; `_ref_level` is subsection-precise (strips the
  breadcrumb so "(5)" is matched); exact match DOMINATES the pool, sibling subsection gets a tiny nudge.
- `understanding._CONCEPT_PROVISION`: "ineligible ITC"→§17(5), RCM e-commerce→§9(5) (corpus-present only).
- `core._merge_named_provisions` made GAP-ONLY (fetch a provision only if entirely absent) →
  `named_provision_fetch` re-enabled safely (currently a no-op: graph map empty).
- **Live:** Q1 ineligible ITC → route=provision conf 0.769, cites **§17(5)** ✓ (was Rule 58).

**Step 3 (gate/confidence) — DONE, proven live:**
- `confidence.names_top_provision` + `confidence.named_provision_floor` (0.7): when the query names a
  section and the top hit is the EXACT match, floor confidence so the gate can't discard a correct
  grounded hit to the wrong general fallback.
- **Live:** Q5 §9(5) → route=provision conf 0.7, answer correctly attributes liability to the
  **electronic commerce operator** ✓ (general fallback previously mis-scoped it).

- [x] Step 1 — retrieval diagnostic
- [x] Step 2 — concept→section anchoring + subsection-precise boost
- [x] Step 3 — confidence floor for exact named-provision hits (verifier-acts deferred, see below)
- [x] Step 4 — web tier on recency: **proven live.** FY22-23 → route=web (fetched cbic-gst.gov.in).
      Broadened the web trigger (`orchestrator._names_provision`) so a corpus-miss on a NAMED
      section/rule (e.g. Rule 14A) escalates to official sources even without a recency cue →
      Rule 14A now route=web. Fixed a qwen3.6 reasoning leak: Groq `reasoning_format=hidden`
      (client.py) + hardened `_strip_think`. **Remaining limitation: PDF/landing pages** — DDG
      often returns a CBIC landing page or a PDF that `_fetch_text` can't parse → "source doesn't
      contain the answer". Needs Tavily/Serper + PDF extraction (pymupdf) — see follow-up.
- [~] Step 5 — general-fallback concept guard is now MOOT for §9(5) (retrieval grounds it
      correctly post-Step 2/3). Citation-label imprecision (Rule 58 vs 59 on GSTR-1) is minor,
      deferred. The substantive remainder is **verifier-acts** (below).
- [~] Step 6 — regression: **97 unit tests pass** (incl. test_named_fetch, router, retrieval_rrf,
      quality_fixes, section_anchor, confidence); **full 11-Q live batch: no regressions**, Q1/§17(5)
      + Q5/§9(5) now correct. `make eval` (golden) is LLM-429-BLOCKED (multi_hop decompose stalls on
      free-tier 429 — pre-existing infra limit). Named-fetch regression risk is moot: graph map empty
      → `_merge_named_provisions` is a no-op; reranker change is backward-compatible for section-only refs.

### Deferred / follow-up
- **§7 corpus gap** — re-ingest CGST §7 (scope of supply); build the graph citation map so
  gap-only named-fetch actually fires. Tracked for ingestion work.
- **Verifier-acts (orig Step 3)** — make the ⚠ ungrounded-core-claim flag demote/abstain rather than
  just warn (the DRC-01 / supply cases). Still open.
