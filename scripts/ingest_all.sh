#!/usr/bin/env bash
# ONE command to ingest EVERYTHING on the server, best-known settings by default:
#   [1/3] statute / PDF corpus (data/raw, minus cases_md) -> PRIMARY index  qdrant_data/
#   [2/3] case-law markdown   (data/raw/cases_md)         -> REFERENCE index qdrant_data_cases/
#                                                            + case_graph.json (citation graph)
#   [3/3] LLM-free retrieval eval over the golden set     -> regression report
#
# TWO SEPARATE QDRANT INDEXES BY DESIGN: statutes/PDFs are the primary index; cases live
# in a secondary reference index (served via QDRANT_PATH_REF) whose rerank scores are
# soft-discounted (configs/pipeline.yaml retrieval.reference_weight: 0.85), so PDF/statute
# hits always outweigh case-law in close calls while a strongly-relevant case still beats
# irrelevant statute.
#
# CONTEXTUAL RETRIEVAL IS ON BY DEFAULT (Anthropic method: one LLM-written situating
# line per statute/circular chunk, prepended before embedding — measured -35% retrieval
# failures alone, -49% with hybrid, -67% with reranking). The calls go to the LOCAL
# vLLM (server_ingest.sh preflights it and aborts cleanly if it's down); prompts are
# doc-first so vLLM's automatic prefix caching pays for the doc head once per document.
# Disk-cached (data/.context_cache.json) — crashed/repeated runs are free.
# Set CONTEXTUAL=0 for a plain (faster, worse-recall) ingest.
#
# CONTEXTUAL applies to the STATUTE ingest only: the 17k case files are headnote-only
# chunks that already open with case name + holding (self-describing, professionally
# written summaries), and annotating them would cost ~35k extra LLM calls for little
# recall gain.
#
# Usage (serving STOPPED — single-writer embedded Qdrant; vLLM may stay up):
#   bash scripts/ingest_all.sh                        # incremental + contextual (default)
#   FRESH=1 bash scripts/ingest_all.sh                # rebuild BOTH indexes from scratch
#   CONTEXTUAL=0 bash scripts/ingest_all.sh           # plain ingest, no LLM enrichment
#   FRESH=1 FRESH_CASES=0 bash scripts/ingest_all.sh  # rebuild statute only; resume cases
#   EVAL=0 bash scripts/ingest_all.sh                 # skip the eval report
#   INGEST_EMBED_CPU=1 ...                            # keep bge-m3 off the GPU (vLLM co-tenant
#                                                     #   is tight on VRAM; CPU embed is safe+slower)
#
# The cases pass is RESUMABLE (manifest in data_cases/): if the job dies, re-run this
# script — the statute pass is incremental/no-op and cases continue where they stopped.
# Rough times on the H100 box: statute ~5 min (+30-60 with contextual, one-time —
# cached after); cases ~15-25 min; graph ~minutes; eval ~minutes.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

FRESH="${FRESH:-0}"
FRESH_CASES="${FRESH_CASES:-$FRESH}"
CONTEXTUAL="${CONTEXTUAL:-1}"
EVAL="${EVAL:-1}"

echo "==============================================================="
echo "=== [1/3] statute / PDF ingest   (FRESH=$FRESH CONTEXTUAL=$CONTEXTUAL)"
echo "==============================================================="
FRESH="$FRESH" CONTEXTUAL="$CONTEXTUAL" bash scripts/server_ingest.sh \
  || { echo "STATUTE INGEST FAILED — stopping before the cases pass."; exit 1; }

echo
echo "==============================================================="
echo "=== [2/3] case-law ingest + case graph   (FRESH=$FRESH_CASES, resumable)"
echo "==============================================================="
FRESH="$FRESH_CASES" bash scripts/reingest_cases.sh \
  || { echo "CASES INGEST FAILED. The statute index is already installed;"
       echo "re-run scripts/ingest_all.sh to resume the cases pass (statute is a no-op)."
       exit 1; }

if [ "$EVAL" = "1" ]; then
  echo
  echo "==============================================================="
  echo "=== [3/3] retrieval regression report (golden set, LLM-free)"
  echo "==============================================================="
  # report-only: prints hit@k / provision recall vs the recorded baseline so a
  # bad ingest is caught NOW, not by a tester. (Baselines: hit@k 0.94 / recall
  # 0.79 measured 2026-06-13 on the old corpus — a corpus change moves them, so
  # eyeball the misses list rather than treating the number as a hard gate.)
  QDRANT_PATH="$PWD/qdrant_data" QDRANT_PATH_REF="$PWD/qdrant_data_cases" \
    python scripts/_eval_retrieval_only.py \
    || echo "(eval errored — indexes are installed; investigate before serving)"
fi

echo
echo "ALL DONE."
echo "  primary   (statute/PDF): qdrant_data/"
echo "  reference (case-law):    qdrant_data_cases/  (served via QDRANT_PATH_REF)"
echo "  case graph:              case_graph.json     (case-law retrieval leg ACTIVE)"
echo "  rates:                   data/rates_extracted.json (auto-extracted at ingest)"
echo "  restart serving:         bash scripts/serve_demo.sh"
