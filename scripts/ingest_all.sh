#!/usr/bin/env bash
# ONE command to ingest EVERYTHING on the server, in the right order:
#   [1/2] statute / PDF corpus (data/raw, minus cases_md) -> PRIMARY index  qdrant_data/
#   [2/2] case-law markdown   (data/raw/cases_md)         -> REFERENCE index qdrant_data_cases/
#
# TWO SEPARATE QDRANT INDEXES BY DESIGN: statutes/PDFs are the primary index; cases live
# in a secondary reference index (served via QDRANT_PATH_REF) whose rerank scores are
# soft-discounted (configs/pipeline.yaml retrieval.reference_weight: 0.85), so PDF/statute
# hits always outweigh case-law in close calls while a strongly-relevant case still beats
# irrelevant statute.
#
# Usage (on a COMPUTE node, with serving STOPPED — single-writer embedded Qdrant):
#   bash scripts/ingest_all.sh                        # incremental: only new/changed docs
#   FRESH=1 bash scripts/ingest_all.sh                # rebuild BOTH indexes from scratch
#   FRESH=1 CONTEXTUAL=1 bash scripts/ingest_all.sh   # + LLM context line per statute chunk
#                                                     #   (best embeddings; needs live LLM key)
#   FRESH=1 FRESH_CASES=0 bash scripts/ingest_all.sh  # rebuild statute only; resume cases
#
# PARALLEL ingestion (ON by default, disable with PARALLEL=0):
#   Uses two-stage pipeline: CPU-parallel parse/chunk → GPU-batched embed.
#   On H100: statute ~3-5 min instead of ~15-25 min. Set PARALLEL=0 to use serial mode.
#
# CONTEXTUAL applies to the STATUTE ingest only: the 17k case files are headnote-only
# chunks that already open with case name + holding (self-describing), and annotating
# them would cost ~35k extra LLM calls for little recall gain.
#
# The cases pass is RESUMABLE (manifest in data_cases/): if the Slurm job dies, re-run
# this script — the statute pass is incremental/no-op and cases continue where they stopped.
# Time on H100 (parallel): statute ~3-5 min (+15-40 with CONTEXTUAL=1); cases ~15-25 min.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

FRESH="${FRESH:-0}"
FRESH_CASES="${FRESH_CASES:-$FRESH}"
CONTEXTUAL="${CONTEXTUAL:-0}"

echo "==============================================================="
echo "=== [1/2] statute / PDF ingest   (FRESH=$FRESH CONTEXTUAL=$CONTEXTUAL)"
echo "==============================================================="
FRESH="$FRESH" CONTEXTUAL="$CONTEXTUAL" bash scripts/server_ingest.sh \
  || { echo "STATUTE INGEST FAILED — stopping before the cases pass."; exit 1; }

echo
echo "==============================================================="
echo "=== [2/2] case-law ingest        (FRESH=$FRESH_CASES, resumable)"
echo "==============================================================="
FRESH="$FRESH_CASES" bash scripts/reingest_cases.sh \
  || { echo "CASES INGEST FAILED. The statute index is already installed;"
       echo "re-run scripts/ingest_all.sh to resume the cases pass (statute is a no-op)."
       exit 1; }

echo
echo "ALL DONE."
echo "  primary  (statute/PDF): qdrant_data/"
echo "  reference (case-law):   qdrant_data_cases/   (served via QDRANT_PATH_REF)"
echo "  restart serving:        bash scripts/serve_ram.sh"
