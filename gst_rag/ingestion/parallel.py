"""Parallel ingest: CPU-parallel parse/chunk + GPU-batched embed.

The default pipeline processes docs serially: parse → chunk → embed → upsert,
one document at a time. On an H100 this means the GPU sits idle >95% of the
time waiting on CPU-bound parsing. This module separates the two stages:

  Stage 1 (CPU, parallel): parse + layout + chunk + dedup all documents
  Stage 2 (GPU, batched):  embed all accumulated chunks in large GPU batches
  Stage 3 (fast):          upsert + graph index all at once

On an H100 with EMBED_BATCH_SIZE=256, this turns a ~60 min ingest into ~5–10 min.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Optional

from gst_rag.logging_utils import get_logger

log = get_logger("parallel_ingest")

# ---------------------------------------------------------------------------
# Stage 1 helper: CPU-side parse + chunk (runs in worker processes/threads)
# ---------------------------------------------------------------------------

def _parse_and_chunk_one(path: Path) -> Optional[dict]:
    """Parse one document, extract metadata, chunk it. Returns serializable dict.

    Runs in a worker — must NOT touch the GPU, embedder, vectorstore, or graph.
    Those are not fork-safe / not shareable across threads without locks.
    """
    try:
        from gst_rag.ingestion.parser import parse
        from gst_rag.ingestion.layout import parse_layout
        from gst_rag.ingestion.metadata_extractor import extract_meta
        from gst_rag.chunking import split_document

        text = parse(path)
        if not text.strip():
            return None

        meta = extract_meta(text, path.name, None)

        # Rate table extraction (CPU-side, no GPU needed)
        if path.suffix.lower() == ".pdf":
            try:
                from gst_rag.ingestion.rate_tables import extract_rate_tables
                from gst_rag.rates.db import get_rates_db
                rate_rows = extract_rate_tables(path, meta)
                if rate_rows:
                    get_rates_db().persist_extracted(rate_rows)
            except Exception:
                pass

        chunk_text = parse_layout(path) or text
        chunks = split_document(chunk_text, meta)
        if not chunks:
            return None

        # NOTE: dedup and contextualize are intentionally NOT done here.
        # - Dedup may load the embedder (semantic dedup) → 16 GPU/CPU model copies
        # - Contextualize needs the LLM and is better batched
        # Both are done in the main thread after accumulating all chunks.

        return {
            "path": str(path),
            "chunks": chunks,
            "meta": meta,
            "doc_head": text,  # needed for contextualize later
        }
    except Exception as e:
        log.warning("parse/chunk failed for %s: %s", path.name, e)
        return None


def ingest_parallel(
    paths: list[Path],
    manifest_path=None,
    resume: bool = True,
    retry_failed: bool = False,
    parse_workers: int | None = None,
    embed_batch_size: int | None = None,
    manifest_flush_every: int = 50,
) -> dict:
    """Two-stage parallel ingest: CPU parse/chunk → GPU batch embed → upsert.

    Args:
        paths: documents to ingest
        manifest_path: path to resume manifest (default: data/.ingest_manifest.json)
        resume: skip already-done paths
        retry_failed: also retry paths recorded as failed
        parse_workers: CPU workers for parse/chunk (default: min(cpu_count, 16))
        embed_batch_size: override EMBED_BATCH_SIZE for the embedding pass
        manifest_flush_every: save manifest every N documents
    """
    import json
    from gst_rag.config import DATA_DIR
    from gst_rag.embeddings import get_embedder
    from gst_rag.vectorstore import get_store
    from gst_rag.graph import get_graph

    if manifest_path is None:
        manifest_path = DATA_DIR / ".ingest_manifest.json"

    # Load manifest for resume
    manifest = {"done": [], "failed": []}
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text())
            if isinstance(data, dict) and "done" in data:
                manifest = data
        except Exception:
            pass

    done_set = set(manifest["done"])
    failed_set = {e["path"] for e in manifest.get("failed", [])}

    # Filter paths
    if resume:
        filtered = []
        skipped = 0
        for p in paths:
            ps = str(p)
            if ps in done_set and not (retry_failed and ps in failed_set):
                skipped += 1
            else:
                filtered.append(p)
        log.info("resume: %d to process, %d skipped (already done)", len(filtered), skipped)
    else:
        filtered = list(paths)
        skipped = 0

    if not filtered:
        return {"ok": 0, "failed": 0, "skipped": skipped, "chunks": 0, "failures": []}

    # ── Stage 1: CPU-parallel parse + chunk ──
    t0 = time.time()
    if parse_workers is None:
        parse_workers = min(os.cpu_count() or 4, 16)

    log.info("Stage 1: parsing + chunking %d docs with %d workers...", len(filtered), parse_workers)

    # Use threads (not processes) to avoid pickle issues with complex objects
    # and to share the dedup state across workers
    results = []
    total_docs = len(filtered)
    with ThreadPoolExecutor(max_workers=parse_workers) as pool:
        for i, result in enumerate(pool.map(_parse_and_chunk_one, filtered)):
            results.append((filtered[i], result))
            done = i + 1
            pct = 100 * done // total_docs
            if done % 50 == 0 or done == total_docs:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total_docs - done) / rate if rate > 0 else 0
                log.info("  [Stage 1] %d/%d (%d%%) | %.1f docs/sec | ETA %.0fs",
                         done, total_docs, pct, rate, eta)

    t1 = time.time()
    parsed = [(p, r) for p, r in results if r is not None]
    parse_failed = [(p, r) for p, r in results if r is None]
    log.info("Stage 1 done: %d parsed, %d failed (%.1fs)",
             len(parsed), len(parse_failed), t1 - t0)

    # ── Stage 1.5: dedup + contextualize (single-threaded, no model race) ──
    log.info("Stage 1.5: dedup + contextualize (single-threaded)...")
    t1b = time.time()
    total_before_dedup = 0
    total_after_dedup = 0
    for _, result in parsed:
        total_before_dedup += len(result["chunks"])
        # Dedup in main thread (safe — no concurrent model loading)
        try:
            from gst_rag.config import get_settings
            if get_settings().p("dedup", "enabled", default=True):
                from gst_rag.ingestion.dedup import get_deduper
                result["chunks"] = get_deduper().filter_new(result["chunks"])
        except Exception:
            pass
        # Contextual retrieval (single-threaded LLM calls)
        try:
            from gst_rag.chunking.contextual import contextualize
            contextualize(result["chunks"], result.get("doc_head", ""))
        except Exception:
            pass
        total_after_dedup += len(result["chunks"])

    # Remove docs with no chunks after dedup
    parsed = [(p, r) for p, r in parsed if r["chunks"]]
    log.info("Stage 1.5 done: %d→%d chunks after dedup (%.1fs)",
             total_before_dedup, total_after_dedup, time.time() - t1b)

    # ── Stage 2: GPU-batched embedding ──
    # Accumulate ALL chunks across ALL documents, embed in big batches
    all_chunks = []
    chunk_doc_map = []  # (doc_index, chunk) for each chunk
    for doc_idx, (path, result) in enumerate(parsed):
        for ch in result["chunks"]:
            all_chunks.append(ch)
            chunk_doc_map.append(doc_idx)

    total_chunks = len(all_chunks)
    log.info("Stage 2: embedding %d chunks in GPU batches...", total_chunks)
    t2 = time.time()

    emb = get_embedder()
    texts = [c.text for c in all_chunks]

    # Embed in explicit batches so we can report progress. The embedder's internal
    # batch_size handles GPU micro-batching; we use a larger "progress batch" to
    # avoid too-frequent logging while still showing meaningful progress.
    EMBED_PROGRESS_BATCH = int(os.getenv("EMBED_PROGRESS_BATCH", "512"))
    dense: list[list[float]] = []
    sparse: list[dict[int, float]] = []

    for start in range(0, len(texts), EMBED_PROGRESS_BATCH):
        batch_texts = texts[start:start + EMBED_PROGRESS_BATCH]
        d, s = emb.encode(batch_texts)
        dense.extend(d)
        sparse.extend(s)
        done = min(start + EMBED_PROGRESS_BATCH, total_chunks)
        pct = 100 * done // total_chunks
        elapsed = time.time() - t2
        rate = done / elapsed if elapsed > 0 else 0
        eta = (total_chunks - done) / rate if rate > 0 else 0
        log.info("  [Stage 2] %d/%d (%d%%) | %.0f chunks/sec | ETA %.0fs",
                 done, total_chunks, pct, rate, eta)

    t3 = time.time()
    log.info("Stage 2 done: %d chunks embedded (%.1fs, %.0f chunks/sec)",
             total_chunks, t3 - t2,
             total_chunks / (t3 - t2) if t3 > t2 else 0)

    # ── Stage 3: upsert + graph ──
    log.info("Stage 3: upserting %d chunks to vectorstore + graph...", total_chunks)
    t4 = time.time()

    store = get_store()
    graph = get_graph()

    # Upsert in batches (Qdrant handles batch upsert efficiently)
    UPSERT_BATCH = 500
    for i in range(0, total_chunks, UPSERT_BATCH):
        batch_chunks = all_chunks[i:i + UPSERT_BATCH]
        batch_dense = dense[i:i + UPSERT_BATCH]
        batch_sparse = sparse[i:i + UPSERT_BATCH]
        store.upsert(batch_chunks, batch_dense, batch_sparse)
        done = min(i + UPSERT_BATCH, total_chunks)
        pct = 100 * done // total_chunks
        log.info("  [Stage 3] upsert %d/%d (%d%%)", done, total_chunks, pct)

    # Graph indexing
    for i, ch in enumerate(all_chunks):
        graph.index_chunk(ch)
        done = i + 1
        if done % 500 == 0 or done == total_chunks:
            pct = 100 * done // total_chunks
            log.info("  [Stage 3] graph %d/%d (%d%%)", done, total_chunks, pct)

    # Definitions extraction (batch)
    try:
        from gst_rag.query.definitions import extract_definitions, persist_definitions, _load_defs, _DEFS_PATH
        existing = json.loads(_DEFS_PATH.read_text()) if _DEFS_PATH.exists() else {}
        for _, result in parsed:
            new_defs = extract_definitions(result["chunks"])
            if new_defs:
                for term, cids in new_defs.items():
                    existing.setdefault(term, [])
                    for cid in cids:
                        if cid not in existing[term]:
                            existing[term].append(cid)
        persist_definitions(existing)
    except Exception as e:
        log.debug("definition extraction skipped: %s", e)

    t5 = time.time()
    log.info("Stage 3 done: upsert + graph (%.1fs)", t5 - t4)

    # ── Update manifest ──
    n_ok = 0
    failures = []
    total_chunks = len(all_chunks)

    for path, result in parsed:
        ps = str(path)
        if ps not in done_set:
            manifest["done"].append(ps)
            done_set.add(ps)
        manifest["failed"] = [e for e in manifest["failed"] if e["path"] != ps]
        n_ok += 1

    for path, _ in parse_failed:
        ps = str(path)
        err = "parse/chunk returned None"
        failures.append({"path": ps, "error": err})
        manifest["failed"] = [e for e in manifest["failed"] if e["path"] != ps]
        manifest["failed"].append({"path": ps, "error": err})

    # Save manifest
    def _save(m, p):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(m, indent=2))
        os.replace(tmp, p)

    _save(manifest, manifest_path)

    total_time = time.time() - t0
    log.info("TOTAL: %d docs, %d chunks in %.1fs (parse %.1fs + embed %.1fs + upsert %.1fs)",
             n_ok, total_chunks, total_time, t1 - t0, t3 - t2, t5 - t4)

    return {
        "ok": n_ok,
        "failed": len(parse_failed),
        "skipped": skipped,
        "chunks": total_chunks,
        "failures": failures,
    }
