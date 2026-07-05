"""Ingest all docs from data/raw (or a given path). Loads rate seed too.

Per-document error isolation: one malformed PDF costs one document, not the
whole run. An atomic JSON manifest records progress so crashed runs resume.

FLAGS:
  --no-resume     ignore the manifest and re-ingest everything
  --retry-failed  also re-ingest paths recorded as failed in the manifest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from gst_rag.config import DATA_DIR
from gst_rag.ingestion import ingest_path
from gst_rag.ingestion.crawler import walk_local
from gst_rag.logging_utils import get_logger
from gst_rag.rates.db import get_rates_db
from gst_rag.schema import RateRow

log = get_logger("ingest_script")

_DEFAULT_MANIFEST = DATA_DIR / ".ingest_manifest.json"


def load_rates() -> None:
    seed = DATA_DIR / "rates_seed.json"
    if seed.exists():
        rows = [RateRow(**r) for r in json.loads(seed.read_text())]
        get_rates_db().upsert(rows)
        log.info("loaded %d rate rows", len(rows))


def _load_manifest(manifest_path: Path) -> dict:
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text())
            if isinstance(data, dict) and "done" in data and "failed" in data:
                return data
        except Exception:
            pass
    return {"done": [], "failed": []}


def _save_manifest(manifest: dict, manifest_path: Path) -> None:
    """Atomic write: write to .tmp then os.replace — never leaves a half-written file."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(manifest_path) + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, manifest_path)


def ingest_corpus(
    paths,
    ingest_fn=ingest_path,
    manifest_path: Path = _DEFAULT_MANIFEST,
    resume: bool = True,
    retry_failed: bool = False,
) -> dict:
    """Ingest a sequence of paths with per-document error isolation and resume support.

    Returns a summary dict: {"ok", "failed", "skipped", "chunks", "failures": [...]}.
    """
    manifest = _load_manifest(manifest_path)
    done_set = set(manifest["done"])
    failed_paths = {entry["path"] for entry in manifest["failed"]}

    n_ok = n_failed = n_skipped = total_chunks = 0
    failures: list[dict] = []
    total = len(paths) if hasattr(paths, "__len__") else None
    progress_every = int(os.getenv("INGEST_PROGRESS_EVERY", "100"))

    for i, p in enumerate(paths, 1):
        # periodic progress so a long run shows how far it is (every Nth doc, skips included)
        if progress_every and i % progress_every == 0:
            of = f"/{total}" if total else ""
            pct = f" ({100 * i // total}%)" if total else ""
            log.info("[progress] %d%s%s | ok=%d failed=%d skipped=%d chunks=%d",
                     i, of, pct, n_ok, n_failed, n_skipped, total_chunks)

        p_str = str(p)

        # Resume: skip already-done paths unless retry_failed is set and this was failed.
        if resume and p_str in done_set and not (retry_failed and p_str in failed_paths):
            n_skipped += 1
            continue

        try:
            chunks = ingest_fn(p)
            n_ok += 1
            total_chunks += chunks
            # mark done; remove from failed if it was there
            if p_str not in done_set:
                manifest["done"].append(p_str)
                done_set.add(p_str)
            manifest["failed"] = [e for e in manifest["failed"] if e["path"] != p_str]
            _save_manifest(manifest, manifest_path)
        except Exception as e:
            n_failed += 1
            err_repr = repr(e)
            log.warning("ingest failed for %s: %s", p_str, err_repr)
            failure_entry = {"path": p_str, "error": err_repr}
            failures.append(failure_entry)
            # dedup by path in manifest
            manifest["failed"] = [e for e in manifest["failed"] if e["path"] != p_str]
            manifest["failed"].append(failure_entry)
            _save_manifest(manifest, manifest_path)
            continue

    return {
        "ok": n_ok,
        "failed": n_failed,
        "skipped": n_skipped,
        "chunks": total_chunks,
        "failures": failures,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Ingest GST documents into the vector/graph stores."
    )
    ap.add_argument("path", nargs="?", default=None,
                    help="file or directory to ingest (default: data/raw)")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore the manifest and re-ingest everything")
    ap.add_argument("--retry-failed", action="store_true",
                    help="also retry paths recorded as failed in the manifest")
    ap.add_argument("--parallel", action="store_true",
                    help="two-stage parallel ingest: CPU-parallel parse/chunk "
                         "then GPU-batched embed (much faster on H100/A100)")
    ap.add_argument("--parse-workers", type=int, default=None,
                    help="CPU workers for parse/chunk in --parallel mode "
                         "(default: min(cpu_count, 16))")
    args = ap.parse_args()

    target = Path(args.path) if args.path else None
    resume = not args.no_resume

    if target and target.is_file():
        paths = [target]
    else:
        paths = list(walk_local(target))

    if args.parallel or os.getenv("PARALLEL_INGEST", "").lower() in ("1", "true"):
        from gst_rag.ingestion.parallel import ingest_parallel
        log.info("[parallel mode] CPU parse → GPU batch embed")
        summary = ingest_parallel(
            paths,
            resume=resume,
            retry_failed=args.retry_failed,
            parse_workers=args.parse_workers,
        )
    else:
        summary = ingest_corpus(
            paths,
            ingest_fn=ingest_path,
            resume=resume,
            retry_failed=args.retry_failed,
        )

    log.info("[ingest] ok=%d failed=%d skipped=%d chunks=%d",
             summary["ok"], summary["failed"], summary["skipped"], summary["chunks"])
    print(f"[ingest] ok={summary['ok']} failed={summary['failed']} "
          f"skipped={summary['skipped']} chunks={summary['chunks']}")

    if summary["failures"]:
        fail_path = DATA_DIR / "ingest_failures.json"
        fail_path.write_text(json.dumps(summary["failures"], indent=2))
        log.warning("[ingest] %d failures written to %s", len(summary["failures"]), fail_path)

    load_rates()
    try:
        from gst_rag.cache import get_cache
        dropped = get_cache().invalidate_all()
        log.info("cache flush: %d entries dropped", dropped)
    except Exception as e:
        log.warning("cache flush skipped: %s", e)

    from gst_rag.vectorstore import get_store
    get_store().close()
    log.info("DONE: %d chunks ingested", summary["chunks"])


if __name__ == "__main__":
    main()
