"""Offline tests for ingest error isolation and resume (TASK-2).
Uses stub ingest_fn — no real ingest, no Qdrant, no LLM."""
import json
import importlib.util
from pathlib import Path

_INGEST_PATH = Path(__file__).resolve().parents[1] / "scripts" / "ingest.py"
spec = importlib.util.spec_from_file_location("ingest_mod", _INGEST_PATH)
ingest_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingest_mod)

ingest_corpus = ingest_mod.ingest_corpus


def _ok_fn(p):
    return 5  # pretend 5 chunks per doc


def _fail_fn(p):
    raise ValueError("bad pdf")


def _make_fn(paths_to_fail):
    def fn(p):
        if str(p) in {str(x) for x in paths_to_fail}:
            raise ValueError(f"forced failure: {p}")
        return 3
    return fn


def test_one_bad_doc_does_not_abort(tmp_path):
    paths = [tmp_path / "a.pdf", tmp_path / "b.pdf", tmp_path / "c.pdf"]
    for p in paths:
        p.write_text("x")
    manifest = tmp_path / ".manifest.json"
    fail_fn = _make_fn([paths[1]])

    result = ingest_corpus(paths, ingest_fn=fail_fn, manifest_path=manifest, resume=False)

    assert result["ok"] == 2
    assert result["failed"] == 1
    assert len(result["failures"]) == 1
    assert str(paths[1]) in result["failures"][0]["path"]
    assert result["chunks"] == 6  # 2 docs * 3 chunks


def test_resume_skips_done(tmp_path):
    paths = [tmp_path / "a.pdf", tmp_path / "b.pdf"]
    for p in paths:
        p.write_text("x")
    manifest = tmp_path / ".manifest.json"

    # First run: ingest both
    r1 = ingest_corpus(paths, ingest_fn=_ok_fn, manifest_path=manifest, resume=True)
    assert r1["ok"] == 2

    # Second run: both already done -> skip
    r2 = ingest_corpus(paths, ingest_fn=_ok_fn, manifest_path=manifest, resume=True)
    assert r2["skipped"] == 2
    assert r2["ok"] == 0


def test_no_resume_ingests_all(tmp_path):
    paths = [tmp_path / "a.pdf", tmp_path / "b.pdf"]
    for p in paths:
        p.write_text("x")
    manifest = tmp_path / ".manifest.json"

    # First run to populate manifest
    ingest_corpus(paths, ingest_fn=_ok_fn, manifest_path=manifest, resume=True)

    # Second run with resume=False must re-ingest both
    r2 = ingest_corpus(paths, ingest_fn=_ok_fn, manifest_path=manifest, resume=False)
    assert r2["ok"] == 2
    assert r2["skipped"] == 0


def test_corrupt_manifest_tolerated(tmp_path):
    paths = [tmp_path / "a.pdf"]
    paths[0].write_text("x")
    manifest = tmp_path / ".manifest.json"
    manifest.write_text("{this is not json!!!")

    result = ingest_corpus(paths, ingest_fn=_ok_fn, manifest_path=manifest, resume=True)
    assert result["ok"] == 1
    assert result["failed"] == 0


def test_retry_failed_re_ingests(tmp_path):
    paths = [tmp_path / "a.pdf"]
    paths[0].write_text("x")
    manifest = tmp_path / ".manifest.json"

    # First pass: fail it
    ingest_corpus(paths, ingest_fn=_fail_fn, manifest_path=manifest, resume=False)

    # Second pass: retry_failed=True, now use _ok_fn -> should succeed
    result = ingest_corpus(paths, ingest_fn=_ok_fn, manifest_path=manifest,
                           resume=True, retry_failed=True)
    assert result["ok"] == 1
