"""Offline tests for TASK-6: status events in answer_query_stream."""
import pytest
from unittest.mock import patch


def _collect_events(query: str = "What is ITC?") -> list[dict]:
    from gst_rag.pipeline import answer_query_stream
    return list(answer_query_stream(query))


def test_stream_emits_status_before_meta():
    from gst_rag.pipeline import _ROUTE_STATUS
    events = _collect_events()
    types = [e["type"] for e in events]
    assert "status" in types, "no status events emitted"
    # reading status must appear before the first meta
    first_meta = next(i for i, e in enumerate(events) if e["type"] == "meta")
    reading_idx = next(
        (i for i, e in enumerate(events) if e["type"] == "status" and e["stage"] == "reading"),
        None,
    )
    assert reading_idx is not None, "no status stage='reading' event"
    assert reading_idx < first_meta, "reading status must precede first meta event"
    # route status label must be a known phrase (never the bare enum)
    route_status = next(
        (e for e in events if e["type"] == "status" and e["stage"] == "route"), None
    )
    assert route_status is not None, "no status stage='route' event"
    assert route_status["label"] in _ROUTE_STATUS.values() or route_status["label"] == "Searching the law"


def test_stream_skips_blocking_nli_verify_by_default():
    """2026-07-07: NLI verify (logged-only in blend mode) blocked the final event ~120s
    on CPU for every provision answer. verifier.nli_on_stream defaults false -> the stream
    must NOT emit a 'verify' status stage (i.e. it never runs the blocking verifier)."""
    from gst_rag.config import get_settings
    assert get_settings().p("verifier", "nli_on_stream", default=False) is False
    events = _collect_events("What are the blocked credits under Section 17(5)?")
    assert not any(e["type"] == "status" and e.get("stage") == "verify" for e in events)


def test_crag_loop_returns_tuple():
    from gst_rag.pipeline import _crag_loop, _retrieve_for_route
    from gst_rag.query.understanding import understand
    from gst_rag.query.router import Route

    qa = understand("What is ITC?")
    hits, route_name = _retrieve_for_route(qa, Route.provision)
    result = _crag_loop(hits, qa, Route.provision, route_name)
    assert isinstance(result, tuple), "_crag_loop must return a 2-tuple"
    assert len(result) == 2
    h, corrected = result
    assert isinstance(h, list)
    assert isinstance(corrected, bool)


def test_no_recheck_when_strong():
    from gst_rag.pipeline import answer_query_stream
    from gst_rag.retrieval import grader

    # Patch grade to always return "strong" so CRAG never iterates
    with patch.object(grader, "grade", return_value="strong"):
        events = list(answer_query_stream("What is ITC?"))

    recheck_events = [e for e in events if e.get("type") == "status" and e.get("stage") == "recheck"]
    assert not recheck_events, "recheck must not be emitted when grade is always 'strong'"
