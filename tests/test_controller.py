"""Offline tests for the Self-Ask controller's bounded loop. No store, no real LLM —
retrieve + reranker + get_llm are monkeypatched so we test the control flow only."""
from types import SimpleNamespace

from gst_rag.query import controller
from gst_rag.query.budget import QueryBudget
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit


def _hit(i: int) -> RetrievalHit:
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    return RetrievalHit(
        chunk=Chunk(chunk_id=f"d::chunk::{i}", doc_id="d", text=f"text {i}", meta=meta),
        score=1.0 - i * 0.01,
    )


def _qa():
    return SimpleNamespace(normalized="q", sections=["16"], rules=["42"], as_of=None)


class _FakeLLM:
    def __init__(self, replies, real=True):
        self.replies = list(replies)
        self.is_real = real
        self.calls = 0

    def complete(self, *a, **k):
        self.calls += 1
        return self.replies.pop(0) if self.replies else "DONE"


def _patch(monkeypatch, llm, retrieve_fn):
    import gst_rag.retrieval.core as core
    import gst_rag.retrieval.reranker as rr
    import gst_rag.llm.client as client
    monkeypatch.setattr(core, "retrieve", retrieve_fn)
    monkeypatch.setattr(core, "_diversify", lambda hits, max_per=2, limit=6: hits[:limit])
    monkeypatch.setattr(rr, "rerank", lambda q, hits, top_n=6: hits[:top_n])
    monkeypatch.setattr(client, "get_llm", lambda: llm)


def test_budget_bounds_loop(monkeypatch):
    """Planner always proposes a NEW sub-question; loop must halt at max_steps."""
    counter = {"n": 100}

    def fake_retrieve(query, flt, budget=None, *, deep=False, qa=None):
        if deep:
            return [_hit(0)]            # seed
        counter["n"] += 1
        return [_hit(counter["n"])]     # one brand-new hit per sub-question

    llm = _FakeLLM([f"subq {i}" for i in range(50)])  # never says DONE
    _patch(monkeypatch, llm, fake_retrieve)
    budget = QueryBudget(steps_left=3, retries_left=2)
    out = controller.controller_retrieve(_qa(), flt=None, budget=budget)
    assert llm.calls == 3              # exactly max_steps planner calls, then halt
    assert budget.steps_left == 0      # budget fully consumed
    assert out                         # evidence returned


def test_done_stops_early(monkeypatch):
    def fake_retrieve(query, flt, budget=None, *, deep=False, qa=None):
        return [_hit(1)] if deep else [_hit(2)]

    llm = _FakeLLM(["subq one", "DONE", "subq three"])
    _patch(monkeypatch, llm, fake_retrieve)
    budget = QueryBudget(steps_left=3, retries_left=2)
    controller.controller_retrieve(_qa(), flt=None, budget=budget)
    assert llm.calls == 2              # stopped at DONE, did not use all steps
    assert budget.steps_left == 1


def test_no_real_llm_falls_back(monkeypatch):
    """No live planner -> seed deep retrieval only, planner never invoked."""
    def fake_retrieve(query, flt, budget=None, *, deep=False, qa=None):
        assert deep is True            # only the seed deep call should happen
        return [_hit(1), _hit(2)]

    llm = _FakeLLM([], real=False)
    _patch(monkeypatch, llm, fake_retrieve)
    out = controller.controller_retrieve(_qa(), flt=None, budget=QueryBudget(3, 2))
    assert llm.calls == 0
    assert len(out) == 2
