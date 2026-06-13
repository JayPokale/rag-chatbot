"""Offline tests for eval harness reliability logic (TASK-1).
Imports aggregate/is_degraded from scripts/eval.py via importlib.
Does NOT run the harness (C-E4 — no LLM calls)."""
import importlib.util
import sys
from pathlib import Path

_EVAL_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval.py"
spec = importlib.util.spec_from_file_location("eval_mod", _EVAL_PATH)
eval_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_mod)

aggregate = eval_mod.aggregate
is_degraded = eval_mod.is_degraded
MAX_JUDGE_FAILURE_RATE = eval_mod.MAX_JUDGE_FAILURE_RATE
MAX_STUB_RATE = eval_mod.MAX_STUB_RATE


def _make_row(stub=False, judge_attempted=False, judge_returned=False,
              faithfulness=None, route_ok=True, abstain_correct=True,
              retrieval_hit=None, must_cite_recall=None, citation_precision=None,
              fact_recall=None, provision_recall_at_k=None, provision_mrr=None,
              provision_ndcg=None, latency_s=1.0):
    return {
        "id": "test", "route_expected": "provision", "route_pred": "provision",
        "route_ok": route_ok, "behavior": "answer",
        "abstained": False, "abstain_correct": abstain_correct,
        "retrieval_hit": retrieval_hit, "hit_rank": None, "fused_rank": None,
        "n_citations": 0, "must_cite_recall": must_cite_recall,
        "citation_precision": citation_precision, "faithfulness": faithfulness,
        "fact_recall": fact_recall, "confidence": 0.7,
        "provision_recall_at_k": provision_recall_at_k,
        "provision_mrr": provision_mrr, "provision_ndcg": provision_ndcg,
        "latency_s": latency_s,
        "stub": stub, "judge_attempted": judge_attempted,
        "judge_returned": judge_returned, "pass": True,
    }


def test_aggregate_reliability_fields():
    rows = [
        _make_row(stub=False, judge_attempted=True, judge_returned=True),
        _make_row(stub=True,  judge_attempted=False, judge_returned=False),
        _make_row(stub=False, judge_attempted=True, judge_returned=False),  # failed
    ]
    agg = aggregate(rows)
    assert agg["n_stub"] == 1
    assert agg["n_judge_attempted"] == 2
    assert agg["n_judge_returned"] == 1
    assert agg["judge_failure_rate"] == round(1 / 2, 4)
    assert agg["stub_rate"] == round(1 / 3, 4)


def test_is_degraded_judge():
    agg = {"judge_failure_rate": 0.5, "stub_rate": 0.0, "n_stub": 0,
           "n_judge_attempted": 10, "n_judge_returned": 5, "n_items": 10}
    degraded, reasons = is_degraded(agg)
    assert degraded
    assert any("judge" in r for r in reasons)


def test_is_degraded_stub():
    agg = {"judge_failure_rate": 0.0, "stub_rate": 0.2, "n_stub": 2,
           "n_judge_attempted": 0, "n_judge_returned": 0, "n_items": 10}
    degraded, reasons = is_degraded(agg)
    assert degraded
    assert any("stub" in r for r in reasons)


def test_is_degraded_healthy():
    agg = {"judge_failure_rate": 0.0, "stub_rate": 0.0, "n_stub": 0,
           "n_judge_attempted": 5, "n_judge_returned": 5, "n_items": 10}
    degraded, reasons = is_degraded(agg)
    assert not degraded
    assert reasons == []


def test_aggregate_zero_items():
    agg = aggregate([])
    assert agg["n_items"] == 0
    assert agg["stub_rate"] == 0.0
    assert agg["judge_failure_rate"] == 0.0
