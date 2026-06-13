import pytest

from gst_rag.compute.engine import (
    interest_section_50,
    itc_reversal_rule_42,
    late_fee_section_47,
)
from gst_rag.compute.route import answer_computation, looks_computational
from gst_rag.query import understand


def test_interest_50():
    r = interest_section_50(100000, 365)  # full year at 18%
    assert r.amount == 18000.0
    assert "Section 50" in r.citation


def test_interest_50_partial():
    r = interest_section_50(100000, 30)
    assert r.amount == round(100000 * 0.18 * 30 / 365, 2)


def test_late_fee_47_cap():
    r = late_fee_section_47(1000)  # 50/day * 1000 = 50000 -> capped 5000
    assert r.amount == 5000.0
    assert "capped" in r.formula


def test_late_fee_47_nil():
    r = late_fee_section_47(10, nil=True)  # 20/day * 10
    assert r.amount == 200.0


def test_reversal_rule42():
    r = itc_reversal_rule_42(common_credit=10000, exempt_turnover=20000, total_turnover=100000)
    assert r.amount == 2000.0


def test_reversal_zero_turnover_raises():
    with pytest.raises(ValueError):
        itc_reversal_rule_42(1000, 100, 0)


def test_route_detects_interest():
    qa = understand("Calculate interest on tax of 1 lakh delayed by 30 days")
    assert looks_computational(qa) is True
    ans = answer_computation(qa)
    assert ans is not None and ans.route == "computation"
    assert "18%" in ans.text


def test_route_defers_when_no_amount():
    qa = understand("How is interest computed for 30 days delay?")  # no principal
    ans = answer_computation(qa)
    assert ans is None  # must defer to retrieval, never guess


def test_non_computational_not_detected():
    qa = understand("What conditions to claim input tax credit?")
    assert looks_computational(qa) is False
