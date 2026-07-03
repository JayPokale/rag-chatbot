"""Phase 1 answer-quality fixes: concept->provision anchoring + unsourced-specifics flag."""
import pytest

from gst_rag.query.understanding import understand
from gst_rag.pipeline import _flag_unsourced_specifics, _SPECIFICS_WARNING


@pytest.mark.parametrize("query,section", [
    ("What is TDS under GST?", "51"),
    ("explain TCS provisions", "52"),
    ("Who is NRTP?", "27"),
    ("timelimit to issue credit note against b2b invoice", "34"),
    ("which return composite taxpayer need to file", "10"),
    ("Types of Refunds under GST", "54"),
    ("what are the due dates for all GST returns?", "39"),
    ("what is the threshold limit for registering under GST?", "22"),
])
def test_concept_anchors_governing_section(query, section):
    """Each formerly-`general` question now anchors its governing provision, so
    named_provision_fetch + the confidence floor can rescue it from the parametric
    fallback."""
    qa = understand(query)
    assert section in qa.sections


def test_existing_itc_anchor_preserved():
    qa = understand("explain about Ineligible ITC")
    assert "17(5)" in qa.sections


def test_unsourced_specifics_flagged():
    body = "You should refer to Section 999 and file GSTR-42."
    out = _flag_unsourced_specifics(body)
    assert out.endswith(_SPECIFICS_WARNING)


def test_no_specifics_untouched():
    body = "GST is an indirect tax on the supply of goods and services."
    assert _flag_unsourced_specifics(body) == body
