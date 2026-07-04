"""Concept -> provision anchoring (query/understanding._CONCEPT_PROVISION)."""
import pytest

from gst_rag.query.understanding import understand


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


@pytest.mark.parametrize("query", [
    "Can I claim ITC on a car bought for my business?",
    "input tax credit on motor vehicles",
    "Is ITC available on the purchase of an automobile?",
])
def test_motor_vehicle_paraphrase_anchors_17_5(query):
    """'ITC on a car' paraphrases never say 'blocked'; the cross-encoder scores them
    ~0.09 against the statutory 'motor vehicles … seating capacity' text (measured:
    conf 0.20 -> fallback). The anchor points retrieval at §17(5) directly."""
    assert "17(5)" in understand(query).sections


def test_plain_car_question_not_anchored():
    # a car question with no credit ask must NOT be dragged to §17(5)
    qa = understand("what is the GST rate on cars?")
    assert "17(5)" not in qa.sections
