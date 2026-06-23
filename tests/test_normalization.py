"""Query normalization: bridge user spelling -> corpus spelling.

Users type "DRC 01 / REG 03 / GSTR 01 / u/s 74"; the corpus uses
"DRC-01 / REG-03 / GSTR-1 / section 74". These were the #1 cause of
"the form IS in the index but the bot abstained" failures.
"""
from gst_rag.query.understanding import _expand, understand


def test_form_spacing_maps_to_corpus_spelling():
    assert "DRC-01" in _expand("What is DRC 01?")
    assert "REG-03" in _expand("I applied and got GST REG 03")
    assert "PMT-06" in _expand("pay through PMT 06")
    assert "DRC-07" in _expand("received DRC 07 order")


def test_gstr_leading_zero_and_space():
    assert "GSTR-1" in _expand("What is GStR 01?")          # leading zero + odd case
    assert "GSTR-9" in _expand("late fees for GSTR-09")      # hyphen + leading zero
    assert "GSTR-9C" in _expand("late fees for GSTR 9C")     # space
    assert "GSTR-3B" in _expand("GSTR 3B ineligible ITC")


def test_us_section_rewrite():
    assert "section 74" in _expand("what is u/s74").lower()
    assert "section 9(5)" in _expand("explain u/s 9(5)").lower()


def test_understand_extracts_section_and_normalizes():
    qa = understand("what is u/s74")
    assert "74" in qa.sections                               # entity extraction intact
    assert "section 74" in qa.normalized.lower()             # search text canonicalized


def test_already_correct_spelling_not_broken_or_doubled():
    out = _expand("DRC-01 and REG-03 details")
    assert "DRC-01" in out and "REG-03" in out
    # the canonical token must not be appended a second time
    assert out.count("DRC-01") == 1


def test_plain_word_us_not_misfired():
    # the word "us" (no slash) must NOT become a section reference
    out = _expand("give us 5 examples")
    assert "section 5" not in out.lower()
