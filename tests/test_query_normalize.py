"""Fix A (typo-tolerant section regex) + fix B (gated LLM query normalizer)."""
import gst_rag.query.normalize as norm
from gst_rag.query.normalize import _looks_messy, _sanitise, normalize_query
from gst_rag.query.understanding import _SECTION, understand


# --- fix A: typo-tolerant section anchoring ---

def test_section_regex_matches_clean_and_typos():
    for q, want in [
        ("section 17(5)", "17(5)"),
        ("sec 73", "73"),
        ("u/s 9(5)", "9(5)"),
        ("secton 17(5)", "17(5)"),      # missing 'i'
        ("sectoin 74", "74"),           # transposed
        ("seciton 16", "16"),           # transposed
    ]:
        m = _SECTION.search(q)
        assert m and m.group(1).upper() == want.upper(), f"{q!r} -> {m and m.group(1)}"


def test_section_regex_no_false_positive_on_english():
    # "second"/"sector"/"secure" + number must NOT be read as a section ref
    for q in ("the second 3 provisos", "sector 9 of the economy", "secure 5 nodes"):
        assert _SECTION.search(q) is None, q


def test_understand_extracts_section_from_typo():
    qa = understand("what is inelgible ITC under secton 17(5)")
    assert "17(5)" in qa.sections


# --- fix B gate: only messy queries trip the LLM ---

def test_gate_trips_on_misspelled_keyword():
    assert _looks_messy("wat is inelgible ITC nd wich secton cover it")   # ineligible/section typos
    assert _looks_messy("how to do registraton")                          # registration


def test_gate_silent_on_clean_query():
    assert not _looks_messy("what is ineligible ITC and which section covers it")
    assert not _looks_messy("explain reverse charge under section 9(5)")
    # ordinary English near-misses must not trip it
    assert not _looks_messy("please tell me about the latest update")


def test_normalize_noop_when_clean(monkeypatch):
    # a clean query must NEVER reach the LLM
    def _boom():
        raise AssertionError("LLM must not be called for a clean query")
    monkeypatch.setattr(norm, "get_llm", _boom)
    q = "what is the value of supply under section 15"
    assert normalize_query(q) == q


def test_normalize_rewrites_messy(monkeypatch):
    class _LLM:
        is_real = True
        def complete(self, *a, **k):
            return "What is ineligible ITC and which section covers it?"
    monkeypatch.setattr(norm, "get_llm", lambda: _LLM())
    out = normalize_query("wat is inelgible ITC nd wich secton cover it")
    assert "ineligible" in out.lower() and out.endswith("?")


def test_normalize_stub_keeps_raw(monkeypatch):
    class _LLM:
        is_real = False                       # stub mode
        def complete(self, *a, **k):
            return "[STUB ANSWER]"
    monkeypatch.setattr(norm, "get_llm", lambda: _LLM())
    raw = "wat is inelgible ITC"
    assert normalize_query(raw) == raw        # no live LLM -> unchanged


# --- fix B sanitiser: reject an answer-instead-of-correction ---

def test_sanitise_strips_label_and_quotes():
    assert _sanitise('Corrected: "What is GST?"', "wat is gst") == "What is GST?"


def test_sanitise_rejects_long_answer():
    raw = "wat is gst"
    answer = "GST is a destination-based indirect tax levied on the supply of goods and services across India, " * 2
    assert _sanitise(answer, raw) == raw      # too long -> treated as an answer, keep raw
