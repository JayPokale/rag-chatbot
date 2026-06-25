"""Fix B: fenced general-knowledge supplement on a grounded answer.
The cited answer must stay the ONLY source of section/rate claims, so the supplement is
dropped whenever the model declines, is stubbed, or leaks a citation/rate."""
import gst_rag.llm.generate as gen
from gst_rag.llm.generate import general_supplement


def _mock(monkeypatch, text, real=True):
    class _LLM:
        is_real = real
        def complete(self, *a, **k):
            return text
    monkeypatch.setattr(gen, "get_llm", lambda: _LLM())


def test_supplement_returns_plain_context(monkeypatch):
    _mock(monkeypatch, "In practice, keep digital copies of invoices; mismatches are the "
                       "most common reason a claim is queried.")
    out = general_supplement("what is ineligible ITC", "ANSWER citing the blocked-credit list")
    assert out.startswith("In practice")


def test_supplement_declines_with_none(monkeypatch):
    _mock(monkeypatch, "NONE")
    assert general_supplement("q", "grounded answer") == ""


def test_supplement_empty_when_stub(monkeypatch):
    _mock(monkeypatch, "anything", real=False)          # no live LLM
    assert general_supplement("q", "grounded answer") == ""


def test_supplement_dropped_on_leaked_section(monkeypatch):
    # model ignored the no-citation rule -> drop the whole note (trust boundary)
    _mock(monkeypatch, "Note that section 17 also interacts with apportionment rules.")
    assert general_supplement("q", "grounded") == ""


def test_supplement_dropped_on_leaked_rate(monkeypatch):
    _mock(monkeypatch, "Most such supplies are taxed at 18% in practice.")
    assert general_supplement("q", "grounded") == ""


def test_supplement_allows_plain_prose_with_numbers_words(monkeypatch):
    # a bare word like "three" or "two" must NOT trip the citation guard
    _mock(monkeypatch, "Keep the two parties' records aligned to avoid disputes later.")
    assert general_supplement("q", "grounded").startswith("Keep the two")
