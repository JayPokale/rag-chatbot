"""Multi-turn condense: must NOT rewrite a self-contained question into the prior one
(the 2026-07-06 bug where a credit-note question was served the previous answer)."""
import gst_rag.query.condense as c


def test_self_contained_question_not_rewritten():
    # a full legal question with its own section/topic — a stray "it" must not trigger a
    # history rewrite (that's what hijacked it into the previous question).
    q = ("Under which section of the CGST Act can a registered person issue a credit note? "
         "What are the conditions and the time limit for reporting it in GST returns?")
    assert c._needs_context(q) is False


def test_terse_followup_needs_context():
    assert c._needs_context("what about for trucks?") is True
    assert c._needs_context("and the conditions?") is True


def test_no_history_returns_raw():
    q = "conditions for input tax credit"
    assert c.condense(q, None) == q
    assert c.condense(q, []) == q


def test_anti_hijack_guard_rejects_unrelated_rewrite(monkeypatch):
    # the LLM answers the PRIOR question (rewrite shares almost nothing with the follow-up):
    # the guard must keep the raw query rather than ship the hijacked rewrite.
    monkeypatch.setattr(c, "_needs_context", lambda q: True)
    monkeypatch.setattr(
        c, "get_llm",
        lambda: type("L", (), {"complete": staticmethod(
            lambda *a, **k: "What is the time of supply for goods under reverse charge?")})(),
    )
    follow = "and the time limit to report a credit note?"
    out = c.condense(follow, [{"role": "user", "content": "time of supply?"}])
    assert out == follow            # unrelated rewrite rejected


def test_valid_rewrite_kept(monkeypatch):
    monkeypatch.setattr(c, "_needs_context", lambda q: True)
    monkeypatch.setattr(
        c, "get_llm",
        lambda: type("L", (), {"complete": staticmethod(
            lambda *a, **k: "What conditions apply to claiming input tax credit on trucks?")})(),
    )
    follow = "what about the conditions for trucks?"
    out = c.condense(follow, [{"role": "user", "content": "input tax credit conditions?"}])
    assert "trucks" in out.lower() and "conditions" in out.lower()
