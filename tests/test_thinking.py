"""Extended-thinking (Qwen3.x reasoning) toggle: reasoning_effort + /think directive + strip."""
from gst_rag.llm.client import (
    LLMClient,
    _strip_think,
    reset_thinking,
    set_thinking,
    thinking_on,
)


def test_default_off(monkeypatch):
    monkeypatch.delenv("GST_THINKING", raising=False)
    assert thinking_on() is False


def test_env_default(monkeypatch):
    monkeypatch.delenv("GST_THINKING", raising=False)
    monkeypatch.setenv("GST_THINKING", "on")
    assert thinking_on() is True


def test_per_request_overrides_env(monkeypatch):
    monkeypatch.setenv("GST_THINKING", "on")
    tok = set_thinking(False)
    try:
        assert thinking_on() is False        # explicit request wins over env
    finally:
        reset_thinking(tok)
    assert thinking_on() is True             # back to env after reset


def test_reff_reasoning_model_toggles(monkeypatch):
    monkeypatch.delenv("GST_THINKING", raising=False)
    tok = set_thinking(False)
    try:
        assert LLMClient._reff("Qwen/Qwen3.6-27B-FP8") == "none"   # suppressed
    finally:
        reset_thinking(tok)
    tok = set_thinking(True)
    try:
        assert LLMClient._reff("Qwen/Qwen3.6-27B-FP8") is None     # allowed to think
    finally:
        reset_thinking(tok)
    # non-reasoning model never gets the field
    assert LLMClient._reff("llama-3.3-70b-versatile") is None


def test_directive_appended_for_reasoning_model():
    tok = set_thinking(True)
    try:
        msgs = LLMClient._apply_thinking([{"role": "user", "content": "hi"}], "Qwen/Qwen3.6-27B-FP8")
        assert msgs[-1]["content"].strip().endswith("/think")
    finally:
        reset_thinking(tok)
    tok = set_thinking(False)
    try:
        msgs = LLMClient._apply_thinking([{"role": "user", "content": "hi"}], "Qwen/Qwen3.6-27B-FP8")
        assert msgs[-1]["content"].strip().endswith("/no_think")
        # non-reasoning model: unchanged
        m2 = LLMClient._apply_thinking([{"role": "user", "content": "hi"}], "llama-3.3-70b")
        assert m2[-1]["content"] == "hi"
    finally:
        reset_thinking(tok)


def test_strip_think():
    assert _strip_think("<think>chain</think>Answer.") == "Answer."
    assert _strip_think("<think>cut off mid thought") == ""   # unclosed -> dropped
    assert _strip_think("plain answer") == "plain answer"
