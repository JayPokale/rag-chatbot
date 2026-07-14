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


def test_strip_think_orphan_close():
    """vLLM's Qwen template PREFILLS '<think>' into the prompt when thinking is on,
    so the completion arrives tagless at the front: 'reasoning…</think>answer'.
    This exact shape shipped a full chain-of-thought to a tester (2026-07-13)."""
    assert _strip_think("Here's a thinking process: blah.</think>Answer.") == "Answer."
    assert _strip_think("reasoning only</think>") == ""


def _gen(tokens, finish=None):
    """Token generator whose return value (finish_reason) lands in StopIteration,
    mirroring _post_stream's contract."""
    yield from tokens
    return finish


def test_iter_answer_tokens_suppresses_prefilled_reasoning():
    from gst_rag.llm.client import _iter_answer_tokens

    toks = ["step 1 ", "step 2</think>\n", "Ans", "wer."]
    assert "".join(_iter_answer_tokens(_gen(toks, "stop"))) == "Answer."


def test_iter_answer_tokens_drops_truncated_reasoning():
    # budget died mid-reasoning (finish=length, no </think>): blank beats leaked CoT
    from gst_rag.llm.client import _iter_answer_tokens

    toks = ["Here's a thinking process: ", "analyze the question", " …I'll refine"]
    assert "".join(_iter_answer_tokens(_gen(toks, "length"))) == ""


def test_iter_answer_tokens_flushes_parser_mode_answer():
    # reasoning-parser endpoints put the trace in .reasoning_content; .content is a
    # pure tagless answer -> flushed whole at stream end, not dropped
    from gst_rag.llm.client import _iter_answer_tokens

    toks = ["The threshold ", "is unchanged."]
    assert "".join(_iter_answer_tokens(_gen(toks, "stop"))) == "The threshold is unchanged."


def test_iter_answer_tokens_handles_fully_tagged_output():
    from gst_rag.llm.client import _iter_answer_tokens

    toks = ["<think>chain", " of thought</think>", "Hi", " there"]
    assert "".join(_iter_answer_tokens(_gen(toks, "stop"))) == "Hi there"


# --- emit_think: live reasoning side-channel ('think'/'answer' tuples) ----------

def _split(items):
    items = list(items)   # materialise: two joins over a generator = empty second pass
    think = "".join(t for k, t in items if k == "think")
    answer = "".join(t for k, t in items if k == "answer")
    return think, answer


def test_emit_think_surfaces_reasoning_and_keeps_answer_identical():
    from gst_rag.llm.client import _iter_answer_tokens

    toks = ["step 1 ", "step 2</think>\n", "Ans", "wer."]
    think, answer = _split(_iter_answer_tokens(_gen(toks, "stop"), emit_think=True))
    assert answer == "Answer."                       # byte-identical to emit_think=False
    assert think == "step 1 step 2"                  # trace surfaced, tag excluded

    # think items must arrive BEFORE the stream ends (live, not flushed at the end)
    items = []
    gen = _iter_answer_tokens(_gen(toks, "stop"), emit_think=True)
    items.append(next(gen))
    assert items[0][0] == "think"                    # first token already surfaced


def test_emit_think_holdback_never_leaks_split_close_tag():
    from gst_rag.llm.client import _iter_answer_tokens

    # '</think>' split across three tokens: no fragment of it may hit the think channel
    toks = ["reasoning</th", "ink", ">Answer."]
    think, answer = _split(_iter_answer_tokens(_gen(toks, "stop"), emit_think=True))
    assert answer == "Answer."
    assert think == "reasoning"


def test_emit_think_truncated_reasoning_still_drops_answer():
    from gst_rag.llm.client import _iter_answer_tokens

    # budget died mid-reasoning: the trace streamed live (that's the point), but the
    # ANSWER channel stays empty — nothing to save, nothing leaks into the final text
    toks = ["Here's a thinking process: ", "analyze the question"]
    think, answer = _split(_iter_answer_tokens(_gen(toks, "length"), emit_think=True))
    assert answer == ""
    assert think.startswith("Here's a thinking process")


def test_emit_think_parser_mode_flushes_as_answer():
    from gst_rag.llm.client import _iter_answer_tokens

    # reasoning-parser endpoint: .content is pure answer, no tag ever arrives ->
    # the end-of-stream flush must land on the ANSWER channel
    toks = ["The threshold ", "is unchanged."]
    _, answer = _split(_iter_answer_tokens(_gen(toks, "stop"), emit_think=True))
    assert answer == "The threshold is unchanged."


def test_stream_retries_without_thinking_when_reasoning_eats_budget(monkeypatch):
    """finish='length' with no '</think>' -> zero answer tokens -> the card used to
    ship BLANK (staging 2026-07-14). stream() must retry once with thinking forced
    off on both levers and stream the retry as the answer."""
    calls = []

    def fake_post_stream(base_url, api_key, model, msgs, temperature, max_tokens,
                         reasoning_effort=None, verify=True, think_override=None):
        calls.append({"msgs": msgs, "think_override": think_override,
                      "reasoning_effort": reasoning_effort})
        if len(calls) == 1:
            return _gen(["reasoning that never ", "closes the tag"], "length")
        return _gen(["Deemed exports ", "are covered."], "stop")

    monkeypatch.setattr(LLMClient, "_post_stream", staticmethod(fake_post_stream))
    monkeypatch.setattr(LLMClient, "_model_id", lambda self, m: "Qwen/Qwen3.6-27B-FP8")
    c = LLMClient()
    c._real = True
    tok = set_thinking(True)
    try:
        think, answer = _split(c.stream("q", emit_think=True))
    finally:
        reset_thinking(tok)
    assert answer == "Deemed exports are covered."
    assert think.startswith("reasoning that never")   # attempt 1's trace still surfaced
    assert len(calls) == 2
    assert calls[1]["think_override"] is False        # native lever forced off
    assert calls[1]["msgs"][-1]["content"].strip().endswith("/no_think")  # directive too


def test_stream_no_retry_when_thinking_produced_an_answer(monkeypatch):
    calls = []

    def fake_post_stream(base_url, api_key, model, msgs, temperature, max_tokens,
                         reasoning_effort=None, verify=True, think_override=None):
        calls.append(1)
        return _gen(["trace</think>", "Answer."], "stop")

    monkeypatch.setattr(LLMClient, "_post_stream", staticmethod(fake_post_stream))
    monkeypatch.setattr(LLMClient, "_model_id", lambda self, m: "Qwen/Qwen3.6-27B-FP8")
    c = LLMClient()
    c._real = True
    tok = set_thinking(True)
    try:
        _, answer = _split(c.stream("q", emit_think=True))
    finally:
        reset_thinking(tok)
    assert answer == "Answer."
    assert len(calls) == 1                            # no second call on the happy path


def test_complete_retries_without_thinking_on_unterminated_trace(monkeypatch):
    """Non-stream flavour of the same death: vLLM prefilled '<think>', the budget
    died before '</think>', so the body IS the trace and _strip_think passes it
    through untouched. complete() must never return it — retry with thinking off."""
    calls = []

    def fake_post(base_url, api_key, model, msgs, temperature, max_tokens,
                  reasoning_effort=None, verify=True, think_override=None):
        calls.append({"msgs": msgs, "think_override": think_override})
        if len(calls) == 1:
            return "the user asks about deemed exports, so I should first list"
        return "The actual answer."

    monkeypatch.setattr(LLMClient, "_post", staticmethod(fake_post))
    monkeypatch.setattr(LLMClient, "_model_id", lambda self, m: "Qwen/Qwen3.6-27B-FP8")
    c = LLMClient()
    c._real = True
    c._fallbacks = []
    c._cb_open_until = 0.0
    c.base_url = "https://vllm.example.com/v1"        # non-Groq -> tagless guard applies
    tok = set_thinking(True)
    try:
        out = c.complete("q")
    finally:
        reset_thinking(tok)
    assert out == "The actual answer."
    assert len(calls) == 2
    assert calls[1]["think_override"] is False
    assert calls[1]["msgs"][-1]["content"].strip().endswith("/no_think")


def test_thinking_died_shapes():
    from gst_rag.llm.client import _thinking_died

    vllm = "https://vllm.example.com/v1"
    # tagless trace on vLLM (prefilled <think>, truncated) -> died
    assert _thinking_died("step 1: analyze the question", "step 1: analyze the question", vllm)
    # unclosed tagged trace stripping to nothing -> died (any endpoint)
    assert _thinking_died("<think>half a thought", "", "https://api.groq.com/openai/v1")
    # healthy shapes -> not died
    assert not _thinking_died("trace</think>Answer.", "Answer.", vllm)
    assert not _thinking_died("", "", vllm)
    # tagless on Groq is a normal clean answer, never flagged
    assert not _thinking_died("A clean answer.", "A clean answer.", "https://api.groq.com/openai/v1")


def test_stream_stub_respects_emit_think_contract():
    # every stream() exit path must honour the tuple contract, stub included.
    # _real is forced off directly — deriving it from env here would re-enter the
    # lru_cached-Settings/.env trap that broke CI on the model-id test.
    c = LLMClient()
    c._real = False
    items = list(c.stream("q", emit_think=True))
    assert items and all(k == "answer" for k, _ in items)
    plain = list(c.stream("q"))
    assert plain and all(isinstance(t, str) for t in plain)
