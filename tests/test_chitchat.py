from gst_rag.query.chitchat import is_chitchat, looks_conversational, chitchat_reply
from gst_rag.query.condense import _needs_context
from gst_rag.query.router import route, Route
from gst_rag.query.understanding import understand
from gst_rag.pipeline import answer_query


def test_greetings_are_chitchat():
    for m in ["Hello", "hi", "Hey there", "good morning", "namaste"]:
        assert is_chitchat(m), m


def test_thanks_and_bye_are_chitchat():
    for m in ["thanks", "thank you!", "ok cool", "bye", "good night"]:
        assert is_chitchat(m), m


def test_meta_questions_are_chitchat():
    for m in ["who are you", "what can you do", "how does this work", "help"]:
        assert is_chitchat(m), m


def test_gst_questions_are_not_chitchat():
    for m in ["What is ITC?", "GST rate on cement", "thanks, now explain section 16",
              "hello, what is input tax credit"]:
        assert not is_chitchat(m), m


def test_empty_is_chitchat():
    assert is_chitchat("")
    assert is_chitchat("   ")


def test_router_sends_chitchat():
    assert route(understand("Hello")) == Route.chitchat
    assert route(understand("What is ITC?")) != Route.chitchat


def test_needs_context_decision():
    assert _needs_context("what about trucks?")          # elision
    assert _needs_context("and the conditions?")         # elision
    assert _needs_context("for SUVs?")                   # terse fragment
    assert not _needs_context("Hello")                   # social
    assert not _needs_context("What is the GST rate on cement HSN 2523?")  # self-contained


def test_chitchat_reply_offline_is_friendly():
    # offline -> LLM stub -> deterministic fallback; never empty, never STUB marker
    out = chitchat_reply("Hello")
    assert out
    assert "[STUB" not in out


def test_answer_query_hello_not_abstain():
    ans = answer_query("Hello")
    assert ans.route == "chitchat"
    assert not ans.abstained
    assert ans.text
    assert "[STUB" not in ans.text
    assert "Insufficient" not in ans.text
