"""Tests for the complexity gate (adaptive-compute dispatcher)."""
from gst_rag.query import understand
from gst_rag.query.complexity import complexity_signals, complexity_score, is_complex, tier


def test_simple_single_provision():
    qa = understand("What conditions must be satisfied to claim input tax credit?")
    assert tier(qa) == "simple"
    assert not is_complex(qa)


def test_complex_multi_provision_relational():
    qa = understand("How does section 16 interact with Rule 42 for input tax credit?")
    sigs = complexity_signals(qa)
    assert "multi_provision" in sigs and "relational" in sigs
    assert is_complex(qa) and tier(qa) == "complex"


def test_complex_conditional_multi_intent():
    qa = understand("Is ITC available if a car is used 60% for business, and also what is the reversal amount?")
    assert complexity_score(qa) >= 2
    assert is_complex(qa)


def test_bare_topic_is_simple():
    qa = understand("input tax credit")
    assert tier(qa) == "simple"  # bare topic -> handled by clarify upstream, not complex


def test_threshold_respected():
    qa = understand("How does section 16 relate to Rule 42?")  # multi_provision + relational = 2
    assert is_complex(qa, threshold=2) is True
    assert is_complex(qa, threshold=5) is False
