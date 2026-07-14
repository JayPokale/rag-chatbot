"""Tests for the response-quality fixes: as-of range parsing, rate routing for
plural 'rates', and the insufficient-context detector that turns a verbose
non-answer into a clean scoped abstain."""
from datetime import date

from gst_rag.query.understanding import _parse_as_of, understand
from gst_rag.query.router import Route, route
from gst_rag.pipeline import _looks_insufficient


# --- as-of: point-in-time still parses, range/comparison no longer pins a date ---
def test_as_of_point_in_time_parses():
    assert _parse_as_of("ITC conditions as of March 2021") == date(2021, 3, 1)
    assert _parse_as_of("the law as of 2020") == date(2020, 1, 1)


def test_as_of_range_query_returns_none():
    assert _parse_as_of("tax rates in 2017 and what changed since") is None
    assert _parse_as_of("how have ITC rules changed since 2017") is None
    assert _parse_as_of("rates in 2018 up to date") is None


# --- router: 'rates' (plural) now routes to the rate engine ---
def test_router_plural_rates():
    assert route(understand("GST rates on furniture")) == Route.rate
    assert route(understand("what is the rate for cement")) == Route.rate  # singular still


# --- insufficient-context detector: catches declines, not legal negatives ---
def test_insufficient_detects_decline():
    assert _looks_insufficient("The context provided does not mention tax rates in 2017.")
    assert _looks_insufficient("Based on the given context, it is not possible to determine the answer.")
    # insufficiency phrasing (the "what is GST" non-answer that used to ship) -> caught
    assert _looks_insufficient("The provided context is insufficient to define GST.")
    assert _looks_insufficient("Insufficient information to answer this question.")
    assert _looks_insufficient("The sources are inadequate to explain this.")


def test_insufficient_ignores_legal_negative():
    assert not _looks_insufficient("Input tax credit is not available on motor vehicles.")
    assert not _looks_insufficient("To claim ITC, the registered person must possess a tax invoice.")
    # a substantive answer that happens to use "insufficient" about a legal concept
    # must NOT be mistaken for a decline
    assert not _looks_insufficient("A return filed with insufficient tax paid attracts interest under section 50.")


def test_blank_draft_is_insufficient():
    """A thinking run whose budget dies mid-reasoning streams ZERO answer tokens.
    The old `bool(text) and …` guard declared the empty string sufficient and an
    empty card shipped (staging, 2026-07-14) — blank must take the retry/fallback
    chain like any other non-answer."""
    assert _looks_insufficient("")
    assert _looks_insufficient("   \n  ")
