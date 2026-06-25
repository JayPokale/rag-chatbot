"""Shared test fixtures.

Internet referencing is ON by default in prod (orchestration.web_enabled=true) and a real
official-domain provider auto-registers on import. Tests must never touch the live network,
so clear the provider before every test: with no provider, search_official() returns None
and the orchestrator degrades to the general fallback — deterministic and offline. Tests
that exercise the web tier inject their own mock provider explicitly.
"""
import pytest

from gst_rag.orchestration import set_provider


@pytest.fixture(autouse=True)
def _no_live_web_provider():
    set_provider(None)
    yield
    set_provider(None)
