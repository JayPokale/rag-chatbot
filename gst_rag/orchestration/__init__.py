"""Tier-2 orchestration: an explicit escalation chain over tools.

When grounded retrieval (or rate lookup) can't answer, the orchestrator decides the next
tool: official-domain web lookup (recency/fact queries) -> general knowledge. The web tool
is OFF by default and has no provider wired, so the default behaviour degrades exactly to
the Tier-1 general fallback — this layer adds the seam without changing default answers.
"""
from .orchestrator import orchestrate_fallback, wants_fresh_facts
from .web import WebResult, is_official, search_official, set_provider, web_enabled

__all__ = [
    "orchestrate_fallback",
    "wants_fresh_facts",
    "WebResult",
    "is_official",
    "search_official",
    "set_provider",
    "web_enabled",
]
