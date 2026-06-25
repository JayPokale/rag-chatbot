"""Tier-2 orchestration: an explicit escalation chain over tools.

When grounded retrieval (or rate lookup) can't answer, the orchestrator decides the next
tool: official-domain web lookup (recency/fact queries) -> general knowledge. Internet
referencing is ON by default: `orchestration.web_enabled` is true and a real official-
domain provider is auto-registered on import (set GST_WEB_PROVIDER=off to disable, e.g.
in offline/test runs). The allowlist + injection-scan guards still gate every result.
"""
import os

from .orchestrator import orchestrate_fallback, wants_fresh_facts
from .providers import default_web_provider
from .web import WebResult, is_official, search_official, set_provider, web_enabled

# Wire the default official-domain provider so the web tier actually works out of the box.
# Opt out with GST_WEB_PROVIDER=off (tests/offline) — they override via set_provider anyway.
if os.getenv("GST_WEB_PROVIDER", "").lower() != "off":
    set_provider(default_web_provider)

__all__ = [
    "orchestrate_fallback",
    "wants_fresh_facts",
    "WebResult",
    "is_official",
    "search_official",
    "set_provider",
    "web_enabled",
    "default_web_provider",
]
