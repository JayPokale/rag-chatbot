"""Tier-2 orchestration: an explicit escalation chain over tools.

When grounded retrieval (or rate lookup) can't answer, the orchestrator decides the next
tool: official-domain web lookup -> open-internet lookup -> general knowledge. Internet
referencing is ON by default: `orchestration.web_enabled` / `internet_fallback_enabled`
are true in configs/pipeline.yaml and a real provider is auto-registered on import (set
GST_WEB_PROVIDER=off to disable, e.g. in offline/test runs). The allowlist + injection-
scan guards still gate every official result; open-web results are junk-filtered,
injection-scanned, and labelled route="internet" with an unofficial-source disclaimer.
"""
import os

from .orchestrator import gather_web, orchestrate_fallback, wants_fresh_facts
from .providers import default_web_provider
from .web import (
    WebResult,
    internet_fallback_enabled,
    is_official,
    search_internet,
    search_official,
    set_provider,
    web_enabled,
)

# Wire the default official-domain provider so the web tier actually works out of the box.
# Opt out with GST_WEB_PROVIDER=off (tests/offline) — they override via set_provider anyway.
if os.getenv("GST_WEB_PROVIDER", "").lower() != "off":
    set_provider(default_web_provider)

__all__ = [
    "gather_web",
    "orchestrate_fallback",
    "wants_fresh_facts",
    "WebResult",
    "internet_fallback_enabled",
    "is_official",
    "search_internet",
    "search_official",
    "set_provider",
    "web_enabled",
    "default_web_provider",
]
