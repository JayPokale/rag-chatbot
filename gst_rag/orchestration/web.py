"""Official-domain web tool (Tier-2). DISABLED by default and provider-less, so it is a
safe no-op until both `orchestration.web_enabled` is set AND a real search/fetch provider
is registered via `set_provider`. Two hard guards keep a legal bot defensible:

  1. ALLOWLIST — results are only ever accepted from official GST domains (CBIC / GST
     portal / PIB). Open-web SEO content (ClearTax, forums) is rejected. Defence in depth:
     the provider is asked to honour the allowlist AND every result is re-checked here.
  2. INJECTION SCAN — fetched page text is run through the same security scan as user
     input before it can reach the LLM (a fetched page is untrusted content).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import urlparse

from ..config import get_settings
from ..logging_utils import get_logger

log = get_logger("orchestration.web")

# Official GST sources only. Anything else is dropped — this is the whole point.
OFFICIAL_DOMAINS_DEFAULT = [
    "cbic-gst.gov.in",
    "gst.gov.in",
    "cbic.gov.in",
    "gstcouncil.gov.in",
    "pib.gov.in",
]


@dataclass
class WebResult:
    text: str
    url: str
    fetched_at: str


# A provider is `fn(query, allowlist) -> Optional[WebResult]`. None until a real one is
# registered (keeps the tool a safe no-op by default). Injected, never imported, so the
# package has zero hard dependency on any search SDK.
_PROVIDER: Optional[Callable[[str, list[str]], Optional[WebResult]]] = None


def set_provider(fn: Optional[Callable[[str, list[str]], Optional[WebResult]]]) -> None:
    """Register (or clear, with None) the search/fetch backend. Tests inject a fake;
    production wires a real official-domain search client here."""
    global _PROVIDER
    _PROVIDER = fn


def web_enabled() -> bool:
    return bool(get_settings().p("orchestration", "web_enabled", default=False))


def internet_fallback_enabled() -> bool:
    """Tier-2.5: open-web (no allowlist) search between the official tier and pure model
    memory. Off by default in code; production turns it on in configs/pipeline.yaml."""
    return bool(get_settings().p("orchestration", "internet_fallback_enabled", default=False))


def _allowlist() -> list[str]:
    return list(get_settings().p("orchestration", "web_allowlist", default=OFFICIAL_DOMAINS_DEFAULT))


def is_official(url: str) -> bool:
    """True only when the URL's host is, or is a subdomain of, an allowlisted official
    domain. 'gst.gov.in.evil.com' is correctly rejected (suffix match on a dotted boundary)."""
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in _allowlist())


def search_official(query: str) -> Optional[WebResult]:
    """Search/fetch from official GST domains only. Returns None when the tool is disabled,
    no provider is registered, the result isn't from an allowlisted domain, or the text is
    empty — in every such case the caller falls back to general knowledge."""
    if not web_enabled() or _PROVIDER is None:
        return None
    try:
        res = _PROVIDER(query, _allowlist())
    except Exception as e:  # a flaky search backend must never break the pipeline
        log.warning("web provider error (%s); skipping web tier", e)
        return None
    if res is None or not (res.text or "").strip():
        return None
    if not is_official(res.url):                       # defence in depth vs a misbehaving provider
        log.warning("web result %s not in allowlist; dropping", res.url)
        return None
    # fetched page text is untrusted -> scan for prompt-injection before it reaches the LLM
    from ..query.security import scan_input

    clean, _ = scan_input(res.text)
    return WebResult(text=clean, url=res.url, fetched_at=res.fetched_at)


def search_internet(query: str) -> Optional[WebResult]:
    """Open-web search — NO domain allowlist. Fires only after the official tier failed,
    as the last stop before answering from model memory. Same injected provider (an empty
    allowlist tells it to search the whole web) and the same injection scan; what changes
    is the labelling upstream: these answers ship under an explicit 'from the internet /
    unofficial' banner so the user can weigh them accordingly."""
    if not internet_fallback_enabled() or _PROVIDER is None:
        return None
    try:
        res = _PROVIDER(query, [])                 # empty allowlist = unrestricted search
    except Exception as e:  # a flaky search backend must never break the pipeline
        log.warning("open-web provider error (%s); skipping internet tier", e)
        return None
    if res is None or not (res.text or "").strip():
        return None
    from ..query.security import scan_input

    clean, _ = scan_input(res.text)
    return WebResult(text=clean, url=res.url, fetched_at=res.fetched_at)
