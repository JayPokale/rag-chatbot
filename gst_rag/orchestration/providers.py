"""Default search/fetch provider for the Tier-2 web tool.

Zero hard SDK dependency: uses httpx (already a project dep) against DuckDuckGo's
HTML endpoint, scoped with `site:` filters to the official-domain allowlist, then
fetches the winning official page and strips it to plain text. Every failure path
(offline, timeout, no official result, empty page) returns None so the orchestrator
degrades cleanly to general knowledge — the tool never breaks the pipeline.

Registered automatically when the orchestration package imports (unless
GST_WEB_PROVIDER=off), so internet referencing is live by default once
`orchestration.web_enabled` is true. The allowlist is still re-checked in
web.search_official; this provider only PRE-filters to pick an official result.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse

from ..logging_utils import get_logger
from .web import WebResult, is_official

log = get_logger("orchestration.providers")

_DDG_HTML = "https://html.duckduckgo.com/html/"
_UA = "Mozilla/5.0 (compatible; GST-RAG/1.0; +official-source-lookup)"
_TIMEOUT = 8.0
_MAX_TEXT = 3000

# DDG result anchors: <a ... class="result__a" href="...">.  The href is often a
# redirect like //duckduckgo.com/l/?uddg=<urlencoded-target> — unwrap it.
_ANCHOR = re.compile(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"', re.I)
_TAG = re.compile(r"<[^>]+>")
_SCRIPT_STYLE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.I | re.S)
_WS = re.compile(r"\s+")


def _unwrap(href: str) -> str:
    """Resolve a DDG redirect href to its real target URL."""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.hostname or "") and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return unquote(target)
    return href


def _site_filter(allowlist: list[str]) -> str:
    return " (" + " OR ".join(f"site:{d}" for d in allowlist) + ")"


def _search(query: str, allowlist: list[str]) -> Optional[str]:
    """Return the first official-domain result URL for the query, or None."""
    import httpx

    q = query.strip() + _site_filter(allowlist)
    r = httpx.post(
        _DDG_HTML, data={"q": q}, headers={"User-Agent": _UA},
        timeout=_TIMEOUT, follow_redirects=True,
    )
    r.raise_for_status()
    for href in _ANCHOR.findall(r.text):
        url = _unwrap(href)
        if is_official(url):                       # pre-filter to an official source
            return url
    return None


def _fetch_text(url: str) -> tuple[str, str]:
    """Fetch a page and strip it to plain text. Returns (text, final_url)."""
    import httpx

    r = httpx.get(
        url, headers={"User-Agent": _UA}, timeout=_TIMEOUT, follow_redirects=True,
    )
    r.raise_for_status()
    html = _SCRIPT_STYLE.sub(" ", r.text)
    text = _WS.sub(" ", _TAG.sub(" ", html)).strip()
    return text[:_MAX_TEXT], str(r.url)


def default_web_provider(query: str, allowlist: list[str]) -> Optional[WebResult]:
    """Search official GST domains, fetch the top hit, return its text. None on any
    failure (offline, timeout, no official result, empty page) so the caller falls
    back to general knowledge."""
    try:
        url = _search(query, allowlist)
        if not url:
            return None
        text, final_url = _fetch_text(url)
        if not text.strip():
            return None
        if not is_official(final_url):             # a redirect could leave the allowlist
            return None
        return WebResult(text=text, url=final_url, fetched_at=date.today().isoformat())
    except Exception as e:                          # network/parse error -> degrade, never raise
        log.warning("default web provider failed (%s); skipping web tier", e)
        return None
