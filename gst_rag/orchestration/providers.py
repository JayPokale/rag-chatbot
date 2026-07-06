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

# DuckDuckGo has two scrape-friendly endpoints; the HTML one rate-limits aggressively, so
# we fall back to the lighter `lite` endpoint (different throttle bucket) for resilience.
_DDG_ENDPOINTS = ["https://html.duckduckgo.com/html/", "https://lite.duckduckgo.com/lite/"]
_UA = "Mozilla/5.0 (compatible; GST-RAG/1.0; +official-source-lookup)"
# 5s, not 8: two DDG endpoints + page fetches stack, and the whole web tier runs inside
# the orchestrator's wall-clock budget — a blocked search engine must fail fast.
_TIMEOUT = 5.0
_MAX_TEXT = 3000

# DDG result anchors. The HTML endpoint uses class="result__a"; the lite endpoint uses
# plain <a href> in a results table. Match both, then keep only allowlisted hosts.
_ANCHOR = re.compile(r'<a[^>]+href="([^"]+)"[^>]*>', re.I)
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


# Open-web mode: hosts that never carry a citable GST answer (video/social/Q&A chatter)
# and DDG's own redirect hosts. Everything else on the open web is fair game — the answer
# ships under an explicit "from the internet / unofficial" banner either way.
_OPEN_WEB_SKIP = [
    "duckduckgo.com", "youtube.com", "facebook.com", "instagram.com",
    "x.com", "twitter.com", "pinterest.com", "linkedin.com", "quora.com", "reddit.com",
]


def _skippable(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host or urlparse(url).scheme not in ("http", "https"):
        return True
    return any(host == d or host.endswith("." + d) for d in _OPEN_WEB_SKIP)


def _search_open(query: str, limit: int = 2) -> list[str]:
    """Top open-web candidate URLs for the query (no site: filter), junk hosts skipped.
    Same DDG endpoints and resilience as _search; returns [] when both are down."""
    import httpx

    for endpoint in _DDG_ENDPOINTS:
        try:
            r = httpx.post(
                endpoint, data={"q": query.strip()}, headers={"User-Agent": _UA},
                timeout=_TIMEOUT, follow_redirects=True,
            )
            r.raise_for_status()
        except Exception as e:
            log.debug("DDG endpoint %s failed: %s", endpoint, e)
            continue
        urls: list[str] = []
        for href in _ANCHOR.findall(r.text):
            url = _unwrap(href)
            if _skippable(url) or url in urls:
                continue
            urls.append(url)
            if len(urls) >= limit:
                break
        if urls:
            return urls
    return []


def _search(query: str, allowlist: list[str]) -> Optional[str]:
    """Return the first official-domain result URL for the query, or None. Tries each DDG
    endpoint in turn (the HTML one throttles; the lite one is a separate bucket)."""
    import httpx

    q = query.strip() + _site_filter(allowlist)
    for endpoint in _DDG_ENDPOINTS:
        try:
            r = httpx.post(
                endpoint, data={"q": q}, headers={"User-Agent": _UA},
                timeout=_TIMEOUT, follow_redirects=True,
            )
            r.raise_for_status()
        except Exception as e:
            log.debug("DDG endpoint %s failed: %s", endpoint, e)
            continue
        for href in _ANCHOR.findall(r.text):
            url = _unwrap(href)
            if is_official(url):                   # pre-filter to an official source
                return url
    return None


def _pdf_to_text(data: bytes) -> str:
    """Extract text from a PDF fetched from an official source. Many CBIC circulars /
    notifications (e.g. Circular 92 on free samples) are PDFs; without this the fetcher
    returned raw '%PDF…' bytes and the summariser had nothing to work with."""
    try:
        import fitz  # PyMuPDF (already a project dep)
        doc = fitz.open(stream=data, filetype="pdf")
        parts = []
        for page in doc:
            parts.append(page.get_text())
            if sum(len(p) for p in parts) > _MAX_TEXT * 2:
                break
        return _WS.sub(" ", " ".join(parts)).strip()
    except Exception as e:
        log.warning("PDF text extraction failed: %s", e)
        return ""


def _fetch_text(url: str) -> tuple[str, str]:
    """Fetch a page and strip it to plain text. Handles HTML and PDF (official circulars /
    notifications are often PDFs). Returns (text, final_url)."""
    import httpx

    r = httpx.get(
        url, headers={"User-Agent": _UA}, timeout=_TIMEOUT, follow_redirects=True,
    )
    r.raise_for_status()
    ctype = r.headers.get("content-type", "").lower()
    is_pdf = "application/pdf" in ctype or url.lower().endswith(".pdf") or r.content[:5] == b"%PDF-"
    if is_pdf:
        return _pdf_to_text(r.content)[:_MAX_TEXT], str(r.url)
    html = _SCRIPT_STYLE.sub(" ", r.text)
    text = _WS.sub(" ", _TAG.sub(" ", html)).strip()
    return text[:_MAX_TEXT], str(r.url)


def default_web_provider(query: str, allowlist: list[str]) -> Optional[WebResult]:
    """Search the web, fetch the top hit, return its text. An ALLOWLIST scopes the search
    to official GST domains and re-checks the fetched URL (Tier-2). An EMPTY allowlist is
    open-web mode (Tier-2.5): the top few junk-filtered results are tried in order and the
    first page with real text wins. None on any failure (offline, timeout, no result,
    empty page) so the caller degrades to the next tier."""
    try:
        if allowlist:
            url = _search(query, allowlist)
            if not url:
                return None
            text, final_url = _fetch_text(url)
            if not text.strip():
                return None
            if not is_official(final_url):         # a redirect could leave the allowlist
                return None
            return WebResult(text=text, url=final_url, fetched_at=date.today().isoformat())
        for url in _search_open(query):
            try:
                text, final_url = _fetch_text(url)
            except Exception as e:                  # one dead page must not kill the tier
                log.debug("open-web fetch %s failed: %s", url, e)
                continue
            if text.strip() and not _skippable(final_url):
                return WebResult(text=text, url=final_url, fetched_at=date.today().isoformat())
        return None
    except Exception as e:                          # network/parse error -> degrade, never raise
        log.warning("default web provider failed (%s); skipping web tier", e)
        return None
