"""Parse raw GST docs -> clean structured text.

Per-page quality gate: pages with no text layer (scanned) OR a corrupt one
(mojibake ligatures like "cBEC-20/l 6/05/202 I") are re-OCR'd via ingestion.ocr,
and the OCR text replaces the bad page only when it is actually richer. Good native
pages are never touched, so this never degrades the docs that already parse cleanly.
"""
from __future__ import annotations

from pathlib import Path

from ..logging_utils import get_logger
from .ocr import ocr_pages

log = get_logger("parser")

# chars that almost never occur in clean English legal text but litter a corrupt
# PDF text layer (wrong CMap / ligature mis-mapping) and the Unicode replacement char
_MOJIBAKE = set("£¢¬©®°±µ¶·¤¥§�")


def _page_quality_bad(text: str) -> bool:
    """True if a page's native text is missing or garbled and should be OCR'd."""
    t = text.strip()
    if len(t) < 25:
        return True                      # image-only / near-empty page
    n = len(t)
    if sum(t.count(c) for c in _MOJIBAKE) / n > 0.01:
        return True                      # corrupt text layer (mojibake-heavy)
    if sum(c.isalpha() for c in t) / n < 0.45:
        return True                      # symbol/garbage heavy
    toks = t.split()
    if toks:
        junk = sum(1 for w in toks if len(w) == 1 and w.lower() not in "ai0123456789")
        if junk / len(toks) > 0.30:
            return True                  # many stray single chars = OCR-layer noise
    return False


def parse_pdf(path: Path) -> str:
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(path)
        native = [p.get_text("text") for p in doc]
    except Exception as e:
        log.warning("pymupdf failed (%s); OCR whole document", e)
        try:
            import fitz

            count = fitz.open(path).page_count
        except Exception:
            return ""
        oc = ocr_pages(path, list(range(count)))
        return "\n".join(oc.get(i, "") for i in range(count)).strip()

    bad = [i for i, t in enumerate(native) if _page_quality_bad(t)]
    if not bad:
        return "\n".join(native).strip()

    oc = ocr_pages(path, bad)
    if not oc:
        # no OCR engine available: keep native text so the doc isn't lost entirely
        merged = "\n".join(native).strip()
        log.info("%s: %d/%d pages low-quality, no OCR engine — using native text",
                 path.name, len(bad), len(native))
        return merged

    merged, replaced = [], 0
    for i, t in enumerate(native):
        o = oc.get(i, "")
        if i in bad and len(o.strip()) > len(t.strip()):
            merged.append(o)
            replaced += 1
        else:
            merged.append(t)
    log.info("%s: OCR replaced %d/%d pages", path.name, replaced, len(native))
    return "\n".join(merged).strip()


def parse_html(path: Path) -> str:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(path.read_text(errors="ignore"), "lxml")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text("\n", strip=True)
    except Exception:
        return path.read_text(errors="ignore")


def parse(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pdf":
        return parse_pdf(path)
    if suf in (".html", ".htm"):
        return parse_html(path)
    return path.read_text(errors="ignore")  # txt/md
