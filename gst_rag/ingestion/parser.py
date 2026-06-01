"""Parse raw GST docs -> clean structured text. Layout-aware; OCR fallback for scans."""
from __future__ import annotations

from pathlib import Path

from ..logging_utils import get_logger

log = get_logger("parser")


def parse_pdf(path: Path) -> str:
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(path)
        pages = [p.get_text("text") for p in doc]
        text = "\n".join(pages).strip()
        if len(text) > 50:
            return text
        log.info("PDF %s has little text -> OCR", path.name)
        return _ocr(path)
    except Exception as e:
        log.warning("pymupdf failed (%s); trying OCR", e)
        return _ocr(path)


def _ocr(path: Path) -> str:
    try:
        import fitz
        import pytesseract
        from PIL import Image
        import io

        doc = fitz.open(path)
        out = []
        for p in doc:
            pix = p.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            out.append(pytesseract.image_to_string(img))
        return "\n".join(out)
    except Exception as e:
        log.error("OCR unavailable: %s", e)
        return ""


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
