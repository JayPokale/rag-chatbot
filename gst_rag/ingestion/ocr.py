"""Pluggable, cached OCR backend.

Two failure modes wreck PDF ingestion: image-only pages (no text layer) and a
*corrupt* text layer (mojibake ligatures like "cBEC-20/l 6/05/202 I"). The parser
detects both and asks this module to OCR only the bad pages.

Engine is auto-detected, best-first: Surya (GPU, layout-aware, best on legal docs)
-> PaddleOCR -> EasyOCR -> Tesseract. Whatever is importable wins; set OCR_ENGINE to
force one, or OCR_ENGINE=none to disable. Nothing installed -> returns nothing and
the parser keeps the native text (degrades, never crashes).

Results are cached on disk per (file-hash, page, engine), so the slow OCR pass runs
once and re-ingests are free.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from importlib import util as _util
from pathlib import Path
from typing import Optional

from ..config import ROOT
from ..logging_utils import get_logger

log = get_logger("ocr")

_CACHE_PATH = ROOT / "data" / ".ocr_cache.json"
_PREF = ["surya", "paddleocr", "easyocr", "tesseract"]
_MODULE = {"surya": "surya", "paddleocr": "paddleocr", "easyocr": "easyocr", "tesseract": "pytesseract"}
_OCR_DPI = int(os.getenv("OCR_DPI", "300"))   # 300 dpi >> the old 200 for OCR quality


def _available(name: str) -> bool:
    try:
        return _util.find_spec(_MODULE[name]) is not None
    except Exception:
        return False


@lru_cache(maxsize=1)
def engine() -> Optional[str]:
    forced = os.getenv("OCR_ENGINE", "").strip().lower()
    if forced in ("none", "off"):
        return None
    order = [forced] if forced in _PREF else _PREF
    for name in order:
        if _available(name):
            log.info("OCR engine = %s", name)
            return name
    log.warning("no OCR engine installed (tesseract/easyocr/paddleocr/surya) — scanned pages will be skipped")
    return None


# --- cache -----------------------------------------------------------------
def _load_cache() -> dict[str, str]:
    try:
        return json.loads(_CACHE_PATH.read_text())
    except Exception:
        return {}


def _save_cache(cache: dict[str, str]) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(json.dumps(cache))
    except Exception as e:  # pragma: no cover
        log.warning("ocr cache save failed: %s", e)


# --- page rendering --------------------------------------------------------
def _render(path: Path, indices: list[int]) -> dict[int, bytes]:
    import fitz

    doc = fitz.open(path)
    out: dict[int, bytes] = {}
    for i in indices:
        if 0 <= i < doc.page_count:
            pix = doc[i].get_pixmap(dpi=_OCR_DPI)
            out[i] = pix.tobytes("png")
    return out


def _pil(b: bytes):
    import io

    from PIL import Image

    return Image.open(io.BytesIO(b)).convert("RGB")


# --- engine runners (each guarded; raise -> caller falls back) -------------
def _run_tesseract(images: dict[int, bytes]) -> dict[int, str]:
    import pytesseract

    # Each pytesseract call shells out to a separate single-threaded `tesseract`
    # process, so a thread pool parallelises pages across CPU cores cleanly.
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # 1 thread/process, we fan out at page level
    workers = int(os.getenv("OCR_WORKERS", str(min(8, (os.cpu_count() or 4)))))
    if workers <= 1 or len(images) <= 1:
        return {i: pytesseract.image_to_string(_pil(b)) for i, b in images.items()}
    from concurrent.futures import ThreadPoolExecutor

    def _one(item):
        i, b = item
        return i, pytesseract.image_to_string(_pil(b))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(_one, images.items()))


@lru_cache(maxsize=1)
def _easy_reader():
    import easyocr

    gpu = False
    try:
        import torch

        gpu = torch.cuda.is_available()
    except Exception:
        pass
    return easyocr.Reader(["en"], gpu=gpu)


def _run_easyocr(images: dict[int, bytes]) -> dict[int, str]:
    import numpy as np

    reader = _easy_reader()
    out = {}
    for i, b in images.items():
        lines = reader.readtext(np.array(_pil(b)), detail=0, paragraph=True)
        out[i] = "\n".join(lines)
    return out


@lru_cache(maxsize=1)
def _paddle():
    from paddleocr import PaddleOCR

    use_gpu = False
    try:
        import torch

        use_gpu = torch.cuda.is_available()
    except Exception:
        pass
    return PaddleOCR(use_angle_cls=True, lang="en", show_log=False, use_gpu=use_gpu)


def _run_paddle(images: dict[int, bytes]) -> dict[int, str]:
    import numpy as np

    ocr = _paddle()
    out = {}
    for i, b in images.items():
        res = ocr.ocr(np.array(_pil(b)))
        lines = []
        for page in res or []:
            for line in page or []:
                try:
                    lines.append(line[1][0])
                except Exception:
                    pass
        out[i] = "\n".join(lines)
    return out


def _run_surya(images: dict[int, bytes]) -> dict[int, str]:
    # Surya's API has shifted across versions; use the recent predictor interface
    # and let any mismatch raise so the caller falls back to another engine.
    from surya.detection import DetectionPredictor
    from surya.recognition import RecognitionPredictor

    det = DetectionPredictor()
    rec = RecognitionPredictor()
    idx = list(images.keys())
    pils = [_pil(images[i]) for i in idx]
    preds = rec(pils, [["en"]] * len(pils), det)
    out = {}
    for i, pred in zip(idx, preds):
        out[i] = "\n".join(line.text for line in pred.text_lines)
    return out


_RUNNERS = {
    "tesseract": _run_tesseract,
    "easyocr": _run_easyocr,
    "paddleocr": _run_paddle,
    "surya": _run_surya,
}


# --- public ----------------------------------------------------------------
def ocr_pages(path: Path, indices: list[int]) -> dict[int, str]:
    """OCR the given page indices; return {index: text}. Cached per page+engine."""
    eng = engine()
    if not eng or not indices:
        return {}
    fh = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cache = _load_cache()
    out: dict[int, str] = {}
    todo: list[int] = []
    for i in indices:
        key = f"{fh}:{i}:{eng}"
        if key in cache:
            out[i] = cache[key]
        else:
            todo.append(i)
    if todo:
        try:
            images = _render(path, todo)
            texts = _RUNNERS[eng](images)
        except Exception as e:
            log.error("OCR (%s) failed on %s: %s", eng, path.name, e)
            return out
        for i, text in texts.items():
            out[i] = text
            cache[f"{fh}:{i}:{eng}"] = text
        _save_cache(cache)
        log.info("OCR (%s) %s: %d pages", eng, path.name, len(todo))
    return out
