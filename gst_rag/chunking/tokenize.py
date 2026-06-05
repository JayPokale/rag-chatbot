"""Token-aware sizing using the real bge-m3 tokenizer.

The splitter used to estimate tokens as words/0.75 — a guess that drifts badly on
legal text (numbered clauses, citations, abbreviations). A chunk estimated at 690
"tokens" can actually be 900 real tokens, so the embedder silently truncates it at
max_length=512 and the tail of a provision is never indexed.

This module loads the actual XLM-RoBERTa SentencePiece tokenizer that bge-m3 uses
and counts real tokens, so chunks fit the embedder window exactly. If transformers
or the cached tokenizer is unavailable, it falls back to the old word estimate so
the pipeline still runs offline.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..logging_utils import get_logger

log = get_logger("tokenize")

_WORDS_PER_TOKEN = 0.75  # legacy fallback only

# bge-m3 reserves 2 slots for <s>/</s>; keep a margin for the breadcrumb prefix we
# prepend to each child chunk so the real content never crosses the embed window.
_SPECIAL_MARGIN = 8


@lru_cache(maxsize=1)
def get_tokenizer():
    """The bge-m3 tokenizer, or None if unavailable (offline/no transformers)."""
    try:
        from transformers import AutoTokenizer

        # Loads from the local HF cache populated by the embedder download; no
        # network needed once bge-m3 has been fetched once.
        tok = AutoTokenizer.from_pretrained(get_settings().embed_model)
        log.info("token-aware sizing on (%s tokenizer)", get_settings().embed_model)
        return tok
    except Exception as e:  # pragma: no cover - depends on env
        log.warning("tokenizer unavailable, using word estimate: %s", e)
        return None


def count_tokens(text: str) -> int:
    tok = get_tokenizer()
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False))
    return int(len(text.split()) / _WORDS_PER_TOKEN)


def embed_window() -> int:
    """The embedder's max_length (EMBED_MAX_LENGTH), default 512."""
    return int(os.getenv("EMBED_MAX_LENGTH", "512"))


def effective_max_tokens(configured: int) -> int:
    """Cap the configured chunk budget at the embed window minus margin.

    Prevents the silent-truncation mismatch: pipeline.yaml may say max_tokens=700
    while the embedder only encodes 512. The real ceiling is the smaller of the two.
    """
    ceiling = embed_window() - _SPECIAL_MARGIN
    return max(64, min(configured, ceiling))
