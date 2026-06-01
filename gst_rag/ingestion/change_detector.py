"""Detect amendments/supersession when a new notification arrives.

If a new doc supersedes an existing one (same section/notification family, later
effective date), mark the old version inactive and link supersedes/superseded_by.
This is how knowledge updates WITHOUT retraining — only store state changes.
"""
from __future__ import annotations

from ..logging_utils import get_logger
from ..schema import DocMeta

log = get_logger("change_detector")


def find_superseded(new: DocMeta, existing: list[DocMeta]) -> list[DocMeta]:
    """Return existing docs the `new` doc supersedes."""
    superseded = []
    for old in existing:
        if old.doc_id == new.doc_id:
            continue
        same_family = (
            (new.section_number and new.section_number == old.section_number)
            or (new.notification_number and old.notification_number
                and new.notification_number.split("/")[0] != old.notification_number.split("/")[0]
                and new.document_type == old.document_type
                and new.title[:40] == old.title[:40])
        )
        newer = (
            new.effective_date and old.effective_date
            and new.effective_date > old.effective_date
        )
        if same_family and newer:
            superseded.append(old)
    return superseded


def apply_supersession(new: DocMeta, old: DocMeta) -> None:
    old.is_active = False
    old.superseded_by = new.doc_id
    old.valid_to = new.effective_date
    new.supersedes = old.doc_id
    new.version = old.version + 1
    log.info("supersede: %s -> %s", old.cite_label(), new.cite_label())
