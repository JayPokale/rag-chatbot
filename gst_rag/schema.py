"""Core data models. Bitemporal metadata is the backbone of GST correctness."""
from __future__ import annotations

import hashlib
from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocType(str, Enum):
    act = "act"
    rule = "rule"
    notification = "notification"
    circular = "circular"
    faq = "faq"
    judgment = "judgment"
    rate_schedule = "rate_schedule"


class Jurisdiction(str, Enum):
    central = "central"
    state = "state"
    igst = "igst"
    union_territory = "union_territory"


class DocMeta(BaseModel):
    """Per-document metadata. Bitemporal: issue/effective + valid_from/valid_to."""

    doc_id: str
    document_type: DocType
    title: str
    section_number: Optional[str] = None        # "17(5)(a)"
    rule_number: Optional[str] = None            # "Rule 42"
    notification_number: Optional[str] = None    # "01/2023-Central Tax"
    circular_number: Optional[str] = None
    issue_date: Optional[date] = None
    effective_date: Optional[date] = None
    # bitemporal validity window — answers "law as of date X"
    valid_from: Optional[date] = None
    valid_to: Optional[date] = None              # None = still in force
    is_active: bool = True
    supersedes: Optional[str] = None             # doc_id of replaced version
    superseded_by: Optional[str] = None
    jurisdiction: Jurisdiction = Jurisdiction.central
    source_url: Optional[str] = None
    version: int = 1
    content_hash: Optional[str] = None

    def cite_label(self) -> str:
        """Human citation string."""
        parts = [self.title]
        if self.section_number:
            parts.append(f"Section {self.section_number}")
        if self.rule_number:
            parts.append(self.rule_number)
        if self.notification_number:
            parts.append(f"Notification {self.notification_number}")
        if self.circular_number:
            parts.append(f"Circular {self.circular_number}")
        return " — ".join(parts)


class Chunk(BaseModel):
    """Retrievable unit. Carries parent metadata + position + cross-refs."""

    chunk_id: str
    doc_id: str
    text: str                                    # small searchable unit
    parent_text: Optional[str] = None            # full section, fed to LLM (small-to-big)
    chunk_index: int = 0
    parent_section_path: Optional[str] = None    # "Chapter V > Sec 17 > 17(5)(a)"
    cross_refs: list[str] = Field(default_factory=list)  # ["Section 16", "Rule 42"]
    content_hash: Optional[str] = None           # normalized-text hash for cross-doc dedup
    meta: DocMeta

    @staticmethod
    def make_id(doc_id: str, idx: int) -> str:
        return f"{doc_id}::chunk::{idx}"


class RateRow(BaseModel):
    """Structured rate/HSN fact — feeds Postgres, queried via text-to-SQL."""

    hsn_code: str
    description: str
    cgst: float
    sgst: float
    igst: float
    cess: float = 0.0
    effective_date: Optional[date] = None
    valid_to: Optional[date] = None
    notification_ref: Optional[str] = None
    source_url: Optional[str] = None


class Citation(BaseModel):
    marker: str                                  # "[1]"
    label: str                                   # resolved cite_label
    doc_type: str
    section_number: Optional[str] = None
    notification_number: Optional[str] = None
    effective_date: Optional[str] = None
    source_url: Optional[str] = None
    doc_id: Optional[str] = None                 # for in-app "open document"
    chunk_id: Optional[str] = None               # for in-app "open section" (anchor)
    section_path: Optional[str] = None           # "Title > Section 17"


class RetrievalHit(BaseModel):
    chunk: Chunk
    score: float
    source: str = "dense"                        # dense | sparse | graph | rate_sql
    origin: str = "primary"                      # primary (statute) | reference (case-law)


class Answer(BaseModel):
    query: str
    route: str                                   # provision | rate | multi_hop | cache
    text: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    abstained: bool = False
    debated: bool = False
    as_of: Optional[str] = None
    # clarify route: quick-reply chips offered when the query is too vague to retrieve
    clarify_options: Optional[list[str]] = None
    disclaimer: str = (
        "Informational only, not legal advice. Verify against the cited primary source."
    )


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
