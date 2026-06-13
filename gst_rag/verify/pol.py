"""POL gate (v2): Policy + freshness + citation-coverage. Deterministic, post-answer.

The bitemporal-correctness keystone. After an answer is drafted, POL checks that the
evidence it stands on is (a) actually cited (coverage) and (b) still valid law at the
query's as-of date (freshness). A provision not yet in force, or superseded before the
as-of date, must not silently back an answer — POL blocks it to an abstain. With no
as-of date, freshness is a no-op (we answer as of today). Zero LLM cost.

Severity:
  "ok"    -> proceed unchanged.
  "warn"  -> answer is allowed but a caution is appended (e.g. no citations resolved).
  "block" -> the answer cites stale/not-yet-effective law for the asked date -> abstain.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Optional

from ..logging_utils import get_logger

log = get_logger("pol")


def _as_date(v: Any) -> Optional[date]:
    if isinstance(v, date):
        return v
    if isinstance(v, str) and v:
        try:
            return date.fromisoformat(v[:10])
        except Exception:
            return None
    return None


def _valid_at(meta, as_of: date) -> bool:
    """True if the provision behind `meta` is in force at `as_of`:
    effective_date <= as_of <= valid_to (open-ended ends treated as unbounded)."""
    eff = _as_date(getattr(meta, "effective_date", None))
    vto = _as_date(getattr(meta, "valid_to", None))
    if eff and as_of < eff:        # not yet in force at the asked date
        return False
    if vto and as_of > vto:        # superseded before the asked date
        return False
    return True


def _amendment_notes(hits: list, as_of: Optional[date]) -> list[str]:
    """Provenance notes when a cited provision is known to have been amended on/before
    the asked as-of date (so the user verifies the right version). Gated to as-of
    queries — that's where version matters; keeps normal answers clean. Never raises."""
    if not as_of:
        return []
    try:
        from ..graph import get_graph, provision_key
        g = get_graph()
        notes: list[str] = []
        seen: set[str] = set()
        for h in hits:
            key = provision_key(h.chunk)
            if key in seen:
                continue
            seen.add(key)
            for rec in g.amendments_for([key]).get(key, []):
                d = rec.get("date")
                if d and d <= str(as_of):  # amended by the asked date -> version matters
                    src = rec.get("by_title") or rec.get("by_doc") or "a later notification"
                    notes.append(
                        f"{key} was amended ({rec.get('action')}) by {src} effective {d} "
                        f"— verify the version applicable as of {as_of}"
                    )
        return notes[:3]
    except Exception:
        return []


def pol_check(hits: list, qa, has_citations: bool) -> tuple[bool, list[str], str]:
    """Return (ok, reasons, severity). `hits` are the evidence chunks the answer was
    built from; `qa` carries the as-of date. Never raises."""
    reasons: list[str] = []
    severity = "ok"

    # --- citation coverage: an answering response must rest on a resolved source ---
    if not has_citations:
        reasons.append("answer has no resolved citations (coverage gap)")
        severity = "warn"

    # --- freshness: only meaningful when the user pinned an as-of date ---
    as_of = _as_date(getattr(qa, "as_of", None))
    if as_of and hits:
        valid = [h for h in hits if _valid_at(h.chunk.meta, as_of)]
        if not valid:
            # every cited provision is out-of-window for the asked date
            reasons.append(
                f"all cited provisions are outside their validity window for as-of {as_of} "
                f"(not yet effective or already superseded)"
            )
            severity = "block"
        elif len(valid) < len(hits):
            stale = len(hits) - len(valid)
            reasons.append(
                f"{stale} of {len(hits)} cited provisions are not valid law as of {as_of}"
            )
            if severity != "block":
                severity = "warn"

    # amendment provenance (warn-level): cited provision changed by the asked date
    if severity != "block":
        amend = _amendment_notes(hits, as_of)
        if amend:
            reasons.extend(amend)
            severity = "warn"

    ok = severity != "block"
    if reasons:
        log.info("POL %s: %s", severity, "; ".join(reasons))
    return ok, reasons, severity
