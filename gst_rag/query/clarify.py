"""Ambiguity → clarify (v2 A/CLR node). Deterministic, zero-LLM, CONSERVATIVE.

A bare topic word ("ITC", "refund", "rate") can't be retrieved well — it has many
distinct sub-questions. Instead of retrieving on noise and abstaining, ask ONE
clarifying question with quick-reply chips. Fires only on genuinely vague input
(<=3 words, a known broad topic, no section/rule/HSN/date, no chat history) so real
questions are never interrupted.
"""
from __future__ import annotations

from typing import Optional

# broad topic -> (human label, quick-reply chips)
_BROAD: dict[str, tuple[str, list[str]]] = {
    "itc": ("input tax credit", [
        "Eligibility conditions (§16)", "Blocked credits (§17(5))",
        "Time limit to claim (§16(4))", "Reversal (Rule 42/43)"]),
    "input tax credit": ("input tax credit", [
        "Eligibility conditions (§16)", "Blocked credits (§17(5))",
        "Time limit to claim (§16(4))", "Reversal (Rule 42/43)"]),
    "refund": ("GST refunds", [
        "Unutilised ITC refund", "Export / zero-rated refund",
        "Excess tax paid", "Refund time limit"]),
    "registration": ("GST registration", [
        "Threshold limits", "Compulsory registration",
        "Process & documents", "Cancellation"]),
    "return": ("GST returns", [
        "GSTR-1 (outward supplies)", "GSTR-3B (summary)",
        "Annual return GSTR-9", "Due dates"]),
    "returns": ("GST returns", [
        "GSTR-1 (outward supplies)", "GSTR-3B (summary)",
        "Annual return GSTR-9", "Due dates"]),
    "rate": ("GST rates", [
        "Rate by HSN code", "Rate for a specific item", "Rate slabs"]),
    "rates": ("GST rates", [
        "Rate by HSN code", "Rate for a specific item", "Rate slabs"]),
    "rcm": ("reverse charge (RCM)", [
        "What is reverse charge", "Notified supplies under RCM",
        "ITC on RCM", "Self-invoicing"]),
    "reverse charge": ("reverse charge (RCM)", [
        "What is reverse charge", "Notified supplies under RCM",
        "ITC on RCM", "Self-invoicing"]),
    "e-way bill": ("e-way bills", [
        "When required", "Validity period", "How to generate"]),
    "composition": ("the composition scheme", [
        "Eligibility & threshold", "Tax rates", "Restrictions"]),
}


def detect_ambiguity(qa, history: Optional[list] = None) -> Optional[dict]:
    """Return {"question": str, "chips": [str]} for a genuinely vague bare-topic
    query, else None. Never fires when the query carries specifics or chat history."""
    if history:                      # a follow-up carries context from prior turns
        return None
    if qa.sections or qa.rules or getattr(qa, "notifications", None) \
            or getattr(qa, "hsn_codes", None) or qa.as_of:
        return None
    raw = (qa.raw or "").strip().lower().rstrip("?.! ")
    if not raw:
        return None
    words = raw.split()
    if len(words) > 3:               # a real question, not a bare topic
        return None
    if raw in _BROAD:
        label, chips = _BROAD[raw]
        return {"question": f"What would you like to know about {label}?", "chips": chips}
    # 2-3 word phrase that is essentially just a broad topic (e.g. "about itc")
    if len(words) <= 3:
        for key, (label, chips) in _BROAD.items():
            if key in raw and all(w in (key + " about on the for what is").split() for w in words):
                return {"question": f"What would you like to know about {label}?", "chips": chips}
    return None
