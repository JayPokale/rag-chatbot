"""Deterministic GST computation engine (v2 COMP node).

Pure functions — no LLM, no I/O, fully unit-testable. Wrong tax math is dangerous,
so these are exact statutory formulae and the calling route abstains rather than
guess when it cannot extract the operands confidently. Each result carries the
formula string and the governing provision so the user can verify.
"""
from __future__ import annotations

from dataclasses import dataclass, field

DAYS_IN_YEAR = 365


@dataclass
class CalcResult:
    kind: str
    amount: float
    formula: str
    citation: str
    inputs: dict = field(default_factory=dict)


def interest_section_50(tax: float, days: int, annual_rate: float = 0.18) -> CalcResult:
    """Interest on delayed payment of tax, Section 50 CGST Act (default 18% p.a.)."""
    if tax < 0 or days < 0:
        raise ValueError("tax and days must be non-negative")
    amt = round(tax * annual_rate * days / DAYS_IN_YEAR, 2)
    return CalcResult(
        "interest_50", amt,
        f"interest = ₹{tax:,.2f} × {annual_rate * 100:.0f}% p.a. × {days}/{DAYS_IN_YEAR} days "
        f"= ₹{amt:,.2f}",
        "Section 50, CGST Act, 2017 — interest on delayed payment of tax",
        {"tax": tax, "days": days, "annual_rate": annual_rate},
    )


def gst_on_amount(amount: float, rate_pct: float, intra_state: bool = True) -> CalcResult:
    """GST on a taxable value at an explicitly supplied rate (no HSN lookup — the rate
    is taken as given by the user). Splits into CGST+SGST for an intra-state supply,
    or IGST for inter-state. Pure arithmetic; the route only invokes this when the
    query carries both an amount and an explicit rate, so nothing is guessed."""
    if amount < 0 or rate_pct < 0:
        raise ValueError("amount and rate must be non-negative")
    tax = round(amount * rate_pct / 100.0, 2)
    half = round(tax / 2.0, 2)
    total = round(amount + tax, 2)
    split = (f"CGST ₹{half:,.2f} + SGST ₹{half:,.2f}" if intra_state
             else f"IGST ₹{tax:,.2f}")
    return CalcResult(
        "gst_on_amount", tax,
        f"GST = ₹{amount:,.2f} × {rate_pct:g}% = ₹{tax:,.2f}  ({split}); "
        f"invoice total = ₹{total:,.2f}",
        "tax = taxable value × rate (rate as supplied; verify the HSN/SAC rate for the "
        "specific goods/services against the applicable notification)",
        {"amount": amount, "rate_pct": rate_pct, "intra_state": intra_state},
    )


def late_fee_section_47(days: int, nil: bool = False, per_day: float | None = None,
                        cap: float = 5000.0) -> CalcResult:
    """Late fee for delayed return, Section 47 CGST Act. Per-day amount follows the
    applicable notification (default ₹50/day, ₹20/day for a nil return); statutory cap."""
    if days < 0:
        raise ValueError("days must be non-negative")
    pd = per_day if per_day is not None else (20.0 if nil else 50.0)
    raw = pd * days
    amt = min(raw, cap)
    note = " (capped)" if raw > cap else ""
    return CalcResult(
        "late_fee_47", amt,
        f"late fee = ₹{pd:.0f}/day × {days} days = ₹{raw:,.2f}{note} → ₹{amt:,.2f} "
        f"(max ₹{cap:,.0f})",
        "Section 47, CGST Act, 2017 — late fee (per-day amount per applicable notification)",
        {"days": days, "nil": nil, "per_day": pd, "cap": cap},
    )


def itc_reversal_rule_42(common_credit: float, exempt_turnover: float,
                         total_turnover: float) -> CalcResult:
    """Common-credit reversal attributable to exempt supplies, Rule 42 CGST Rules:
    D1 = common ITC × (exempt turnover / total turnover)."""
    if total_turnover <= 0:
        raise ValueError("total_turnover must be > 0")
    if common_credit < 0 or exempt_turnover < 0:
        raise ValueError("amounts must be non-negative")
    d1 = round(common_credit * exempt_turnover / total_turnover, 2)
    return CalcResult(
        "itc_reversal_42", d1,
        f"D1 (reversal) = common ITC ₹{common_credit:,.2f} × "
        f"(exempt ₹{exempt_turnover:,.2f} / total ₹{total_turnover:,.2f}) = ₹{d1:,.2f}",
        "Rule 42, CGST Rules, 2017 — reversal of common credit on exempt supplies",
        {"common_credit": common_credit, "exempt_turnover": exempt_turnover,
         "total_turnover": total_turnover},
    )
