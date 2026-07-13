"""Case-law citation graph — the 'interpreted_by_judgment' edge, finally populated.

The reference index holds ~17.7k case-law docs reachable ONLY by embedding
similarity: a query anchored at §16 could never hop to the judgment interpreting
§16(4). This module gives provisions their cited-by-case edges:

  build (offline): scripts/build_case_graph.py scrolls the reference store,
      extracts the provisions each case cites, writes case_graph.json.
  query (in-process): load once at first use; cases_for(seed_provisions)
      returns the case chunks most relevant to the seed set, ranked by
      ANCHOR INTERSECTION — a case citing BOTH §16 and Rule 86A beats a case
      citing §16 alone. Popular sections are hubs (thousands of citing cases);
      the intersection of even two anchors is small and precise, so ranking by
      |cites ∩ seeds| collapses the candidate set the way single-anchor
      neighbor pulls cannot.

Kept SEPARATE from GraphStore's provision adjacency on purpose: cases are
high-degree hubs (one case cites many provisions), and merging them into the
statute adjacency would create 2-hop shortcuts between unrelated provisions
(s16 -> case -> s54) and drown the existing multi-hop expansion in noise.
Statute hop semantics stay untouched; case edges are a rank-and-fetch leg.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from ..config import DATA_DIR, get_settings
from ..logging_utils import get_logger

log = get_logger("graph.case")

# ---------------------------------------------------------------- extraction

# "Section 16(4)", "Sec. 129", "u/s 74", "sections 73 and 74" / "Rule 86A", "u/r 117".
# The number's subsection parens are consumed but DISCARDED: graph keys are
# section-level ('s16'), matching provision_key() — subsection chunks live under
# the base node.
_SEC = re.compile(
    r"\b(?:section(?:s)?|sec\.?|u/s\.?)\s*(\d{1,3}[A-Z]{0,2})\b((?:\s*\([^)\s]{1,6}\))*)",
    re.I,
)
_RULE = re.compile(
    r"\b(?:rule(?:s)?|u/r\.?)\s*(\d{1,3}[A-Z]{0,2})\b((?:\s*\([^)\s]{1,6}\))*)",
    re.I,
)
# list continuation: "sections 73 and 74", "Rules 86A, 86B read with 159"
_CONT = re.compile(
    r"\s*(?:,|and\b|&|or\b|read\s+with\b)\s*(\d{1,3}[A-Z]{0,2})\b((?:\s*\([^)\s]{1,6}\))*)",
    re.I,
)

# Act attribution, sniffed from the chars FOLLOWING the reference ("... of the
# IGST Act"). Non-GST statutes are cited constantly in GST case law (Customs for
# import valuation, Income-tax for penalty analogies, CrPC for arrest/bail) and
# MUST NOT become CGST edges — 'section 129 of the Customs Act' is not our §129.
_NON_GST = re.compile(
    r"customs|income[-\s]?tax|central\s+excise|excise\s+act|finance\s+act|"
    r"companies\s+act|penal\s+code|\bipc\b|cr\.?\s?p\.?\s?c|criminal\s+procedure|"
    r"civil\s+procedure|\bcpc\b|evidence\s+act|constitution|limitation\s+act|"
    r"\bvat\b|sales\s+tax|negotiable|\bfema\b|\bpmla\b|money[-\s]launder|"
    r"arbitration|contract\s+act|information\s+technology|insolvency|\bibc\b|"
    r"\bsebi\b|\brbi\b|provident\s+fund|motor\s+vehicles",
    re.I,
)
_IGST = re.compile(r"\bigst\b|integrated\s+goods", re.I)
_UTGST = re.compile(r"\butgst\b|union\s+territory\s+goods", re.I)
_COMP = re.compile(r"compensation\s+(?:to\s+states|cess)", re.I)
_CTX_WINDOW = 70  # chars after the ref in which "of the <Act>" attribution appears

# CGST Act tops out at §174 (+letter suffixes), Rules at ~164. Anything larger is
# an unattributed foreign-statute cite (e.g. Income-tax §234B) — drop it.
_MAX_NUM = 200


def _ns_for(context: str) -> str | None:
    """Act-namespace prefix for a citation given its trailing context, or None
    when the context names a non-GST statute (drop the reference)."""
    if _NON_GST.search(context):
        return None
    if _IGST.search(context):
        return "igst:"
    if _UTGST.search(context):
        return "utgst:"
    if _COMP.search(context):
        return "comp:"
    return ""  # CGST = default (unprefixed) namespace, matching act_ns()


def _num_ok(num: str) -> bool:
    m = re.match(r"(\d+)", num)
    return bool(m) and int(m.group(1)) <= _MAX_NUM


def extract_provision_keys(text: str) -> set[str]:
    """Canonical BASE provision keys ('s16', 'r86a', 'igst:s5') cited by case
    text. Handles u/s-u/r shorthand and 'sections 73 and 74' lists; namespaces
    by the cited Act; drops non-GST statute references."""
    keys: set[str] = set()
    for pat, prefix in ((_SEC, "s"), (_RULE, "r")):
        for m in pat.finditer(text):
            nums = [m.group(1)]
            end = m.end()
            while True:  # swallow "and 74", ", 86B", "read with 159" continuations
                c = _CONT.match(text, end)
                if not c:
                    break
                nums.append(c.group(1))
                end = c.end()
            ns = _ns_for(text[end : end + _CTX_WINDOW])
            if ns is None:
                continue
            for n in nums:
                if _num_ok(n):
                    keys.add(f"{ns}{prefix}{n.lower()}")
    return keys


# ------------------------------------------------------------------- storage


class CaseGraph:
    """Immutable provision -> citing-cases index loaded from case_graph.json."""

    def __init__(self, cases: dict[str, dict]) -> None:
        # cases: doc_id -> {"title": str, "chunks": [chunk_id...], "cites": [key...]}
        self.cases = cases
        self._by_prov: dict[str, set[str]] = {}
        for cid, rec in cases.items():
            for k in rec.get("cites", []):
                self._by_prov.setdefault(k, set()).add(cid)

    # -- io --
    @classmethod
    def load(cls, path: Path | str) -> "CaseGraph":
        data = json.loads(Path(path).read_text())
        return cls(data.get("cases", {}))

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "cases": self.cases}
        p.write_text(json.dumps(payload, ensure_ascii=False))

    # -- stats --
    def n_cases(self) -> int:
        return len(self.cases)

    def n_edges(self) -> int:
        return sum(len(r.get("cites", [])) for r in self.cases.values())

    # -- query --
    def cases_for(self, seed_keys, limit: int = 6, per_case: int = 2) -> list[str]:
        """Chunk_ids of the cases most relevant to a seed provision set, ranked
        by ANCHOR INTERSECTION: score = |case.cites ∩ seeds|, ties broken toward
        the case with FEWER total citations (a focused judgment on the asked
        provisions, not an omnibus order citing forty sections), then doc_id for
        run-to-run determinism. Chunks come back headnote-first (ingest order)."""
        seeds = {str(s).lower() for s in seed_keys if s}
        if not seeds:
            return []
        cand: set[str] = set()
        for k in seeds:
            cand |= self._by_prov.get(k, set())
        if not cand:
            return []
        scored = sorted(
            cand,
            key=lambda cid: (
                -len(set(self.cases[cid].get("cites", [])) & seeds),
                len(self.cases[cid].get("cites", [])),
                cid,
            ),
        )
        out: list[str] = []
        for cid in scored[:limit]:
            out.extend(self.cases[cid].get("chunks", [])[:per_case])
        return out


def default_path() -> Path:
    """Where case_graph.json lives: CASE_GRAPH_PATH env > next to the reference
    qdrant (co-located with the index it describes) > the run data dir."""
    env = os.getenv("CASE_GRAPH_PATH", "")
    if env:
        return Path(env)
    s = get_settings()
    if s.qdrant_path_ref:
        return Path(s.qdrant_path_ref).parent / "case_graph.json"
    return DATA_DIR / "case_graph.json"


@lru_cache
def get_case_graph() -> CaseGraph | None:
    """Load-once accessor. None (and a debug log) when no graph has been built —
    every caller no-ops cleanly, so the leg is inert until the builder runs."""
    path = default_path()
    if not path.exists():
        log.debug("case graph absent (%s); case-law leg inactive", path)
        return None
    try:
        g = CaseGraph.load(path)
        log.info("case graph @ %s: %d cases, %d citation edges",
                 path, g.n_cases(), g.n_edges())
        return g
    except Exception as e:
        log.warning("case graph load failed (%s): %s", path, e)
        return None
