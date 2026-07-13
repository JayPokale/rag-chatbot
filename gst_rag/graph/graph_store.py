"""Cross-reference graph. GST = a web of links (amends, supersedes, refers_to,
clarified_by_circular, interpreted_by_judgment). Multi-hop queries traverse it.

Neo4j in production; in-memory adjacency fallback so multi-hop works offline.

4.2: provision nodes hold an ordered LIST of chunk_ids (de-duplicated, capped at
graph_chunks_per_node). chunk_ids_for returns up to per_node IDs per provision;
neighbors likewise caps per node.
"""
from __future__ import annotations

import re
from functools import lru_cache

from ..config import get_settings
from ..logging_utils import get_logger
from ..schema import Chunk

log = get_logger("graph")

EDGE_TYPES = {
    "amends", "supersedes", "refers_to", "explained_by",
    "clarified_by_circular", "interpreted_by_judgment", "rate_notified_by",
}

_PROV_RE = re.compile(r"\b(Section|Sec\.?|Rule)\s+(\d+[A-Z]?(?:\([0-9A-Za-z]+\))*)", re.I)


def _canon_ref(ref: str) -> str:
    """Canonical provision token, NAMESPACED by kind so Section 16 and Rule 16 are
    distinct nodes ('s16' vs 'r16') — without this the graph collapsed them and a
    '§16 vs Rule 16' confusion polluted multi_hop. A node key from a path ('s16','r42')
    must match a cross-ref string ('section 16','rule 42'); notifications/circulars keep
    their full token. The old version stripped 'section' but not 'rule' AND dropped the
    kind, so rule edges never connected and Section/Rule N merged."""
    s = (ref or "").strip().lower()
    if s.startswith("rule"):
        return "r" + re.sub(r"^rule\s*", "", s).strip()
    if s.startswith(("notification", "circular")):
        return s
    return "s" + re.sub(r"^(?:section|sec\.?)\s*", "", s).strip()


def canon_ref(ref: str) -> str:
    """Public alias: turn 'Section 16' / 'Rule 42' into the namespaced node key
    ('s16' / 'r42') so callers can look a named provision up in the graph."""
    return _canon_ref(ref)


# Act namespace from a breadcrumb path. The bare-law compendium holds CGST + IGST +
# UTGST + Compensation Acts back-to-back; un-namespaced keys collided ('s12' = CGST
# time-of-supply AND IGST place-of-supply). CGST is the DEFAULT (unprefixed) namespace —
# it's what an un-qualified user query means, and it keeps every existing key/caller
# working. Non-CGST provisions get an act prefix ('igst:s12').
def act_ns(path: str) -> str:
    low = (path or "").lower()
    if "igst" in low or "integrated goods" in low:
        return "igst:"
    if "utgst" in low or "union territory goods" in low:
        return "utgst:"
    if "compensation" in low:
        return "comp:"
    return ""


def provision_key(ch: Chunk) -> str:
    """Per-chunk graph node key from the breadcrumb path — 's16', 'r42', 'igst:s12'.
    NOT meta.section_number / rule_number: those are whole-PDF artifacts ('73',
    'Rule 163') identical across every bare-law chunk, which collapses the entire
    statute onto one node and is why neighbors() returned noise. Falls back to doc_id
    for unstructured docs (circulars) so each is its own node and its cross-refs still
    link to the sections it cites."""
    path = ch.parent_section_path or ""
    m = _PROV_RE.search(path)
    if m:
        return act_ns(path) + _canon_ref(f"{m.group(1)} {m.group(2)}")
    return (ch.doc_id or "").lower()


class GraphStore:
    def __init__(self) -> None:
        self._driver = None
        self._adj: dict[str, set[str]] = {}           # node -> neighbor nodes
        self._node_chunk: dict[str, list[str]] = {}   # node key -> [chunk_id, ...]
        # amendment index: target provision key -> list of amendment records, so POL
        # can flag a cited provision that was amended/superseded. Populated from chunk
        # text at index time (incl. the startup replay) — no separate reingest needed.
        self._amends: dict[str, list[dict]] = {}
        try:
            from neo4j import GraphDatabase

            s = get_settings()
            self._driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))
            self._driver.verify_connectivity()
            log.info("connected neo4j")
            self._ensure_schema()
        except Exception as e:
            self._driver = None
            log.warning("neo4j unavailable, in-memory graph: %s", e)

    def _node_key(self, ch: Chunk) -> str:
        return provision_key(ch)

    def _index_amendments(self, ch: Chunk) -> None:
        """Record amendment relations found in this chunk's text (backend-agnostic,
        in-process). 'In section 16 ... shall be substituted' in a notification dated
        D means section 16 was amended as of D."""
        try:
            from .amendments import extract_amendments
            ams = extract_amendments(ch.text or "")
            if not ams:
                return
            eff = getattr(ch.meta, "effective_date", None)
            title = getattr(ch.meta, "title", None)
            doc = ch.doc_id
            for a in ams:
                key = _canon_ref(a.target)
                recs = self._amends.setdefault(key, [])
                sig = (doc, a.action)
                if any((r["by_doc"], r["action"]) == sig for r in recs):
                    continue  # idempotent across replays / repeated chunks
                recs.append({
                    "by_doc": doc, "by_title": title,
                    "date": str(eff) if eff else None, "action": a.action,
                })
        except Exception as e:  # never break indexing on amendment parse
            log.debug("amendment index skipped for %s: %s", ch.chunk_id, e)

    def amendments_for(self, keys: list[str]) -> dict[str, list[dict]]:
        """Recorded amendments for each provision key (empty when none known)."""
        return {k: self._amends[k] for k in keys if k in self._amends}

    def index_chunk(self, ch: Chunk) -> None:
        """Register node + edges from cross_refs."""
        self._index_amendments(ch)
        src = self._node_key(ch)
        if self._driver is None:
            # In-memory: idempotent ordered append
            lst = self._node_chunk.setdefault(src, [])
            if ch.chunk_id not in lst:
                lst.append(ch.chunk_id)
            self._adj.setdefault(src, set())
            for ref in ch.cross_refs:
                tgt = self._normalize_ref(ref)
                self._adj.setdefault(src, set()).add(tgt)
                self._adj.setdefault(tgt, set()).add(src)
            return
        # Neo4j: maintain chunk_ids list (apoc-free) + keep scalar chunk_id for back-compat
        with self._driver.session() as ses:
            ses.run(
                "MERGE (a:Provision {key:$src}) "
                "SET a.chunk_ids = [x IN coalesce(a.chunk_ids,[]) WHERE x <> $cid] + [$cid], "
                "    a.chunk_id  = coalesce(a.chunk_id, $cid)",
                src=src, cid=ch.chunk_id,
            )
            for ref in ch.cross_refs:
                tgt = self._normalize_ref(ref)
                ses.run(
                    "MERGE (a:Provision {key:$src}) MERGE (b:Provision {key:$tgt}) "
                    "MERGE (a)-[:REFERS_TO]->(b)",
                    src=src, tgt=tgt,
                )

    @staticmethod
    def _normalize_ref(ref: str) -> str:
        return _canon_ref(ref)

    def chunk_ids_for(self, keys: list[str], per_node: int | None = None) -> list[str]:
        """Ordered list of representative chunk_ids for each provision key, capped at
        per_node (default from config). Prefers the FIRST chunks (≈ chapeau / head)."""
        if per_node is None:
            per_node = int(get_settings().p("retrieval", "graph_chunks_per_node", default=3))
        if self._driver is None:
            out: list[str] = []
            for k in keys:
                ids = self._node_chunk.get(k, [])
                out.extend(ids[:per_node])
            return out
        out: list[str] = []
        with self._driver.session() as ses:
            for k in keys:
                rec = ses.run(
                    "MATCH (p:Provision {key:$k}) "
                    "RETURN coalesce(p.chunk_ids, CASE WHEN p.chunk_id IS NOT NULL "
                    "  THEN [p.chunk_id] ELSE [] END) AS cids",
                    k=k,
                ).single()
                if rec:
                    cids = rec["cids"] or []
                    out.extend(cids[:per_node])
        return out

    def neighbors(self, node_keys: list[str], hops: int = 2,
                  per_node: int | None = None) -> list[str]:
        """Return chunk_ids reachable within `hops` of any seed node, capped per node."""
        if per_node is None:
            per_node = int(get_settings().p("retrieval", "graph_chunks_per_node", default=3))
        if self._driver is None:
            frontier = set(node_keys)
            visited = set(node_keys)
            for _ in range(hops):
                nxt: set[str] = set()
                for n in frontier:
                    nxt |= self._adj.get(n, set())
                frontier = nxt - visited
                visited |= nxt
            out: list[str] = []
            # sorted: set iteration is salted per-process, and the caller truncates
            # ([:20]) — unsorted, WHICH neighbor chunks survive changed per restart.
            for n in sorted(visited):
                ids = self._node_chunk.get(n, [])
                out.extend(ids[:per_node])
            return out
        out_set: set[str] = set()
        with self._driver.session() as ses:
            for key in node_keys:
                res = ses.run(
                    f"MATCH (a:Provision {{key:$key}})-[*1..{hops}]-(b:Provision) "
                    "RETURN DISTINCT "
                    "coalesce(b.chunk_ids, CASE WHEN b.chunk_id IS NOT NULL "
                    "  THEN [b.chunk_id] ELSE [] END) AS cids",
                    key=key,
                )
                for r in res:
                    cids = r["cids"] or []
                    out_set.update(cids[:per_node])
        return sorted(out_set)  # deterministic under the caller's truncation

    def _ensure_schema(self) -> None:
        """Uniqueness constraint (+ implicit index) on Provision.key so MERGE is fast
        and idempotent. IF NOT EXISTS makes it safe to run on every startup."""
        try:
            with self._driver.session() as ses:
                ses.run("CREATE CONSTRAINT provision_key IF NOT EXISTS "
                        "FOR (p:Provision) REQUIRE p.key IS UNIQUE")
        except Exception as e:
            log.warning("neo4j schema init failed: %s", e)

    @property
    def connected(self) -> bool:
        return self._driver is not None

    def node_count(self) -> int:
        """Provision nodes in the graph — used by /health and to prove the graph is
        populated at query time (the cross-process bug was an empty graph here)."""
        if self._driver is None:
            return len(self._adj)
        try:
            with self._driver.session() as ses:
                return ses.run("MATCH (p:Provision) RETURN count(p) AS n").single()["n"]
        except Exception:
            return 0

    def replay(self, chunks) -> int:
        """Re-index an iterable of chunks (idempotent). The API uses this to rebuild
        the in-memory graph from the vector store at startup, so multi-hop is not a
        no-op when Neo4j is down — index_chunk otherwise runs only in the ingest
        process. MERGE / set semantics make repeats harmless."""
        n = 0
        for ch in chunks:
            self.index_chunk(ch)
            n += 1
        return n


@lru_cache
def get_graph() -> GraphStore:
    return GraphStore()
