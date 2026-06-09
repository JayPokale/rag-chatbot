"""Cross-reference graph. GST = a web of links (amends, supersedes, refers_to,
clarified_by_circular, interpreted_by_judgment). Multi-hop queries traverse it.

Neo4j in production; in-memory adjacency fallback so multi-hop works offline.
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


def provision_key(ch: Chunk) -> str:
    """Per-chunk graph node key from the breadcrumb path — 's16', 's17', 'r42', 's86a'.
    NOT meta.section_number / rule_number: those are whole-PDF artifacts ('73',
    'Rule 163') identical across every bare-law chunk, which collapses the entire
    statute onto one node and is why neighbors() returned noise. Falls back to doc_id
    for unstructured docs (circulars) so each is its own node and its cross-refs still
    link to the sections it cites."""
    m = _PROV_RE.search(ch.parent_section_path or "")
    if m:
        return _canon_ref(f"{m.group(1)} {m.group(2)}")
    return (ch.doc_id or "").lower()


class GraphStore:
    def __init__(self) -> None:
        self._driver = None
        self._adj: dict[str, set[str]] = {}        # node -> neighbor nodes
        self._node_chunk: dict[str, str] = {}      # node key -> chunk_id
        try:
            from neo4j import GraphDatabase

            s = get_settings()
            self._driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))
            self._driver.verify_connectivity()
            log.info("connected neo4j")
            self._ensure_schema()
        except Exception as e:
            # reset: driver() is lazy and assigns before verify_connectivity() connects,
            # so a dead server would otherwise leave a non-None driver and every
            # neighbors()/index_chunk() would hit Neo4j and raise.
            self._driver = None
            log.warning("neo4j unavailable, in-memory graph: %s", e)

    def _node_key(self, ch: Chunk) -> str:
        return provision_key(ch)

    def index_chunk(self, ch: Chunk) -> None:
        """Register node + edges from cross_refs."""
        src = self._node_key(ch)
        self._node_chunk[src] = ch.chunk_id
        if self._driver is None:
            self._adj.setdefault(src, set())
            for ref in ch.cross_refs:
                tgt = self._normalize_ref(ref)
                self._adj.setdefault(src, set()).add(tgt)
                self._adj.setdefault(tgt, set()).add(src)
            return
        with self._driver.session() as ses:
            ses.run(
                "MERGE (a:Provision {key:$src}) SET a.chunk_id=$cid",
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

    def chunk_ids_for(self, keys: list[str]) -> list[str]:
        """Representative chunk_id for each provision node key that exists. Lets the
        multi_hop path fetch a NAMED provision (§16, Rule 42) directly instead of hoping
        a weak 2-word sub-query retrieves it — guarantees coverage even when the LLM
        (HyDE / planner) is throttled. Empty if the graph isn't populated yet."""
        if self._driver is None:
            return [self._node_chunk[k] for k in keys if k in self._node_chunk]
        out: list[str] = []
        with self._driver.session() as ses:
            for k in keys:
                rec = ses.run("MATCH (p:Provision {key:$k}) WHERE p.chunk_id IS NOT NULL "
                              "RETURN p.chunk_id AS cid", k=k).single()
                if rec:
                    out.append(rec["cid"])
        return out

    def neighbors(self, node_keys: list[str], hops: int = 2) -> list[str]:
        """Return chunk_ids reachable within `hops` of any seed node."""
        if self._driver is None:
            frontier = set(node_keys)
            visited = set(node_keys)
            for _ in range(hops):
                nxt: set[str] = set()
                for n in frontier:
                    nxt |= self._adj.get(n, set())
                frontier = nxt - visited
                visited |= nxt
            return [self._node_chunk[n] for n in visited if n in self._node_chunk]
        out: set[str] = set()
        with self._driver.session() as ses:
            for key in node_keys:
                res = ses.run(
                    f"MATCH (a:Provision {{key:$key}})-[*1..{hops}]-(b:Provision) "
                    "WHERE b.chunk_id IS NOT NULL RETURN DISTINCT b.chunk_id AS cid",
                    key=key,
                )
                out |= {r["cid"] for r in res}
        return list(out)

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
