"""Cross-reference graph. GST = a web of links (amends, supersedes, refers_to,
clarified_by_circular, interpreted_by_judgment). Multi-hop queries traverse it.

Neo4j in production; in-memory adjacency fallback so multi-hop works offline.
"""
from __future__ import annotations

from functools import lru_cache

from ..config import get_settings
from ..logging_utils import get_logger
from ..schema import Chunk

log = get_logger("graph")

EDGE_TYPES = {
    "amends", "supersedes", "refers_to", "explained_by",
    "clarified_by_circular", "interpreted_by_judgment", "rate_notified_by",
}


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
        except Exception as e:
            log.warning("neo4j unavailable, in-memory graph: %s", e)

    def _node_key(self, ch: Chunk) -> str:
        m = ch.meta
        return (m.section_number or m.rule_number or m.notification_number
                or m.circular_number or ch.doc_id)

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
        return ref.strip().lower().replace("section", "").replace("sec.", "").strip()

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


@lru_cache
def get_graph() -> GraphStore:
    return GraphStore()
