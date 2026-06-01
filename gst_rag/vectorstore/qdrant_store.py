"""Qdrant hybrid store (dense + sparse) with metadata + bitemporal filtering.

Graceful degradation: if qdrant-client / server absent, use an in-memory store so
ingestion + retrieval + tests run without infra.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Any, Optional

from ..config import get_settings
from ..logging_utils import get_logger
from ..schema import Chunk, RetrievalHit

log = get_logger("vectorstore")


def _cosine(a: list[float], b: list[float]) -> float:
    s = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5 or 1.0
    nb = sum(y * y for y in b) ** 0.5 or 1.0
    return s / (na * nb)


class _MemoryStore:
    """Fallback store. Keeps full fidelity of the interface, not the speed."""

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def upsert(self, chunks, dense, sparse) -> None:
        for ch, dv, sv in zip(chunks, dense, sparse):
            self._rows.append({"chunk": ch, "dense": dv, "sparse": sv})

    def _passes_filter(self, ch: Chunk, flt: Optional[dict]) -> bool:
        if not flt:
            return True
        if flt.get("is_active") and not ch.meta.is_active:
            return False
        dt = flt.get("doc_types")
        if dt and ch.meta.document_type.value not in dt:
            return False
        as_of = flt.get("as_of")
        if as_of and ch.meta.effective_date and ch.meta.effective_date > as_of:
            return False
        return True

    def search_dense(self, qvec, top_k, flt=None) -> list[RetrievalHit]:
        scored = [
            RetrievalHit(chunk=r["chunk"], score=_cosine(qvec, r["dense"]), source="dense")
            for r in self._rows
            if self._passes_filter(r["chunk"], flt)
        ]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def search_sparse(self, qsparse, top_k, flt=None) -> list[RetrievalHit]:
        hits = []
        for r in self._rows:
            if not self._passes_filter(r["chunk"], flt):
                continue
            score = sum(w * r["sparse"].get(t, 0.0) for t, w in qsparse.items())
            if score > 0:
                hits.append(RetrievalHit(chunk=r["chunk"], score=score, source="sparse"))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def get_by_ids(self, chunk_ids) -> list[RetrievalHit]:
        want = set(chunk_ids)
        return [
            RetrievalHit(chunk=r["chunk"], score=0.0, source="graph")
            for r in self._rows
            if r["chunk"].chunk_id in want
        ]

    def count(self) -> int:
        return len(self._rows)


class VectorStore:
    def __init__(self) -> None:
        s = get_settings()
        self.collection = s.qdrant_collection
        self._client = None
        self._mem = _MemoryStore()
        try:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(url=s.qdrant_url, timeout=5)
            self._client.get_collections()  # ping
            log.info("connected qdrant @ %s", s.qdrant_url)
        except Exception as e:
            self._client = None
            log.warning("qdrant unavailable, using in-memory store: %s", e)

    # NOTE: real qdrant collection setup (named vectors dense+sparse) lives in
    # scripts/init_db.py. Here we keep a uniform interface over both backends.

    def upsert(self, chunks: list[Chunk], dense, sparse) -> None:
        if self._client is None:
            self._mem.upsert(chunks, dense, sparse)
            return
        from qdrant_client import models as qm

        points = []
        for ch, dv, sv in zip(chunks, dense, sparse):
            points.append(
                qm.PointStruct(
                    id=abs(hash(ch.chunk_id)) % (10**18),
                    vector={
                        "dense": dv,
                        "sparse": qm.SparseVector(
                            indices=list(sv.keys()), values=list(sv.values())
                        ),
                    },
                    payload={
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "text": ch.text,
                        "parent_text": ch.parent_text,
                        "parent_section_path": ch.parent_section_path,
                        "cross_refs": ch.cross_refs,
                        "meta": ch.meta.model_dump(mode="json"),
                    },
                )
            )
        self._client.upsert(self.collection, points=points)

    def _qfilter(self, flt: Optional[dict]):
        if not flt or self._client is None:
            return None
        from qdrant_client import models as qm

        must = []
        if flt.get("is_active"):
            must.append(qm.FieldCondition(key="meta.is_active", match=qm.MatchValue(value=True)))
        if flt.get("doc_types"):
            must.append(
                qm.FieldCondition(key="meta.document_type", match=qm.MatchAny(any=flt["doc_types"]))
            )
        return qm.Filter(must=must) if must else None

    def _hits_from_qdrant(self, res, source) -> list[RetrievalHit]:
        out = []
        for p in res:
            pl = p.payload
            ch = Chunk(
                chunk_id=pl["chunk_id"],
                doc_id=pl["doc_id"],
                text=pl["text"],
                parent_text=pl.get("parent_text"),
                parent_section_path=pl.get("parent_section_path"),
                cross_refs=pl.get("cross_refs", []),
                meta=pl["meta"],
            )
            # scroll() records carry no score; search() points do.
            out.append(RetrievalHit(chunk=ch, score=getattr(p, "score", 0.0), source=source))
        return out

    def get_by_ids(self, chunk_ids) -> list[RetrievalHit]:
        """Fetch chunks by chunk_id (used by graph multi-hop expansion).

        Filters on the chunk_id payload field rather than point id: point ids are
        hash-derived and Python's str hash is per-process salted, so they are not
        reproducible across runs — the payload field is the stable key.
        """
        ids = [c for c in chunk_ids]
        if not ids:
            return []
        if self._client is None:
            return self._mem.get_by_ids(ids)
        from qdrant_client import models as qm

        res, _ = self._client.scroll(
            self.collection,
            scroll_filter=qm.Filter(
                must=[qm.FieldCondition(key="chunk_id", match=qm.MatchAny(any=ids))]
            ),
            limit=len(ids),
            with_payload=True,
            with_vectors=False,
        )
        return self._hits_from_qdrant(res, "graph")

    def search_dense(self, qvec, top_k, flt=None) -> list[RetrievalHit]:
        if self._client is None:
            return self._mem.search_dense(qvec, top_k, flt)
        res = self._client.search(
            self.collection, query_vector=("dense", qvec),
            limit=top_k, query_filter=self._qfilter(flt),
        )
        return self._hits_from_qdrant(res, "dense")

    def search_sparse(self, qsparse, top_k, flt=None) -> list[RetrievalHit]:
        if self._client is None:
            return self._mem.search_sparse(qsparse, top_k, flt)
        from qdrant_client import models as qm

        res = self._client.search(
            self.collection,
            query_vector=qm.NamedSparseVector(
                name="sparse",
                vector=qm.SparseVector(indices=list(qsparse.keys()), values=list(qsparse.values())),
            ),
            limit=top_k, query_filter=self._qfilter(flt),
        )
        return self._hits_from_qdrant(res, "sparse")

    def count(self) -> int:
        if self._client is None:
            return self._mem.count()
        return self._client.count(self.collection).count


@lru_cache
def get_store() -> VectorStore:
    return VectorStore()


def active_filter(as_of: Optional[date] = None, doc_types: Optional[list[str]] = None) -> dict:
    """Standard bitemporal filter: only law in force (optionally as of a date)."""
    flt: dict[str, Any] = {"is_active": True}
    if as_of:
        flt["as_of"] = as_of
    if doc_types:
        flt["doc_types"] = doc_types
    return flt
