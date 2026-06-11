"""Semantic cache. GST queries repeat heavily (rates, common ITC). Serve near-
identical past queries cheaply. Invalidated when new notifications land on a topic.

Redis-backed with vector similarity; in-memory fallback otherwise. At scale the
similarity lookup uses a RediSearch HNSW vector index (O(log n)); if the RediSearch
module is absent (plain redis:7), it falls back to a linear scan over cache:* keys.
Entries are HASHes {vec: float32 bytes, answer: json, meta: json} with a TTL.

4.3: meta dict (route, sections, rules, as_of) must match in addition to cosine
threshold. Namespace bumped to cache:v2: so legacy v1 entries can't serve.
"""
from __future__ import annotations

import array
import hashlib
import json
from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..embeddings import get_embedder
from ..logging_utils import get_logger
from ..schema import Answer

log = get_logger("cache")

_PREFIX = "cache:v2:"
_INDEX = "gst_cache_idx_v2"


def _cos(a, b) -> float:
    s = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5 or 1.0
    nb = sum(y * y for y in b) ** 0.5 or 1.0
    return s / (na * nb)


def _to_bytes(vec) -> bytes:
    return array.array("f", vec).tobytes()


def _from_bytes(b: bytes) -> array.array:
    v = array.array("f")
    v.frombytes(b)
    return v


def _meta_eq(a: Optional[dict], b: Optional[dict]) -> bool:
    """Exact equality on cache meta dicts.
    Both None  → match (no-meta mode / backward compat).
    Mixed None → mismatch (legacy v1 entry vs new v2 query, or vice versa).
    Both dicts → dict equality."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return a == b


class SemanticCache:
    def __init__(self) -> None:
        s = get_settings()
        self.enabled = s.cache_enabled
        self.threshold = float(s.p("cache", "similarity_threshold", default=0.95))
        self.ttl = int(s.p("cache", "ttl_seconds", default=86400))
        self._redis = None
        self._search = False        # RediSearch vector index available?
        # In-memory: list of (vec, payload_dict, meta_dict)
        self._mem: list[tuple[list[float], dict, Optional[dict]]] = []
        try:
            import redis

            self._redis = redis.from_url(s.redis_url)
            self._redis.ping()
            log.info("connected redis cache")
            self._ensure_index()
        except Exception as e:
            self._redis = None
            log.warning("redis unavailable, in-memory cache: %s", e)

    @property
    def backend(self) -> str:
        return "connected" if self._redis is not None else "memory"

    @property
    def search_backend(self) -> str:
        if self._redis is None:
            return "memory"
        return "redisearch" if self._search else "scan"

    def _ensure_index(self) -> None:
        """Create the RediSearch HNSW vector index if the module is loaded."""
        try:
            from redis.commands.search.field import TextField, VectorField
            from redis.commands.search.indexDefinition import IndexDefinition, IndexType
        except Exception as e:
            log.warning("redis-py search client missing (%s); linear scan", e)
            return
        dim = int(get_settings().models.get("embedding", {}).get("dim", 1024))
        try:
            self._redis.ft(_INDEX).info()      # already exists
            self._search = True
            return
        except Exception:
            pass
        try:
            self._redis.ft(_INDEX).create_index(
                (
                    TextField("answer", no_index=True),
                    TextField("meta", no_index=True),
                    VectorField("vec", "HNSW",
                                {"TYPE": "FLOAT32", "DIM": dim, "DISTANCE_METRIC": "COSINE"}),
                ),
                definition=IndexDefinition(prefix=[_PREFIX], index_type=IndexType.HASH),
            )
            self._search = True
            log.info("redisearch vector index ready (dim=%d)", dim)
        except Exception as e:
            log.warning("redisearch unavailable (%s); cache uses linear scan", e)

    def _vec(self, q: str) -> list[float]:
        return get_embedder().encode_dense([q])[0]

    def get(self, query: str, meta: Optional[dict] = None) -> Optional[Answer]:
        if not self.enabled:
            return None
        qv = self._vec(query)
        if self._redis is None:
            for vec, payload, entry_meta in self._mem:
                if _cos(qv, vec) >= self.threshold and _meta_eq(entry_meta, meta):
                    return Answer(**payload)
            return None
        if self._search:
            ans = self._knn_get(qv, meta)
            if ans is not None:
                return ans
            if self._search:
                return None
        return self._scan_get(qv, meta)

    def _knn_get(self, qv, meta: Optional[dict]) -> Optional[Answer]:
        try:
            from redis.commands.search.query import Query

            q = (Query("*=>[KNN 1 @vec $b AS score]")
                 .sort_by("score").return_fields("answer", "meta", "score").dialect(2))
            res = self._redis.ft(_INDEX).search(q, query_params={"b": _to_bytes(qv)})
            if not res.docs:
                return None
            d = res.docs[0]
            sim = 1.0 - float(d.score)
            if sim < self.threshold:
                return None
            stored_meta = self._parse_meta(getattr(d, "meta", None))
            if not _meta_eq(stored_meta, meta):
                return None
            return Answer(**json.loads(d.answer))
        except Exception as e:
            log.warning("redisearch query failed (%s); falling back to scan", e)
            self._search = False
            return None

    def _scan_get(self, qv, meta: Optional[dict]) -> Optional[Answer]:
        for key in self._redis.scan_iter(_PREFIX + "*"):
            vecb = self._redis.hget(key, "vec")
            if not vecb:
                continue
            if _cos(qv, _from_bytes(vecb)) < self.threshold:
                continue
            stored_meta = self._parse_meta(self._redis.hget(key, "meta"))
            if not _meta_eq(stored_meta, meta):
                continue
            ansb = self._redis.hget(key, "answer")
            if ansb:
                return Answer(**json.loads(ansb))
        return None

    @staticmethod
    def _parse_meta(raw) -> Optional[dict]:
        if raw is None:
            return None
        try:
            if isinstance(raw, bytes):
                raw = raw.decode()
            return json.loads(raw)
        except Exception:
            return None

    def put(self, query: str, meta: Optional[dict], answer: Answer) -> None:
        if not self.enabled or answer.abstained:
            return
        qv = self._vec(query)
        if self._redis is None:
            self._mem.append((qv, answer.model_dump(), meta))
            return
        key = _PREFIX + hashlib.md5(query.encode()).hexdigest()
        try:
            mapping = {
                "vec": _to_bytes(qv),
                "answer": json.dumps(answer.model_dump()),
                "meta": json.dumps(meta) if meta is not None else "",
            }
            self._redis.hset(key, mapping=mapping)
            self._redis.expire(key, self.ttl)
        except Exception as e:  # pragma: no cover
            log.warning("cache put failed: %s", e)

    def invalidate_topic(self, keyword: str) -> None:
        """Called by ingestion when a new notification touches a topic."""
        kw = keyword.lower()
        if self._redis is None:
            self._mem = [(v, p, m) for v, p, m in self._mem if kw not in json.dumps(p).lower()]
            return
        for key in self._redis.scan_iter(_PREFIX + "*"):
            ans = self._redis.hget(key, "answer")
            if ans and kw in ans.decode(errors="ignore").lower():
                self._redis.delete(key)

    def invalidate_all(self) -> int:
        """Drop every cached answer. Run after a reingest."""
        if self._redis is None:
            n = len(self._mem)
            self._mem.clear()
            return n
        n = 0
        for key in self._redis.scan_iter(_PREFIX + "*"):
            self._redis.delete(key)
            n += 1
        log.info("cache invalidated: %d entries dropped", n)
        return n


@lru_cache
def get_cache() -> SemanticCache:
    return SemanticCache()
