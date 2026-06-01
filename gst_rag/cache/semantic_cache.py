"""Semantic cache. GST queries repeat heavily (rates, common ITC). Serve near-
identical past queries cheaply. Invalidated when new notifications land on a topic.

Redis-backed with vector similarity; in-memory fallback otherwise.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..embeddings import get_embedder
from ..logging_utils import get_logger
from ..schema import Answer

log = get_logger("cache")


def _cos(a, b):
    s = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5 or 1.0
    nb = sum(y * y for y in b) ** 0.5 or 1.0
    return s / (na * nb)


class SemanticCache:
    def __init__(self) -> None:
        s = get_settings()
        self.enabled = s.cache_enabled
        self.threshold = s.p("cache", "similarity_threshold", default=0.95)
        self.ttl = s.p("cache", "ttl_seconds", default=86400)
        self._redis = None
        self._mem: list[tuple[list[float], dict]] = []
        try:
            import redis

            self._redis = redis.from_url(s.redis_url)
            self._redis.ping()
            log.info("connected redis cache")
        except Exception as e:
            log.warning("redis unavailable, in-memory cache: %s", e)

    def _vec(self, q: str) -> list[float]:
        return get_embedder().encode_dense([q])[0]

    def get(self, query: str) -> Optional[Answer]:
        if not self.enabled:
            return None
        qv = self._vec(query)
        # in-memory path
        if self._redis is None:
            for vec, payload in self._mem:
                if _cos(qv, vec) >= self.threshold:
                    return Answer(**payload)
            return None
        # redis path: scan cached entries (small set; for scale use redis vector index)
        for key in self._redis.scan_iter("cache:*"):
            raw = self._redis.get(key)
            if not raw:
                continue
            obj = json.loads(raw)
            if _cos(qv, obj["vec"]) >= self.threshold:
                return Answer(**obj["answer"])
        return None

    def put(self, query: str, answer: Answer) -> None:
        if not self.enabled or answer.abstained:
            return
        qv = self._vec(query)
        payload = answer.model_dump()
        if self._redis is None:
            self._mem.append((qv, payload))
            return
        import hashlib

        key = "cache:" + hashlib.md5(query.encode()).hexdigest()
        self._redis.setex(key, self.ttl, json.dumps({"vec": qv, "answer": payload}))

    def invalidate_topic(self, keyword: str) -> None:
        """Called by ingestion when a new notification touches a topic."""
        if self._redis is None:
            self._mem = [(v, p) for v, p in self._mem if keyword.lower() not in json.dumps(p).lower()]
            return
        for key in self._redis.scan_iter("cache:*"):
            raw = self._redis.get(key)
            if raw and keyword.lower() in raw.decode(errors="ignore").lower():
                self._redis.delete(key)


@lru_cache
def get_cache() -> SemanticCache:
    return SemanticCache()
