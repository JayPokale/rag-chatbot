"""Observability (v2 OBS node): in-process per-route metrics + SLO snapshot.

Lightweight, thread-safe, zero-dependency. Records one sample per served query
(route, latency, abstained, stub) and exposes a snapshot for GET /metrics — counts,
abstain/stub rates, and latency p50/p95 per route. A bounded ring buffer per route
keeps memory flat. Never raises; metrics must never break a query.
"""
from __future__ import annotations

import threading
from collections import defaultdict

_LOCK = threading.Lock()
_MAX = 1000  # keep the last N latencies per route for percentiles


class _Metrics:
    def __init__(self) -> None:
        self._r: dict[str, dict] = defaultdict(
            lambda: {"n": 0, "abstain": 0, "stub": 0, "lat": []}
        )

    def record(self, route: str, ms: float, abstained: bool, stub: bool) -> None:
        try:
            with _LOCK:
                d = self._r[route or "unknown"]
                d["n"] += 1
                d["abstain"] += int(bool(abstained))
                d["stub"] += int(bool(stub))
                d["lat"].append(float(ms))
                if len(d["lat"]) > _MAX:
                    del d["lat"][:-_MAX]
        except Exception:  # pragma: no cover - metrics never break a request
            pass

    def snapshot(self) -> dict:
        with _LOCK:
            by_route = {}
            total = 0
            for route, d in self._r.items():
                n = d["n"]
                total += n
                lat = sorted(d["lat"])

                def pct(q: float):
                    if not lat:
                        return None
                    return round(lat[min(len(lat) - 1, int(len(lat) * q))], 1)

                by_route[route] = {
                    "count": n,
                    "abstain_rate": round(d["abstain"] / n, 3) if n else 0.0,
                    "stub_rate": round(d["stub"] / n, 3) if n else 0.0,
                    "latency_p50_ms": pct(0.5),
                    "latency_p95_ms": pct(0.95),
                }
            return {"total_queries": total, "by_route": by_route}


_M = _Metrics()


def record(route: str, ms: float, abstained: bool, stub: bool) -> None:
    _M.record(route, ms, abstained, stub)


def snapshot() -> dict:
    return _M.snapshot()
