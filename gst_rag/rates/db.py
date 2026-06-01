"""Bitemporal rate/HSN store. Exact numbers belong in SQL, not fuzzy vectors.

Postgres in production; in-memory fallback (seeded from data/rates_seed.json if
present) so rate queries work offline.
"""
from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from typing import Optional

from ..config import DATA_DIR, get_settings
from ..logging_utils import get_logger
from ..schema import RateRow

log = get_logger("rates")

DDL = """
CREATE TABLE IF NOT EXISTS gst_rates (
    id SERIAL PRIMARY KEY,
    hsn_code TEXT NOT NULL,
    description TEXT,
    cgst NUMERIC, sgst NUMERIC, igst NUMERIC, cess NUMERIC DEFAULT 0,
    effective_date DATE,
    valid_to DATE,                 -- bitemporal: NULL = current
    notification_ref TEXT,
    source_url TEXT
);
CREATE INDEX IF NOT EXISTS idx_rates_hsn ON gst_rates(hsn_code);
"""


class RatesDB:
    def __init__(self) -> None:
        self._conn = None
        self._mem: list[RateRow] = []
        try:
            import psycopg

            self._conn = psycopg.connect(get_settings().pg_dsn, connect_timeout=3)
            with self._conn.cursor() as cur:
                cur.execute(DDL)
            self._conn.commit()
            log.info("connected postgres rates")
        except Exception as e:
            log.warning("postgres unavailable, in-memory rates: %s", e)
            self._load_seed()

    def _load_seed(self) -> None:
        seed = DATA_DIR / "rates_seed.json"
        if seed.exists():
            for r in json.loads(seed.read_text()):
                self._mem.append(RateRow(**r))

    def upsert(self, rows: list[RateRow]) -> None:
        if self._conn is None:
            self._mem.extend(rows)
            return
        with self._conn.cursor() as cur:
            for r in rows:
                cur.execute(
                    "INSERT INTO gst_rates (hsn_code,description,cgst,sgst,igst,cess,"
                    "effective_date,valid_to,notification_ref,source_url) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (r.hsn_code, r.description, r.cgst, r.sgst, r.igst, r.cess,
                     r.effective_date, r.valid_to, r.notification_ref, r.source_url),
                )
        self._conn.commit()

    def lookup(self, hsn: Optional[str] = None, keyword: Optional[str] = None,
               as_of: Optional[date] = None) -> list[RateRow]:
        if self._conn is None:
            return self._mem_lookup(hsn, keyword, as_of)
        clauses, params = [], []
        if hsn:
            clauses.append("hsn_code LIKE %s")
            params.append(f"{hsn}%")
        if keyword:
            clauses.append("description ILIKE %s")
            params.append(f"%{keyword}%")
        if as_of:
            clauses.append("(effective_date IS NULL OR effective_date <= %s)")
            params.append(as_of)
            clauses.append("(valid_to IS NULL OR valid_to >= %s)")
            params.append(as_of)
        else:
            clauses.append("valid_to IS NULL")  # current law
        where = " AND ".join(clauses) or "TRUE"
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT hsn_code,description,cgst,sgst,igst,cess,effective_date,valid_to,"
                f"notification_ref,source_url FROM gst_rates WHERE {where} LIMIT 20",
                params,
            )
            cols = ["hsn_code", "description", "cgst", "sgst", "igst", "cess",
                    "effective_date", "valid_to", "notification_ref", "source_url"]
            return [RateRow(**dict(zip(cols, row))) for row in cur.fetchall()]

    def _mem_lookup(self, hsn, keyword, as_of) -> list[RateRow]:
        out = []
        for r in self._mem:
            if hsn and not r.hsn_code.startswith(hsn):
                continue
            if keyword and keyword.lower() not in (r.description or "").lower():
                continue
            if as_of and r.effective_date and r.effective_date > as_of:
                continue
            if not as_of and r.valid_to is not None:
                continue
            out.append(r)
        return out[:20]


@lru_cache
def get_rates_db() -> RatesDB:
    return RatesDB()
