"""Bitemporal rate/HSN store. Exact numbers belong in SQL, not fuzzy vectors.

SOURCE OF TRUTH = documents. Rates are EXTRACTED from official rate notifications at
ingest (ingestion.rate_tables.extract_rate_tables) and persisted to
`data/rates_extracted.json`, which survives across processes (server ingest writes it;
the serving process reads it) even without Postgres. Every extracted row keeps its
`notification_ref` + `source_url`, so an answer always traces back to the document.

Precedence at load: Postgres (if up) > extracted file (document-derived) > seed bootstrap.
`data/rates_seed.json` is a HAND-WRITTEN bootstrap for offline dev only; it is used ONLY
when no document-extracted rates exist yet, and can be disabled entirely
(rates.allow_seed_bootstrap: false, or env GST_RATES_SEED=off) for a pure-document
deployment. No rate is ever fabricated at answer time.
"""
from __future__ import annotations

import json
import os
from datetime import date
from functools import lru_cache
from typing import Optional

from ..config import DATA_DIR, get_settings
from ..logging_utils import get_logger
from ..schema import RateRow

log = get_logger("rates")

# Document-extracted rates, persisted so they outlive the ingest process (server ingest
# and serving are different processes; without Postgres this file is the hand-off).
_EXTRACTED_PATH = DATA_DIR / "rates_extracted.json"

# Bi-temporal: VALID time (effective_date..valid_to) = when the rate is/was in force;
# TRANSACTION time (tx_from..tx_to) = when WE knew it. valid_to IS NULL = in force;
# tx_to IS NULL = current knowledge. Both axes let us answer "what was the rate on
# date X, as best we knew on date Y" — the audit question. ALTERs migrate an existing
# (pre-tx) table in place.
DDL = """
CREATE TABLE IF NOT EXISTS gst_rates (
    id SERIAL PRIMARY KEY,
    hsn_code TEXT NOT NULL,
    description TEXT,
    cgst NUMERIC, sgst NUMERIC, igst NUMERIC, cess NUMERIC DEFAULT 0,
    effective_date DATE,
    valid_to DATE,
    tx_from TIMESTAMPTZ DEFAULT now(),
    tx_to   TIMESTAMPTZ,
    notification_ref TEXT,
    source_url TEXT
);
ALTER TABLE gst_rates ADD COLUMN IF NOT EXISTS tx_from TIMESTAMPTZ DEFAULT now();
ALTER TABLE gst_rates ADD COLUMN IF NOT EXISTS tx_to   TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS idx_rates_hsn ON gst_rates(hsn_code);
CREATE INDEX IF NOT EXISTS idx_rates_eff ON gst_rates(effective_date);
CREATE INDEX IF NOT EXISTS idx_rates_valid_to ON gst_rates(valid_to);
CREATE INDEX IF NOT EXISTS idx_rates_tx_to ON gst_rates(tx_to);
"""


# Highest real GST slab (40% demerit rate, 2025 rationalisation). A row above this is a
# parse artifact — e.g. "65% of the applicable rate" (leased-vehicle abatement) ingested
# as cgst=sgst=65 produced the "EVs: 130% GST" answer. Enforced at LOAD and PERSIST so a
# poisoned rates_extracted.json self-cleans on restart without a re-ingest.
_MAX_GST_RATE = 40.0


def _sane(r: RateRow) -> bool:
    total = (r.cgst or 0) + (r.sgst or 0)
    igst = r.igst or 0
    if igst > _MAX_GST_RATE or total > _MAX_GST_RATE:
        return False
    if r.cgst and r.igst and abs(total - igst) > 0.01:
        return False                     # cgst+sgst must equal igst when both known
    return True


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
            self._load_bootstrap()

    @staticmethod
    def _seed_allowed() -> bool:
        env = os.getenv("GST_RATES_SEED")
        if env is not None:
            return env.strip().lower() not in ("off", "false", "0", "no")
        try:
            return bool(get_settings().p("rates", "allow_seed_bootstrap", default=True))
        except Exception:
            return True

    def _load_bootstrap(self) -> None:
        """Load the in-memory rate table. Document-extracted rates
        (data/rates_extracted.json) are authoritative and loaded first; the hand-written
        seed is loaded ONLY when no extracted rates exist and the bootstrap is allowed."""
        loaded = 0
        if _EXTRACTED_PATH.exists():
            try:
                for r in json.loads(_EXTRACTED_PATH.read_text()):
                    row = RateRow(**r)
                    if not _sane(row):
                        log.warning("dropping insane extracted rate row (hsn=%s igst=%s "
                                    "cgst=%s notif=%s)", row.hsn_code, row.igst, row.cgst,
                                    row.notification_ref)
                        continue
                    self._mem.append(row)
                    loaded += 1
            except Exception as e:
                log.warning("rates_extracted.json unreadable (%s); ignoring", e)
        if loaded:
            log.info("loaded %d document-extracted rate rows", loaded)
            return
        if not self._seed_allowed():
            log.info("no extracted rates and seed bootstrap disabled — rate table empty "
                     "(rate queries will fall back to retrieval/general until docs ingested)")
            return
        seed = DATA_DIR / "rates_seed.json"
        if seed.exists():
            for r in json.loads(seed.read_text()):
                self._mem.append(RateRow(**r))
            log.info("loaded %d SEED (bootstrap) rate rows — ingest rate notifications to "
                     "replace these with document-extracted rates", len(self._mem))

    @property
    def connected(self) -> bool:
        """True when backed by real Postgres; False = in-memory fallback (for /health)."""
        return self._conn is not None

    def _supersede_in_mem(self, new: RateRow) -> None:
        """Bitemporal supersede for the in-memory store: when a NEW notification sets a
        rate for an HSN, an older still-open row for the same HSN is closed off
        (valid_to = the new effective_date) so a point-in-time lookup returns the row that
        was in force. Same (hsn, notification) just replaces (a re-ingest)."""
        for i, r in enumerate(self._mem):
            if r.hsn_code != new.hsn_code:
                continue
            same_notif = (r.notification_ref or "") == (new.notification_ref or "")
            if same_notif and (r.description or "").lower() == (new.description or "").lower():
                self._mem[i] = new                       # re-ingest of the same row
                return
            # different notification, currently open, and superseded by a later one
            if (r.valid_to is None and new.effective_date and r.effective_date
                    and new.effective_date > r.effective_date):
                self._mem[i] = r.model_copy(update={"valid_to": new.effective_date})
        self._mem.append(new)

    def persist_extracted(self, rows: list[RateRow]) -> int:
        """Merge document-extracted rate rows into data/rates_extracted.json (the
        cross-process, Postgres-optional store) AND the live in-memory table, with
        bitemporal supersede. Called by the ingestion pipeline. Returns rows written.
        Rows with no notification reference are dropped — an answer must cite its source.
        Rows failing the slab sanity gate (_sane) are dropped too."""
        keep = [r for r in rows if (r.notification_ref or r.source_url)]
        bad = [r for r in keep if not _sane(r)]
        for r in bad:
            log.warning("refusing to persist insane rate row (hsn=%s igst=%s cgst=%s "
                        "notif=%s)", r.hsn_code, r.igst, r.cgst, r.notification_ref)
        keep = [r for r in keep if _sane(r)]
        if not keep:
            return 0
        if self._conn is not None:
            self.upsert(keep)                            # Postgres path handles its own store
        else:
            for r in keep:
                self._supersede_in_mem(r)
        try:
            existing = json.loads(_EXTRACTED_PATH.read_text()) if _EXTRACTED_PATH.exists() else []
        except Exception:
            existing = []
        # natural-key merge on disk (hsn + notification + effective_date)
        def _key(d: dict):
            return (d.get("hsn_code"), d.get("notification_ref"), str(d.get("effective_date")))
        index = {_key(d): i for i, d in enumerate(existing)}
        for r in keep:
            d = json.loads(r.model_dump_json())
            k = _key(d)
            if k in index:
                existing[index[k]] = d
            else:
                index[k] = len(existing)
                existing.append(d)
        try:
            _EXTRACTED_PATH.parent.mkdir(parents=True, exist_ok=True)
            _EXTRACTED_PATH.write_text(json.dumps(existing, default=str, indent=1))
        except Exception as e:
            log.warning("could not persist rates_extracted.json: %s", e)
        log.info("persisted %d document-extracted rate rows (%d total on disk)",
                 len(keep), len(existing))
        return len(keep)

    def upsert(self, rows: list[RateRow]) -> None:
        # TODO(rate-grounding): rate rows should be EXTRACTED from ingested rate
        # notifications, not the static seed. The ingest pipeline is the hook — when a
        # rate-schedule doc is parsed, build RateRow(s) and call this upsert() (set
        # tx_to=now() on the superseded prior row for audit). See data/rates_seed.json
        # for the bootstrap shape. Out of scope for this task.
        if self._conn is None:
            # true upsert: replace on natural key, never append duplicates (the DB
            # self-seeds from rates_seed.json at init, so a second seed — tests,
            # scripts/smoke_queries.py — used to double every row in the answer).
            def _key(r: RateRow):
                return (r.hsn_code, r.description.lower(), str(r.effective_date),
                        r.notification_ref)
            have = {_key(r): i for i, r in enumerate(self._mem)}
            for r in rows:
                k = _key(r)
                if k in have:
                    self._mem[have[k]] = r
                else:
                    have[k] = len(self._mem)
                    self._mem.append(r)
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
               as_of: Optional[date] = None, known_as_of=None) -> list[RateRow]:
        if self._conn is None:
            return self._mem_lookup(hsn, keyword, as_of)
        clauses, params = [], []
        if hsn:
            clauses.append("hsn_code LIKE %s")
            params.append(f"{hsn}%")
        if keyword:
            clauses.append("description ILIKE %s")
            params.append(f"%{keyword}%")
        # VALID time (when the rate is in force)
        if as_of:
            clauses.append("(effective_date IS NULL OR effective_date <= %s)")
            params.append(as_of)
            clauses.append("(valid_to IS NULL OR valid_to >= %s)")
            params.append(as_of)
        else:
            clauses.append("valid_to IS NULL")  # current law
        # TRANSACTION time (what we knew, and when) — audit time-travel
        if known_as_of:
            clauses.append("tx_from <= %s")
            params.append(known_as_of)
            clauses.append("(tx_to IS NULL OR tx_to > %s)")
            params.append(known_as_of)
        else:
            clauses.append("tx_to IS NULL")     # current knowledge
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
