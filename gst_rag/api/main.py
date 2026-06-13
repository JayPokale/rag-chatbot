"""FastAPI service. POST /query -> grounded answer + citations + confidence.

Also serves the built React frontend (frontend/dist) at / when present, so the
whole app runs from one process. In dev, run `npm run dev` (Vite proxies API calls).
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..pipeline import answer_query, answer_query_stream
from ..schema import Answer
from ..vectorstore import get_store

# Run with ONE uvicorn worker when using embedded Qdrant (single-writer file store).
# Extra workers each open the embedded store independently; losers fall back to an
# in-memory store and lose all indexed data. Qdrant server mode lifts this constraint.
app = FastAPI(title="GST RAG", version="0.2.0")

# Permissive CORS — dev convenience (Vite on :5173 hitting :8000 directly).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@app.on_event("startup")
def _bootstrap_corpus() -> None:
    """Self-ingest on boot when running the in-memory store.

    The fallback vector/rate stores are per-process, so a separate `make ingest`
    run cannot reach this server. When the store is empty, load the sample corpus
    + rate seed in-process so the API has data. No-op once a real Qdrant holds data.
    """
    from ..health import enforce_real_models
    enforce_real_models()  # no-op unless REQUIRE_REAL_MODELS=true

    import json

    from ..config import DATA_DIR
    from ..ingestion import ingest_path
    from ..ingestion.crawler import walk_local
    from ..logging_utils import get_logger
    from ..rates.db import get_rates_db
    from ..schema import RateRow

    import threading

    log = get_logger("api")

    # Rate seed is cheap + structured -> load synchronously so the SQL route is
    # ready immediately. In-memory mode already self-seeds in RatesDB.__init__, so
    # only Postgres needs an explicit upsert -- and only when empty, else every row
    # duplicates on each startup (HSN appears twice in results).
    try:
        seed = DATA_DIR / "rates_seed.json"
        db = get_rates_db()
        if seed.exists() and db._conn is not None and not db.lookup():
            db.upsert([RateRow(**r) for r in json.loads(seed.read_text())])
    except Exception as e:
        log.warning("rate seed skipped: %s", e)

    # Instantiate the vector store ONCE here, in the main thread, before any
    # request or background thread touches it. Embedded (file-mode) Qdrant allows
    # only one client per process; letting two threads race get_store() makes the
    # loser fall back to in-memory. Populating the lru_cache first avoids that.
    store = get_store()
    count = store.count()
    log.info("vector store ready: %d chunks", count)

    # Persistent store already has data -> nothing to embed, skip entirely.
    if count > 0:
        return

    # Empty store (in-memory mode): embed data/raw in a background daemon thread so
    # the API is live immediately and the corpus fills progressively.
    def _ingest_corpus() -> None:
        try:
            total = sum(ingest_path(p) for p in walk_local(None))
            log.info("bootstrap ingest complete: %d chunks", total)
        except Exception as e:  # never crash on ingest
            log.warning("bootstrap ingest failed: %s", e)

    threading.Thread(target=_ingest_corpus, name="bootstrap-ingest", daemon=True).start()
    log.info("bootstrap ingest started in background")


@app.on_event("startup")
def _warm_nli() -> None:
    """Warm-load the NLI model off the request path (daemon thread).

    Mirrors the bootstrap-ingest daemon pattern: the API is live immediately;
    the first high-confidence query simply races the warm-load to finish.
    Gated by verifier.nli_warm (default true) AND skip_above_confidence > 0
    (if the verifier LLM pass is always skipped, NLI never runs anyway).
    """
    from ..config import get_settings
    from ..logging_utils import get_logger
    import threading

    log = get_logger("api")
    try:
        cfg = get_settings()
        if not cfg.p("verifier", "nli_warm", default=True):
            return
        if cfg.p("verifier", "skip_above_confidence", default=0.85) <= 0:
            return

        def _do_warm():
            try:
                from ..llm.nli import warm
                ok = warm()
                log.info("NLI warm-load: %s", "ready" if ok else "model absent (skipped)")
            except Exception as e:
                log.warning("NLI warm-load failed: %s", e)

        threading.Thread(target=_do_warm, name="nli-warm", daemon=True).start()
        log.info("NLI warm-load started in background")
    except Exception as e:
        log.warning("NLI warm-load hook error: %s", e)


@app.on_event("startup")
def _bootstrap_graph() -> None:
    """Cross-process graph safety net. index_chunk runs in the INGEST process, so when
    the graph backend is in-memory (Neo4j down) the API process would query an empty
    graph and multi-hop would be a no-op. If Neo4j is connected the graph persists from
    ingest (skip). Otherwise replay index_chunk over the chunks already in the vector
    store so cross-reference traversal works in fallback mode too. Idempotent."""
    from ..graph import get_graph
    from ..logging_utils import get_logger
    from ..vectorstore import get_store

    log = get_logger("api")
    try:
        graph = get_graph()
        if graph.connected:
            log.info("neo4j graph connected (%d provisions)", graph.node_count())
            return
        store = get_store()
        if store.count() == 0:
            # empty store: pure in-memory mode populates the graph in-process during the
            # background bootstrap ingest above, so no replay is needed.
            return
        n = graph.replay(store.iter_chunks())
        log.info("graph replay (in-memory fallback): %d chunks -> %d provisions",
                 n, graph.node_count())
    except Exception as e:  # never crash startup on the graph
        log.warning("graph replay skipped: %s", e)


class Msg(BaseModel):
    role: str          # "user" | "assistant"
    content: str


class QueryIn(BaseModel):
    query: str
    # prior turns (oldest first), excluding the current query; used to resolve
    # follow-ups into a standalone question. Empty for the first turn of a chat.
    history: list[Msg] = []


class FeedbackIn(BaseModel):
    query: str
    answer: str
    helpful: bool
    note: str | None = None


def _validate_request(body: QueryIn) -> None:
    """Raise HTTP 413 when query or history exceed configured limits."""
    from ..config import get_settings
    cfg = get_settings()
    max_chars = cfg.p("api", "max_query_chars", default=2000)
    max_turns = cfg.p("api", "max_history_turns", default=24)
    if len(body.query) > max_chars:
        raise HTTPException(413, f"query too long (max {max_chars} chars)")
    if len(body.history) > max_turns:
        raise HTTPException(413, f"history too long (max {max_turns} turns)")


@app.get("/health")
def health(deep: bool = False) -> dict:
    """Per-backend status so it's visible which path is live vs degraded to fallback."""
    from ..cache import get_cache
    from ..graph import get_graph
    from ..health import model_status
    from ..rates.db import get_rates_db

    store = get_store()
    cache = get_cache()
    return {
        "status": "ok",
        "indexed_chunks": store.count(),
        "graph_provisions": get_graph().node_count(),
        "backends": {
            "qdrant": store.backend,                                      # server|embedded|memory
            "postgres": "connected" if get_rates_db().connected else "memory",
            "redis": cache.backend,                                       # connected|memory
            "neo4j": "connected" if get_graph().connected else "memory",
        },
        "cache_search": cache.search_backend,                            # redisearch|scan|memory
        "models": model_status(deep=deep),
    }


@app.get("/metrics")
def metrics() -> dict:
    """Per-route SLO snapshot: counts, abstain/stub rates, latency p50/p95 (v2 OBS)."""
    from ..obs import snapshot
    return snapshot()


@app.post("/query", response_model=Answer)
def query(body: QueryIn) -> Answer:
    _validate_request(body)
    import time as _time
    from ..obs import record
    t = _time.perf_counter()
    ans = answer_query(body.query, [m.model_dump() for m in body.history])
    record(ans.route, (_time.perf_counter() - t) * 1000, ans.abstained,
           (ans.text or "").lstrip().startswith("[STUB"))
    return ans


@app.post("/query/stream")
def query_stream(body: QueryIn) -> StreamingResponse:
    """Server-Sent Events: streams `meta` -> `token`* -> `final` as JSON lines.

    Tokens are the live (unverified) draft; the `final` event carries the
    verified answer, citations and confidence. See pipeline.answer_query_stream.
    """
    _validate_request(body)  # validate before building StreamingResponse so 413 is plain JSON
    import json

    hist = [m.model_dump() for m in body.history]

    def _events():
        try:
            for ev in answer_query_stream(body.query, hist):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:  # pragma: no cover
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        _events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/document/{doc_id}")
def document(doc_id: str) -> dict:
    """Full document as ordered sections (for in-app 'open document' / 'open section')."""
    return get_store().get_document(doc_id)


def _clean_heading(h: str | None, title: str | None) -> str | None:
    """Keep a heading only if it's a real, short, mojibake-free label — scanned PDFs
    leave junk like 'o t lr rl >o'>t' or a whole sentence misdetected as a heading."""
    import re

    from ..citations.resolver import _MOJI

    if not h:
        return None
    h = h.strip()
    if any(c in _MOJI for c in h) or len(h) > 80:
        return None
    if not re.search(r"[A-Za-z]{3}", h):                  # 'o t lr rl', 'o'>t'
        return None
    if h.endswith(":") or h.count(" ") >= 8:              # a sentence, not a heading
        return None
    if title:                                             # echoes/expands the title
        tl, hl = title.lower(), h.lower()
        if hl in tl or tl in hl:
            return None
    return h


def _clean_secnum(n, path: str | None) -> str | None:
    """Show the section/rule number only if the section path actually backs it —
    the doc-level section_number ('19') is a whole-PDF artifact, not this chunk's."""
    import re

    if not n:
        return None
    if re.search(rf"\b(?:Section|Rule)\s+{re.escape(str(n))}\b", path or "", re.I):
        return str(n)
    return None


@app.get("/section/{doc_id}/{chunk_id}")
def section(doc_id: str, chunk_id: str) -> dict:
    """One cited provision, with an LLM-cleaned title + body (raw passthrough if
    the LLM is offline/throttled). Lazy + cached — see llm/section_render."""
    from ..llm.section_render import render_section

    doc = get_store().get_document(doc_id)
    secs = doc.get("sections") or []
    sec = next((s for s in secs if chunk_id in s.get("chunk_ids", [])), None)
    if sec is None:
        # Do NOT silently fall back to sections[0]: that surfaced an unrelated
        # provision (the Rule 31 casino clause) under every cite whose chunk the
        # old truncated scroll had dropped. A genuine miss is a 404.
        raise HTTPException(status_code=404, detail="Cited section not found in document.")
    hint = sec.get("section_path") or sec.get("heading") or sec.get("section_number") or ""
    r = render_section(sec.get("text", ""), hint)
    return {
        "doc_id": doc_id,
        "title": r["title"] or doc.get("title"),
        "doc_type": doc.get("doc_type"),
        "source_url": doc.get("source_url"),
        "effective_date": doc.get("effective_date"),
        "section_number": _clean_secnum(sec.get("section_number"), sec.get("section_path")),
        "section_path": sec.get("section_path"),
        "heading": _clean_heading(sec.get("heading"), r["title"]),
        "text": r["text"],
        "generated": r["generated"],
    }


@app.get("/trace/{query_id}")
def get_trace(query_id: str) -> dict:
    """Debug: per-stage timings for a query (requires trace.enabled in pipeline.yaml).
    Returns the stage list from the most recent trace file that contains query_id.
    Does NOT expose full chunk text — only scores and counts."""
    from ..config import get_settings
    if not get_settings().p("trace", "api_enabled", default=False):
        raise HTTPException(404, "trace API disabled")
    import json
    from pathlib import Path
    trace_dir = Path(__file__).resolve().parents[2] / "eval-out"
    stages = []
    if trace_dir.exists():
        for f in sorted(trace_dir.glob("trace-*.jsonl"), reverse=True):
            try:
                for line in f.read_text().splitlines():
                    rec = json.loads(line)
                    if rec.get("query_id") == query_id:
                        # Strip full text payloads before returning
                        safe = {k: v for k, v in rec.items()
                                if k not in ("ctx", "text", "answer")}
                        stages.append(safe)
            except Exception:
                pass
            if stages:
                break
    return {"query_id": query_id, "stages": stages}


@app.post("/feedback")
def feedback(body: FeedbackIn) -> dict:
    """Feedback loop hook: logged for hard-negative mining + embed fine-tune."""
    from ..logging_utils import audit

    audit(body.query, {"feedback": body.helpful, "note": body.note, "answer": body.answer[:500]})
    return {"recorded": True}


# --- static frontend (mounted last so API routes win) ---
if _FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=_FRONTEND_DIST / "assets"), name="assets")

    @app.get("/")
    def _index() -> FileResponse:
        return FileResponse(_FRONTEND_DIST / "index.html")

    @app.get("/{path:path}")
    def _spa(path: str) -> FileResponse:
        # serve real files if they exist, else fall back to index.html (SPA routing)
        target = _FRONTEND_DIST / path
        if target.is_file():
            return FileResponse(target)
        return FileResponse(_FRONTEND_DIST / "index.html")
