"""FastAPI service. POST /query -> grounded answer + citations + confidence.

Also serves the built React frontend (frontend/dist) at / when present, so the
whole app runs from one process. In dev, run `npm run dev` (Vite proxies API calls).
"""
from __future__ import annotations

import os
import time as _time_mod
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..pipeline import answer_query, answer_query_stream
from ..schema import Answer
from ..vectorstore import get_ref_store, get_store

# Run with ONE uvicorn worker when using embedded Qdrant (single-writer file store).
# Extra workers each open the embedded store independently; losers fall back to an
# in-memory store and lose all indexed data. Qdrant server mode lifts this constraint.
app = FastAPI(title="GST RAG", version="0.2.0")

# CORS: default permissive for dev (Vite on :5173), but restrict in production by setting
# CORS_ORIGINS to a comma-separated allowlist (4.6 — a wildcard next to cookie auth is a
# CSRF footgun on a public deployment).
_cors = os.getenv("CORS_ORIGINS", "*")
_origins = ["*"] if _cors.strip() == "*" else [o.strip() for o in _cors.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- rate limiting (4.1): in-memory per-IP token window, no extra dependency. Guards the
# cost-DoS surface (each /query burns LLM tokens). RATE_LIMIT_PER_MIN=0 disables it. For a
# single-node demo this is enough; multi-node needs a shared store (Redis). ---
_RATE_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
_rate_hits: dict[str, deque] = {}


@app.middleware("http")
async def _rate_limit(request, call_next):
    if _RATE_PER_MIN > 0 and request.url.path.startswith(("/query", "/feedback")):
        ip = request.client.host if request.client else "unknown"
        now = _time_mod.monotonic()
        dq = _rate_hits.setdefault(ip, deque())
        while dq and now - dq[0] > 60.0:
            dq.popleft()
        if len(dq) >= _RATE_PER_MIN:
            return JSONResponse({"detail": "rate limit exceeded, slow down"}, status_code=429)
        dq.append(now)
    return await call_next(request)


def _guard_embedder() -> None:
    """503 on retrieval routes when the embedder silently fell back to hash vectors (3 /
    the historical P0) — a demo that lies is worse than one that's down. ALLOW_FAKE_EMBEDDER
    keeps local/dev runs working without the ML deps."""
    if os.getenv("ALLOW_FAKE_EMBEDDER", "").lower() in ("1", "true", "yes"):
        return
    from ..embeddings import get_embedder
    if not get_embedder().is_real:
        raise HTTPException(503, "retrieval unavailable: embedder in hash-fallback mode "
                                 "(install requirements-ml.txt or set ALLOW_FAKE_EMBEDDER=true)")

_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@app.on_event("startup")
def _bootstrap_corpus() -> None:
    """Self-ingest on boot when running the in-memory store.

    The fallback vector/rate stores are per-process, so a separate `make ingest`
    run cannot reach this server. When the store is empty, load the sample corpus
    + rate seed in-process so the API has data. No-op once a real Qdrant holds data.
    """
    from ..health import enforce_real_models
    from ..integrity import verify_legal_files
    from ..logging_utils import get_logger
    from ..version import banner

    # startup banner (author/version/build) — transparent, printed to the logs
    get_logger("startup").info(banner())
    # distribution-integrity: verify LICENSE/NOTICE ship with this copy. warn-mode by
    # default (logs + keeps running); GST_LEGAL_CHECK=error to fail fast. Documented in
    # docs/legal-verification.md. Never disables the app, never phones home.
    verify_legal_files()

    enforce_real_models()  # no-op unless REQUIRE_REAL_MODELS=true

    # 4.1: refuse to boot a production deployment still using the shipped default secret
    # (an attacker who knows it can forge session cookies). Dev (APP_ENV != production) is
    # unaffected. Only relevant when auth is enabled (APP_PASSWORD set).
    if (os.getenv("APP_ENV", "").lower() == "production" and _auth_enabled()
            and _auth_conf()[2] == "gst-demo-change-this-secret"):
        raise RuntimeError("refusing to start: APP_SECRET is the shipped default in "
                           "production — set a strong APP_SECRET.")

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
    # extended thinking (Qwen3.x reasoning) for this query. None = server default
    # (GST_THINKING); the UI toggle sends true/false explicitly.
    thinking: bool | None = None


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

    from ..integrity import missing_legal_files
    from ..version import build_info

    store = get_store()
    cache = get_cache()
    return {
        "status": "ok",
        "build": build_info(),                                           # About/version block
        "legal_files_ok": not missing_legal_files(),                     # distribution integrity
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


@app.get("/api")
def api_get(q: str, thinking: bool = False) -> dict:
    """Direct GET route for quick testing from a browser / curl:
        https://gst.jaypokale.me/api?q=conditions for input tax credit under section 16
    Returns a compact JSON: the answer text, route, confidence, and cited documents.
    Single-shot (no chat history) so it's reproducible."""
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="pass ?q=<your question>")
    ans = answer_query(q.strip(), thinking=thinking)
    return {
        "question": q.strip(),
        "answer": ans.text,
        "route": ans.route,
        "confidence": ans.confidence,
        "abstained": ans.abstained,
        "cited_documents": [
            {"label": c.label, "section": c.section_number,
             "notification": c.notification_number, "source_url": c.source_url}
            for c in (ans.citations or [])
        ],
    }


@app.post("/query", response_model=Answer)
def query(body: QueryIn) -> Answer:
    _validate_request(body)
    _guard_embedder()
    import time as _time
    from ..obs import record
    t = _time.perf_counter()
    ans = answer_query(body.query, [m.model_dump() for m in body.history], thinking=body.thinking)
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
    _guard_embedder()
    import json

    hist = [m.model_dump() for m in body.history]

    import time as _time
    from ..obs import record
    t0 = _time.perf_counter()

    def _events():
        # The pipeline has legitimately silent stretches (big-index retrieval, the
        # official-web -> internet -> general fallback chain, LLM queueing) that can
        # exceed proxy/tunnel idle timeouts — cloudflared then kills the request with
        # "context canceled" and the user sees an eternal spinner. Run the pipeline in
        # a worker thread and emit an SSE comment (": ping") whenever no real event
        # arrives within HEARTBEAT_S, so bytes keep flowing. Comments are invisible to
        # every SSE parser, including our own frontend.
        import queue
        import threading

        HEARTBEAT_S = 10.0
        q: "queue.Queue[object]" = queue.Queue()
        _DONE = object()

        def _run() -> None:
            try:
                for ev in answer_query_stream(body.query, hist, thinking=body.thinking):
                    q.put(ev)
            except Exception as e:  # pragma: no cover
                q.put({"type": "error", "message": str(e)})
            finally:
                q.put(_DONE)

        # daemon: if the client disconnects mid-answer the response generator is
        # dropped, but the pipeline thread finishes its in-flight work harmlessly.
        threading.Thread(target=_run, daemon=True).start()

        while True:
            try:
                ev = q.get(timeout=HEARTBEAT_S)
            except queue.Empty:
                yield ": ping\n\n"
                continue
            if ev is _DONE:
                break
            assert isinstance(ev, dict)
            # 2.3: record the SLO on the final event so /metrics sees streaming
            # traffic (the endpoint real users hit) — not just the /query route.
            if ev.get("type") == "final":
                ans = ev.get("answer") or {}
                record(ans.get("route", "unknown"),
                       (_time.perf_counter() - t0) * 1000,
                       bool(ans.get("abstained")),
                       (ans.get("text") or "").lstrip().startswith("[STUB"))
            yield f"data: {json.dumps(ev)}\n\n"

    return StreamingResponse(
        _events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _get_document(doc_id: str) -> dict:
    """Reassemble a document from whichever index holds it. Citations can point at the
    primary (statute) OR the secondary reference index (case-law) — the read-back
    endpoints must consult both, else every case-law 'view section' 404s because the
    doc lives only in QDRANT_PATH_REF, not the primary store."""
    doc = get_store().get_document(doc_id)
    if doc.get("sections"):
        return doc
    ref = get_ref_store()
    if ref is not None:
        rdoc = ref.get_document(doc_id)
        if rdoc.get("sections"):
            return rdoc
    return doc  # genuinely absent -> empty doc (callers 404)


@app.get("/document/{doc_id}")
def document(doc_id: str) -> dict:
    """Full document as ordered sections (for in-app 'open document' / 'open section')."""
    return _get_document(doc_id)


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
    """The cited provision IN FULL: every passage sharing the cited chunk's
    section_path, stitched in document order — a reference to §43A shows all of
    §43A, not just the sub-clause the retriever happened to cite (tester ask
    2026-07-14: 'giving only a part of section'). Short renders get the LLM
    title/body clean-up; long stitches pass through raw so the 1200-token
    cleaner can't truncate the statute. Lazy + cached — see llm/section_render."""
    from ..llm.section_render import render_section

    doc = _get_document(doc_id)
    secs = doc.get("sections") or []
    sec = next((s for s in secs if chunk_id in s.get("chunk_ids", [])), None)
    if sec is None:
        # Do NOT silently fall back to sections[0]: that surfaced an unrelated
        # provision (the Rule 31 casino clause) under every cite whose chunk the
        # old truncated scroll had dropped. A genuine miss is a 404.
        raise HTTPException(status_code=404, detail="Cited section not found in document.")
    path = sec.get("section_path")
    parts = [s for s in secs if s.get("section_path") == path] if path else [sec]
    text = "\n\n".join(p.get("text", "").strip() for p in parts if p.get("text"))
    hint = path or sec.get("heading") or sec.get("section_number") or ""
    if len(parts) == 1 or len(text) <= 4000:
        r = render_section(text, hint)
    else:
        r = {"title": hint, "text": text, "generated": False}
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


# --- shared chat store (testing aid) -------------------------------------------
# Chats made in the UI are mirrored server-side so every logged-in tester sees the
# same history (the login is a single shared credential anyway). Flat JSON file keyed
# by chat id — this deployment runs without Postgres (health: postgres=memory), so a
# file is the only store that survives restarts. PUT merges by id and never deletes,
# so two browsers syncing concurrently can't clobber each other's chats; deletes are
# explicit per-id.
import json as _json
import threading as _threading

from ..config import DATA_DIR as _DATA_DIR

_CHATS_PATH = Path(os.getenv("CHATS_PATH", str(_DATA_DIR / "chats.json")))
_chats_lock = _threading.Lock()


class ChatIn(BaseModel):
    id: str
    title: str = "Untitled"
    turns: list[dict] = []
    createdAt: int = 0   # ms epoch, matches the frontend's Date.now()
    updatedAt: int = 0   # bumped by the client on every mutation; beats a tombstone


def _load_chats() -> tuple[dict[str, dict], dict[str, int]]:
    """Returns (chats by id, tombstones id -> deleted-at ms). Tombstones make deletes
    propagate across devices: without them, any OTHER open device still holding the
    deleted chat re-PUTs it on its next change and the zombie returns. A pushed chat
    beats its tombstone only when the client touched it AFTER the delete
    (updatedAt > deleted-at) — that is how Undo survives while stale copies stay dead."""
    try:
        data = _json.loads(_CHATS_PATH.read_text())
        if isinstance(data, list):  # legacy shape (first deploy): bare chat list
            data = {"chats": data, "deleted": {}}
        chats = {c["id"]: c for c in data.get("chats", []) if c.get("id")}
        deleted = {str(k): int(v) for k, v in (data.get("deleted") or {}).items()}
        return chats, deleted
    except Exception:  # absent or corrupt file -> start empty, never 500
        return {}, {}


def _save_chats(chats: dict[str, dict], deleted: dict[str, int]) -> None:
    if len(deleted) > 500:  # keep the newest tombstones; ancient ids can't resurrect anyway
        deleted = dict(sorted(deleted.items(), key=lambda kv: kv[1], reverse=True)[:500])
    _CHATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _CHATS_PATH.with_suffix(".json.tmp")
    tmp.write_text(_json.dumps({"chats": list(chats.values()), "deleted": deleted},
                               ensure_ascii=False))
    tmp.replace(_CHATS_PATH)  # atomic: readers never see a half-written file


@app.get("/chats")
def chats_list() -> dict:
    """Shared history + tombstones. Clients drop any local chat whose id is tombstoned
    (unless they touched it after the delete), so deletes propagate across devices."""
    with _chats_lock:
        chats, deleted = _load_chats()
    return {"chats": sorted(chats.values(), key=lambda c: c.get("createdAt", 0), reverse=True),
            "deleted": deleted}


@app.put("/chats")
def chats_put(body: list[ChatIn]) -> dict:
    with _chats_lock:
        chats, deleted = _load_chats()
        for c in body:
            if not c.turns:  # empty "New chat" shells stay local-only
                continue
            if c.id in deleted and c.updatedAt <= deleted[c.id]:
                continue     # stale copy of a deleted chat -> stays dead
            deleted.pop(c.id, None)  # touched after deletion (Undo) -> resurrect
            chats[c.id] = c.model_dump()
        _save_chats(chats, deleted)
        return {"stored": len(chats)}


@app.delete("/chats/{chat_id}")
def chats_delete(chat_id: str) -> dict:
    import time as _t
    with _chats_lock:
        chats, deleted = _load_chats()
        removed = chats.pop(chat_id, None) is not None
        deleted[chat_id] = int(_t.time() * 1000)  # tombstone even if unknown here
        _save_chats(chats, deleted)
    return {"removed": removed}


# --- simple login gate (fixed credentials, signed cookie) ----------------------
# Protects the public deployment so randoms can't burn compute. Credentials + secret
# come from env (APP_USERNAME / APP_PASSWORD / APP_SECRET). The gate is OFF when
# APP_PASSWORD is unset (local dev unchanged); set it in the demo launch to enable.
import hashlib
import hmac as _hmac
import os as _os

from urllib.parse import parse_qs

from fastapi import Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

_COOKIE = "gst_session"
# expensive / data routes that must never be hit unauthenticated (API -> 401 JSON)
_API_PREFIXES = ("/query", "/document", "/section", "/metrics", "/feedback", "/trace", "/api",
                 "/chats")
# always reachable without login
_OPEN_PATHS = {"/login", "/logout", "/health", "/favicon.ico"}


def _auth_conf() -> tuple[str, str, str]:
    return (
        _os.getenv("APP_USERNAME", "admin"),
        _os.getenv("APP_PASSWORD", ""),
        _os.getenv("APP_SECRET", "gst-demo-change-this-secret"),
    )


def _auth_enabled() -> bool:
    return bool(_auth_conf()[1])  # only when a password is configured


def _expected_token() -> str:
    user, pw, secret = _auth_conf()
    return _hmac.new(secret.encode(), f"{user}:{pw}".encode(), hashlib.sha256).hexdigest()


def _is_authed(request: Request) -> bool:
    if not _auth_enabled():
        return True
    if _hmac.compare_digest(request.cookies.get(_COOKIE, ""), _expected_token()):
        return True
    # Programmatic access for test harnesses / AI agents: a static key in the
    # X-API-Key HEADER (never a URL param — URLs land in access logs) matching the
    # APP_API_KEY env. Auth stays cookie-only until that env is explicitly set.
    api_key = _os.getenv("APP_API_KEY", "")
    if api_key:
        supplied = request.headers.get("x-api-key", "")
        if supplied and _hmac.compare_digest(supplied, api_key):
            return True
    return False


@app.middleware("http")
async def _auth_gate(request: Request, call_next):
    if _auth_enabled() and not _is_authed(request):
        path = request.url.path
        if path not in _OPEN_PATHS and not path.startswith("/assets"):
            if path == "/" or not path.startswith(_API_PREFIXES):
                # browser navigation -> show the login page
                if request.method == "GET" and path == "/":
                    return HTMLResponse(_LOGIN_HTML.replace("__ERR__", ""))
                return RedirectResponse("/", status_code=303)
            # programmatic API call -> plain 401
            return JSONResponse({"detail": "login required"}, status_code=401)
    return await call_next(request)


_LOGIN_HTML = """<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>GST RAG — Login</title>
<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;
min-height:100vh;align-items:center;justify-content:center;margin:0}
.card{background:#1e293b;padding:2rem;border-radius:12px;width:320px;box-shadow:0 10px 30px #0006}
h1{font-size:1.2rem;margin:0 0 .25rem}p{color:#94a3b8;font-size:.85rem;margin:0 0 1.25rem}
input{width:100%;padding:.6rem;margin:.35rem 0;border:1px solid #334155;border-radius:6px;
background:#0f172a;color:#e2e8f0;box-sizing:border-box}
button{width:100%;padding:.6rem;margin-top:.75rem;border:0;border-radius:6px;background:#3b82f6;
color:#fff;font-weight:600;cursor:pointer}button:hover{background:#2563eb}
.err{color:#f87171;font-size:.8rem;min-height:1rem}</style></head>
<body><form class=card method=post action=/login>
<h1>GST RAG</h1><p>Restricted access — please sign in.</p>
<div class=err>__ERR__</div>
<input name=username placeholder=Username autocomplete=username autofocus>
<input name=password type=password placeholder=Password autocomplete=current-password>
<button type=submit>Sign in</button></form></body></html>"""


_APP_HTML = """<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>GST RAG</title>
<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:1.5rem;
max-width:820px;margin:auto}h1{font-size:1.3rem}.row{display:flex;gap:.5rem;margin:1rem 0}
textarea{flex:1;padding:.6rem;border:1px solid #334155;border-radius:6px;background:#1e293b;
color:#e2e8f0;min-height:60px}button{padding:.6rem 1.2rem;border:0;border-radius:6px;background:#3b82f6;
color:#fff;font-weight:600;cursor:pointer}a{color:#94a3b8;font-size:.85rem}
#out{white-space:pre-wrap;background:#1e293b;border-radius:8px;padding:1rem;margin-top:1rem;min-height:2rem}
.meta{color:#94a3b8;font-size:.8rem;margin-bottom:.5rem}</style></head>
<body><div style=display:flex;justify-content:space-between;align-items:center>
<h1>GST RAG</h1><a href=/logout>Logout</a></div>
<div class=row><textarea id=q placeholder="Ask a GST question..."></textarea></div>
<button onclick=ask()>Ask</button>
<div id=out></div>
<script>
async function ask(){const q=document.getElementById('q').value.trim();if(!q)return;
const o=document.getElementById('out');o.textContent='Thinking...';
try{const r=await fetch('/query',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({query:q,history:[]})});
if(r.status===401){location.href='/';return;}
const d=await r.json();
const c=(d.citations||[]).map(x=>x.marker+' '+(x.label||x.doc_type||'')).join('\\n');
o.innerHTML='<div class=meta>route: '+d.route+' · confidence: '+(d.confidence??'-')+
' · abstained: '+d.abstained+'</div>'+
(d.text||'').replace(/</g,'&lt;')+(c?'\\n\\n— citations —\\n'+c:'');}
catch(e){o.textContent='Error: '+e}}
</script></body></html>"""


@app.post("/login")
async def login(request: Request) -> Response:
    # parse application/x-www-form-urlencoded manually (avoids the python-multipart dep)
    form = parse_qs((await request.body()).decode())
    username = (form.get("username") or [""])[0]
    password = (form.get("password") or [""])[0]
    user, pw, _ = _auth_conf()
    if _hmac.compare_digest(username, user) and pw and _hmac.compare_digest(password, pw):
        resp = RedirectResponse("/", status_code=303)
        # session cookie (no max_age) -> cleared when the browser closes, so opening
        # the site fresh always shows the login page.
        resp.set_cookie(_COOKIE, _expected_token(), httponly=True, samesite="lax")
        return resp
    return HTMLResponse(_LOGIN_HTML.replace("__ERR__", "Invalid username or password"),
                        status_code=401)


@app.get("/logout")
def logout() -> Response:
    resp = RedirectResponse("/", status_code=303)
    resp.delete_cookie(_COOKIE)
    return resp


@app.get("/app", response_class=HTMLResponse)
def app_ui() -> str:
    """Minimal query UI (served behind the login gate)."""
    return _APP_HTML


# --- static frontend (mounted last so API routes win) ---
if not _FRONTEND_DIST.is_dir():
    # No built React app shipped -> serve the minimal login/query UI at "/".
    @app.get("/", response_class=HTMLResponse)
    def _root() -> str:
        return _APP_HTML        # auth middleware shows _LOGIN_HTML first if not signed in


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
