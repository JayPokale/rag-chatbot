"""FastAPI service. POST /query -> grounded answer + citations + confidence.

Also serves the built React frontend (frontend/dist) at / when present, so the
whole app runs from one process. In dev, run `npm run dev` (Vite proxies API calls).
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..pipeline import answer_query
from ..schema import Answer
from ..vectorstore import get_store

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
    import json

    from ..config import DATA_DIR
    from ..ingestion import ingest_path
    from ..ingestion.crawler import walk_local
    from ..logging_utils import get_logger
    from ..rates.db import get_rates_db
    from ..schema import RateRow

    log = get_logger("api")
    try:
        if get_store().count() == 0:
            total = sum(ingest_path(p) for p in walk_local(None))
            log.info("bootstrap ingest: %d chunks", total)
        seed = DATA_DIR / "rates_seed.json"
        if seed.exists():
            get_rates_db().upsert([RateRow(**r) for r in json.loads(seed.read_text())])
    except Exception as e:  # never block startup on ingest
        log.warning("bootstrap ingest skipped: %s", e)


class QueryIn(BaseModel):
    query: str


class FeedbackIn(BaseModel):
    query: str
    answer: str
    helpful: bool
    note: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "indexed_chunks": get_store().count()}


@app.post("/query", response_model=Answer)
def query(body: QueryIn) -> Answer:
    return answer_query(body.query)


@app.get("/document/{doc_id}")
def document(doc_id: str) -> dict:
    """Full document as ordered sections (for in-app 'open document' / 'open section')."""
    return get_store().get_document(doc_id)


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
