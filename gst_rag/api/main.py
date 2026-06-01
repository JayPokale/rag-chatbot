"""FastAPI service. POST /query -> grounded answer + citations + confidence."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from ..pipeline import answer_query
from ..schema import Answer
from ..vectorstore import get_store

app = FastAPI(title="GST RAG", version="0.2.0")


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


@app.post("/feedback")
def feedback(body: FeedbackIn) -> dict:
    """Feedback loop hook: logged for hard-negative mining + embed fine-tune."""
    from ..logging_utils import audit

    audit(body.query, {"feedback": body.helpful, "note": body.note, "answer": body.answer[:500]})
    return {"recorded": True}
