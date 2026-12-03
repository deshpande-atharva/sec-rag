"""FastAPI service for SEC Drug RAG.

GET  /health  -> {"status", "collection_count", "ollama_reachable",
                  "embed_model", "ollama_model"}
POST /ask     -> {"answer", "sources": [{file, ticker, form, score}]}

The RAG pipeline is called through the `generation` module so tests can
monkeypatch `sec_rag.generation.rag_answer` without touching the app.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import generation
from .config import load_settings

app = FastAPI(title="SEC Drug RAG", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(4, ge=1, le=10)


class Source(BaseModel):
    file: str
    ticker: str
    form: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    settings = load_settings()
    count: int | None = None
    try:
        from .store import get_client, get_collection

        client = get_client(settings.chroma_dir)
        count = get_collection(client, settings.collection_name).count()
    except Exception:  # noqa: BLE001 - health must stay up if the store is absent
        count = None
    return {
        "status": "ok",
        "collection_count": count,
        "ollama_reachable": generation.ollama_reachable(settings),
        "embed_model": settings.embed_model,
        "ollama_model": settings.ollama_model,
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    settings = load_settings()
    if not generation.ollama_reachable(settings):
        raise HTTPException(
            status_code=503,
            detail="Ollama is not reachable. Start it (`ollama serve`) "
            "and pull the model (`ollama pull llama3.2:1b`).",
        )
    result = generation.rag_answer(req.question, top_k=req.top_k, settings=settings)
    return AskResponse(answer=result["answer"], sources=result["sources"])
