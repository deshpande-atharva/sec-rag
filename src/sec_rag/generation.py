"""Grounded generation via Ollama.

The prompt gives the model ONLY the retrieved chunks and instructs it to
answer strictly from that context, citing the source file of each fact,
and to say the answer is not in the documents when it is not. This is
what makes the answers verifiable instead of free-form LLM output.
"""
from __future__ import annotations

import httpx

from .config import Settings, load_settings

SYSTEM_PROMPT = (
    "You answer questions using ONLY the context below, which is excerpts "
    "from SEC filings (10-K/10-Q) about drug-development programs. "
    "Rules:\n"
    "1. Answer only from the context. Do not use outside knowledge.\n"
    "2. Cite each factual claim with the source file in brackets, e.g. "
    "[alny-10k-2026-02-12.txt].\n"
    "3. If the context does not contain the answer, say exactly: "
    "\"I don't have that information in the provided documents.\"\n"
    "4. Keep the answer short (2-4 sentences) and factual."
)


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{c['file']}] {c['text']}" for c in chunks
    )
    return f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


def ollama_reachable(settings: Settings | None = None) -> bool:
    settings = settings or load_settings()
    try:
        r = httpx.get(f"{settings.ollama_host}/api/tags", timeout=5.0)
        return r.status_code == 200
    except Exception:  # noqa: BLE001 - any failure means 'not reachable'
        return False


def generate_answer(
    question: str,
    chunks: list[dict],
    settings: Settings | None = None,
) -> str:
    """Generate a grounded answer from retrieved chunks via Ollama."""
    settings = settings or load_settings()
    prompt = build_prompt(question, chunks)
    with httpx.Client(timeout=settings.ollama_timeout_s) as client:
        r = client.post(
            f"{settings.ollama_host}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0},
            },
        )
        r.raise_for_status()
        return r.json()["response"].strip()


def rag_answer(
    question: str, top_k: int = 4, settings: Settings | None = None
) -> dict:
    """Full RAG pipeline: retrieve -> generate. Returns
    {"answer": str, "sources": [{file, ticker, form, score}]}."""
    from .store import retrieve

    settings = settings or load_settings()
    chunks = retrieve(question, top_k=top_k, settings=settings)
    answer = generate_answer(question, chunks, settings=settings)
    sources = [
        {
            "file": c["file"],
            "ticker": c["ticker"],
            "form": c["form"],
            "score": c["score"],
        }
        for c in chunks
    ]
    return {"answer": answer, "sources": sources}
