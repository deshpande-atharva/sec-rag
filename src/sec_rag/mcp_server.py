"""MCP server for SEC Drug RAG (stdio transport).

Tools:
  - search_docs(query, top_k): semantic search over the SEC corpus.
  - ask(question, top_k): full RAG answer (retrieve + Ollama generate).

Run:  python -m sec_rag.mcp_server
The embedding model loads lazily on the first tool call.
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .config import load_settings
from .generation import rag_answer
from .store import retrieve

mcp = FastMCP("sec-drug-rag")


@mcp.tool()
def search_docs(query: str, top_k: int = 4) -> list[dict]:
    """Semantic search over SEC drug-pipeline filings. Returns matching
    chunks with source file, ticker, form and similarity score."""
    settings = load_settings()
    hits = retrieve(query, top_k=top_k, settings=settings)
    return [
        {
            "text": h["text"],
            "file": h["file"],
            "ticker": h["ticker"],
            "form": h["form"],
            "filing_date": h["filing_date"],
            "score": h["score"],
        }
        for h in hits
    ]


@mcp.tool()
def ask(question: str, top_k: int = 4) -> dict:
    """Answer a question from the SEC filings using retrieval-augmented
    generation (Ollama). Returns {"answer", "sources"}."""
    settings = load_settings()
    return rag_answer(question, top_k=top_k, settings=settings)


if __name__ == "__main__":
    mcp.run()
