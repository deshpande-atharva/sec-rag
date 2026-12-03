"""Configuration via environment variables (with sane defaults)."""
from __future__ import annotations

import os
from dataclasses import dataclass

# This VM's NO_PROXY contains bracketed IPv6 entries ('[::1]') that make
# httpx raise InvalidURL when constructing any client. Strip them at
# import time; the egress proxy (env https_proxy) is still used for
# external hosts, and localhost stays in the list.
for _k in ("no_proxy", "NO_PROXY"):
    os.environ[_k] = ",".join(
        x for x in os.environ.get(_k, "").split(",") if not x.startswith("[")
    )


@dataclass(frozen=True)
class Settings:
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: str = "data/chroma"
    collection_name: str = "sec_drug_rag"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"
    ollama_timeout_s: float = 300.0
    chunk_size: int = 800
    chunk_overlap: int = 200
    top_k: int = 4
    corpus_dir: str = "data/corpus"


def load_settings() -> Settings:
    return Settings(
        embed_model=os.getenv("SEC_RAG_EMBED_MODEL", Settings.embed_model),
        chroma_dir=os.getenv("SEC_RAG_CHROMA_DIR", Settings.chroma_dir),
        collection_name=os.getenv("SEC_RAG_COLLECTION", Settings.collection_name),
        ollama_host=os.getenv("OLLAMA_HOST", Settings.ollama_host),
        ollama_model=os.getenv("SEC_RAG_OLLAMA_MODEL", Settings.ollama_model),
        ollama_timeout_s=float(os.getenv("SEC_RAG_OLLAMA_TIMEOUT_S", "300")),
        chunk_size=int(os.getenv("SEC_RAG_CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("SEC_RAG_CHUNK_OVERLAP", "200")),
        top_k=int(os.getenv("SEC_RAG_TOP_K", "4")),
        corpus_dir=os.getenv("SEC_RAG_CORPUS_DIR", Settings.corpus_dir),
    )
