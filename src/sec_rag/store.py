"""Embeddings (sentence-transformers / Hugging Face, running on PyTorch)
and the ChromaDB vector store, plus corpus ingestion.

Honesty note: sentence-transformers loads a Hugging Face transformer
(all-MiniLM-L6-v2) whose encoder runs on torch. ``load_embedder`` asserts
torch is importable and logs its version, so a broken torch install fails
loudly instead of silently degrading.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from .chunking import split_text
from .config import Settings, load_settings

logger = logging.getLogger(__name__)

_EMBEDDER: SentenceTransformer | None = None


def load_embedder(model_name: str) -> SentenceTransformer:
    """Load (once) the sentence-transformer model. Verifies torch loads."""
    global _EMBEDDER
    if _EMBEDDER is None:
        import torch

        logger.info("torch %s (cuda=%s)", torch.__version__, torch.cuda.is_available())
        logger.info("loading embedding model %s", model_name)
        _EMBEDDER = SentenceTransformer(model_name)
    return _EMBEDDER


def get_client(chroma_dir: str) -> chromadb.PersistentClient:
    Path(chroma_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=chroma_dir)


def get_collection(client: chromadb.PersistentClient, name: str):
    return client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


def manifest_metadata(corpus_dir: Path) -> dict[str, dict]:
    """Per-file metadata from data/corpus/manifest.json when present."""
    manifest = corpus_dir / "manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text(encoding="utf-8"))
    return {}


def infer_metadata(filename: str) -> dict:
    """Fallback metadata from a filename like alny-10k-2026-02-12.txt."""
    m = re.match(r"([a-z]+)-(10-k|10-q)-(\d{4}-\d{2}-\d{2})", filename)
    if not m:
        return {"ticker": "", "form": "", "filing_date": "", "source_url": ""}
    return {
        "ticker": m.group(1).upper(),
        "form": m.group(2).replace("-", "-").upper(),
        "filing_date": m.group(3),
        "source_url": "",
    }


def ingest_corpus(
    settings: Settings | None = None,
    corpus_dir: str | None = None,
    reset: bool = False,
) -> dict:
    """Chunk every .txt file in the corpus dir, embed, and upsert into
    Chroma. Returns {"files": n, "chunks": n}."""
    settings = settings or load_settings()
    corpus = Path(corpus_dir or settings.corpus_dir)
    if not corpus.is_dir():
        raise FileNotFoundError(f"corpus dir not found: {corpus}")
    files = sorted(corpus.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no .txt files in {corpus}")

    embedder = load_embedder(settings.embed_model)
    client = get_client(settings.chroma_dir)
    if reset:
        try:
            client.delete_collection(settings.collection_name)
        except Exception:  # noqa: BLE001 - collection may not exist yet
            logger.debug("collection %s did not exist", settings.collection_name)
    collection = get_collection(client, settings.collection_name)

    manifest = manifest_metadata(corpus)
    total_chunks = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        meta = manifest.get(path.name) or infer_metadata(path.name)
        chunks = split_text(text, settings.chunk_size, settings.chunk_overlap)
        embeddings = embedder.encode(chunks, show_progress_bar=False).tolist()
        ids = [f"{path.stem}::chunk{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "file": path.name,
                "ticker": meta.get("ticker", ""),
                "form": meta.get("form", ""),
                "filing_date": meta.get("filing_date", ""),
                "source_url": meta.get("source_url", ""),
                "chunk_index": i,
            }
            for i in range(len(chunks))
        ]
        collection.upsert(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
        total_chunks += len(chunks)
        logger.info("ingested %s: %d chunks", path.name, len(chunks))
    return {"files": len(files), "chunks": total_chunks}


def retrieve(
    query: str,
    top_k: int = 4,
    settings: Settings | None = None,
) -> list[dict]:
    """Semantic search. Returns [{text, file, ticker, form, filing_date,
    source_url, score}] with cosine similarity (1 = identical)."""
    settings = settings or load_settings()
    embedder = load_embedder(settings.embed_model)
    client = get_client(settings.chroma_dir)
    collection = get_collection(client, settings.collection_name)
    qvec = embedder.encode([query], show_progress_bar=False).tolist()
    res = collection.query(
        query_embeddings=qvec, n_results=top_k, include=["documents", "metadatas", "distances"]
    )
    out = []
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for doc, meta, dist in zip(docs, metas, dists):
        out.append(
            {
                "text": doc,
                "file": meta.get("file", ""),
                "ticker": meta.get("ticker", ""),
                "form": meta.get("form", ""),
                "filing_date": meta.get("filing_date", ""),
                "source_url": meta.get("source_url", ""),
                "score": round(1.0 - float(dist), 4),  # cosine distance -> similarity
            }
        )
    return out
