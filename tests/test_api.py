"""API tests: /ask via TestClient with the LLM call mocked (real retrieval)."""
import pytest
from fastapi.testclient import TestClient

from sec_rag.config import Settings
from sec_rag.store import get_client, get_collection, load_embedder

ALNY_DOC = (
    "ONPATTRO (patisiran) is Alnylam's RNAi therapeutic for hereditary "
    "transthyretin-mediated amyloidosis (hATTR amyloidosis)."
)


@pytest.fixture
def client(tmp_path_factory, monkeypatch):
    tmp = tmp_path_factory.mktemp("chroma_api")
    settings = Settings(chroma_dir=str(tmp), collection_name="test_api")
    embedder = load_embedder(settings.embed_model)
    coll = get_collection(get_client(settings.chroma_dir), settings.collection_name)
    coll.upsert(
        ids=["alny::0"],
        documents=[ALNY_DOC],
        embeddings=embedder.encode([ALNY_DOC], show_progress_bar=False).tolist(),
        metadatas=[{"file": "alny.txt", "ticker": "ALNY", "form": "10-K",
                    "filing_date": "2026-02-12", "source_url": "", "chunk_index": 0}],
    )
    # Point the app at the temp collection and mock only the LLM call.
    monkeypatch.setenv("SEC_RAG_CHROMA_DIR", str(tmp))
    monkeypatch.setenv("SEC_RAG_COLLECTION", "test_api")
    import sec_rag.generation as gen

    monkeypatch.setattr(gen, "ollama_reachable", lambda settings=None: True)
    monkeypatch.setattr(
        gen, "generate_answer",
        lambda q, chunks, settings=None: "ONPATTRO treats hATTR amyloidosis [alny.txt].",
    )
    from sec_rag.app import app

    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["collection_count"] == 1


def test_ask_returns_answer_and_sources(client):
    r = client.post("/ask", json={"question": "What treats hATTR amyloidosis?", "top_k": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("ONPATTRO")
    assert len(body["sources"]) == 1
    assert body["sources"][0]["file"] == "alny.txt"
    assert body["sources"][0]["ticker"] == "ALNY"
    assert 0.0 < body["sources"][0]["score"] <= 1.0


def test_ask_rejects_empty_question(client):
    r = client.post("/ask", json={"question": "", "top_k": 1})
    assert r.status_code == 422
