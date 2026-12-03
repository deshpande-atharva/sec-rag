"""Live end-to-end test: real retrieval + real Ollama generation.

Runs only with OLLAMA_LIVE=1 and a reachable Ollama server plus an
ingested corpus (data/chroma). Skipped in CI.
"""
import os

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def live_client():
    from sec_rag.app import app
    from sec_rag.generation import ollama_reachable

    if os.getenv("OLLAMA_LIVE") != "1":
        pytest.skip("set OLLAMA_LIVE=1 to run the live end-to-end test")
    if not ollama_reachable():
        pytest.skip("Ollama is not reachable")
    c = TestClient(app)
    health = c.get("/health").json()
    if not health.get("collection_count"):
        pytest.skip("corpus is not ingested (run: python -m sec_rag.cli ingest)")
    return c


def test_live_ask_alnylam(live_client):
    r = live_client.post(
        "/ask",
        json={"question": "What drug does Alnylam sell for hereditary ATTR amyloidosis?", "top_k": 3},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"], "empty answer from live Ollama"
    # Alnylam sells two drugs for hATTR amyloidosis; any is a correct answer.
    answer_lower = body["answer"].lower()
    assert any(
        name in answer_lower
        for name in ("onpattro", "patisiran", "amvuttra", "vutrisiran")
    ), f"answer names no known hATTR drug: {body['answer']!r}"
    assert body["sources"]
    assert body["sources"][0]["ticker"] == "ALNY"
