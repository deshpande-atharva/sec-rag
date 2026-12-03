"""MCP tests.

1. Through the SDK: spawn the real server over stdio, list tools, and call
   search_docs (real retrieval against a small temp collection).
2. Direct: call the ask tool function with the LLM call mocked.
"""
import os
import sys

import pytest

from sec_rag.config import Settings
from sec_rag.store import get_client, get_collection, load_embedder

ALNY_DOC = (
    "ONPATTRO (patisiran) is Alnylam's RNAi therapeutic for hereditary "
    "transthyretin-mediated amyloidosis (hATTR amyloidosis)."
)


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("chroma_mcp")
    s = Settings(chroma_dir=str(tmp), collection_name="test_mcp")
    embedder = load_embedder(s.embed_model)
    coll = get_collection(get_client(s.chroma_dir), s.collection_name)
    coll.upsert(
        ids=["alny::0"],
        documents=[ALNY_DOC],
        embeddings=embedder.encode([ALNY_DOC], show_progress_bar=False).tolist(),
        metadatas=[{"file": "alny.txt", "ticker": "ALNY", "form": "10-K",
                    "filing_date": "2026-02-12", "source_url": "", "chunk_index": 0}],
    )
    return s


@pytest.mark.asyncio
async def test_mcp_server_lists_tools_and_searches(settings):
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(project_root, "src")
    env["SEC_RAG_CHROMA_DIR"] = settings.chroma_dir
    env["SEC_RAG_COLLECTION"] = settings.collection_name
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "sec_rag.mcp_server"],
        env=env,
    )
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
            await session.initialize()
            tools = await session.list_tools()
            names = [t.name for t in tools.tools]
            assert "search_docs" in names
            assert "ask" in names

            result = await session.call_tool(
                "search_docs",
                {"query": "What treats hATTR amyloidosis?", "top_k": 1},
            )
            assert not result.isError
            text = result.content[0].text
            assert "alny.txt" in text
            assert "ONPATTRO" in text or "patisiran" in text


def test_mcp_ask_tool_with_mocked_llm(settings, monkeypatch):
    import sec_rag.generation as gen
    from sec_rag.mcp_server import ask

    monkeypatch.setenv("SEC_RAG_CHROMA_DIR", settings.chroma_dir)
    monkeypatch.setenv("SEC_RAG_COLLECTION", settings.collection_name)
    monkeypatch.setattr(
        gen, "generate_answer",
        lambda q, chunks, settings=None: "ONPATTRO treats hATTR amyloidosis [alny.txt].",
    )
    result = ask.fn("What treats hATTR amyloidosis?", top_k=1) \
        if hasattr(ask, "fn") else ask("What treats hATTR amyloidosis?", top_k=1)
    assert result["answer"].startswith("ONPATTRO")
    assert result["sources"][0]["file"] == "alny.txt"
