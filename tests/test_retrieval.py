"""Retrieval tests with the real embedding model (small fixture corpus)."""
import pytest

from sec_rag.config import Settings
from sec_rag.store import get_client, get_collection, load_embedder

ALNY_DOC = (
    "ONPATTRO (patisiran) is Alnylam's RNAi therapeutic for the treatment "
    "of polyneuropathy caused by hereditary transthyretin-mediated "
    "amyloidosis (hATTR amyloidosis) in adults. AMVUTTRA (vutrisiran) is "
    "also approved for hATTR amyloidosis with polyneuropathy."
)
WVE_DOC = (
    "Wave Life Sciences is developing WVE-006, an RNA editing therapeutic "
    "for alpha-1 antitrypsin deficiency, and WVE-N531, an exon-skipping "
    "oligonucleotide for Duchenne muscular dystrophy."
)


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    """Ingest two tiny docs into a temp Chroma collection."""
    tmp = tmp_path_factory.mktemp("chroma")
    s = Settings(chroma_dir=str(tmp), collection_name="test_sec_rag")
    embedder = load_embedder(s.embed_model)
    client = get_client(s.chroma_dir)
    coll = get_collection(client, s.collection_name)
    coll.upsert(
        ids=["alny::0", "wve::0"],
        documents=[ALNY_DOC, WVE_DOC],
        embeddings=embedder.encode([ALNY_DOC, WVE_DOC], show_progress_bar=False).tolist(),
        metadatas=[
            {"file": "alny.txt", "ticker": "ALNY", "form": "10-K",
             "filing_date": "2026-02-12", "source_url": "", "chunk_index": 0},
            {"file": "wve.txt", "ticker": "WVE", "form": "10-K",
             "filing_date": "2026-02-26", "source_url": "", "chunk_index": 0},
        ],
    )
    return s


def test_retrieval_finds_alnylam_drug(settings):
    from sec_rag.store import retrieve

    hits = retrieve(
        "What drug does Alnylam sell for hereditary ATTR amyloidosis?",
        top_k=2, settings=settings,
    )
    assert hits, "no hits returned"
    assert hits[0]["ticker"] == "ALNY", f"top hit was {hits[0]['ticker']}"
    assert "ONPATTRO" in hits[0]["text"] or "patisiran" in hits[0]["text"]
    assert 0.0 < hits[0]["score"] <= 1.0


def test_retrieval_finds_wave_drug(settings):
    from sec_rag.store import retrieve

    hits = retrieve(
        "Which Wave Life Sciences drug is for Duchenne muscular dystrophy?",
        top_k=2, settings=settings,
    )
    assert hits[0]["ticker"] == "WVE"
    assert "WVE-N531" in hits[0]["text"]
