"""Unit tests for overlapping chunking (no model needed)."""
import itertools

from sec_rag.chunking import split_text


def test_empty():
    assert split_text("") == []
    assert split_text("   \n  ") == []


def test_short_text_is_one_chunk():
    assert split_text("hello world", chunk_size=800) == ["hello world"]


def test_chunks_bounded_by_size():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 200


def test_overlap_shares_words():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = split_text(text, chunk_size=60, chunk_overlap=30)
    assert len(chunks) >= 3
    # Consecutive chunks must share at least one word (the overlap).
    for a, b in itertools.pairwise(chunks):
        assert set(a.split()) & set(b.split())


def test_no_word_is_split():
    text = " ".join(["abcdefghij"] * 200)
    chunks = split_text(text, chunk_size=100, chunk_overlap=20)
    for c in chunks:
        assert all(len(w) == 10 for w in c.split())


def test_overlap_must_be_smaller_than_size():
    import pytest

    with pytest.raises(ValueError):
        split_text("abc def", chunk_size=10, chunk_overlap=10)
