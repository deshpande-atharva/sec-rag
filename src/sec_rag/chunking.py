"""Overlapping chunking of plain text.

Chunks are built word-by-word so no word is split; consecutive chunks
share ``overlap`` characters of context. Deterministic and dependency-free.
"""
from __future__ import annotations

import re


def split_text(text: str, chunk_size: int = 800, chunk_overlap: int = 200) -> list[str]:
    """Split *text* into overlapping chunks.

    - Each chunk is at most ``chunk_size`` characters.
    - Consecutive chunks overlap by up to ``chunk_overlap`` characters.
    - Chunks break on whitespace only (words are never split).
    - Returns at least one chunk for non-empty input; [] for empty input.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    words = text.split(" ")
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        add = len(w) + (1 if cur else 0)
        if cur and cur_len + add > chunk_size:
            chunks.append(" ".join(cur))
            # Carry the tail of the finished chunk into the next one so
            # the overlap is roughly chunk_overlap characters.
            tail: list[str] = []
            tail_len = 0
            for tw in reversed(cur):
                if tail_len + len(tw) + 1 > chunk_overlap:
                    break
                tail.append(tw)
                tail_len += len(tw) + 1
            cur = list(reversed(tail))
            cur_len = sum(len(x) + 1 for x in cur) - (1 if cur else 0)
        cur.append(w)
        cur_len += add
    if cur:
        chunks.append(" ".join(cur))
    return chunks
