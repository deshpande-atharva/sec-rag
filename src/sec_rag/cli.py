"""CLI: ingest the corpus, or ask a question.

Usage:
    python -m sec_rag.cli ingest [--corpus data/corpus] [--reset]
    python -m sec_rag.cli ask "What does Alnylam sell for ATTR amyloidosis?" [--top-k 4]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_settings
from .generation import rag_answer
from .store import ingest_corpus

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sec-rag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Chunk, embed and index the corpus")
    p_ing.add_argument("--corpus", default=None)
    p_ing.add_argument("--reset", action="store_true", help="Drop the collection first")

    p_ask = sub.add_parser("ask", help="Ask a question (full RAG answer)")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=4)
    p_ask.add_argument("--json", action="store_true", help="Print raw JSON")

    args = parser.parse_args(argv)
    settings = load_settings()
    if args.cmd == "ingest":
        result = ingest_corpus(settings, corpus_dir=args.corpus, reset=args.reset)
        print(f"ingested {result['files']} files, {result['chunks']} chunks")
        return 0
    result = rag_answer(args.question, top_k=args.top_k, settings=settings)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["answer"])
        print("\nSources:")
        for s in result["sources"]:
            print(f"  - {s['file']} ({s['ticker']} {s['form']}, score={s['score']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
