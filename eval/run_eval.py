"""Run the 20-question golden eval set through the RAG ask path and record
raw results (model answer, retrieved sources + scores, wall-clock latency).

Scoring is deliberately NOT done here: judging correct / partially correct /
incorrect needs a human reading each answer against its golden answer.
After this run, score the results (see docs/eval-20q.md) and fill in the
"score" and "scoring_notes" fields of eval/results-20q.json.

Usage:
    PYTHONPATH=src .venv/bin/python eval/run_eval.py [--golden eval/golden-20q.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sec_rag.config import load_settings
from sec_rag.generation import rag_answer
from sec_rag.store import get_client, get_collection, ingest_corpus


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct / 100.0
    lo, hi = int(idx), min(int(idx) + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 2)


def main() -> int:
    parser = argparse.ArgumentParser(prog="run_eval")
    parser.add_argument("--golden", default="eval/golden-20q.json")
    parser.add_argument("--out", default="eval/results-20q.json")
    args = parser.parse_args()

    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    settings = load_settings()
    top_k = int(golden.get("top_k", 4))

    # Pre-check: the collection must hold the 20 ingested chunks.
    client = get_client(settings.chroma_dir)
    collection = get_collection(client, settings.collection_name)
    count = collection.count()
    print(f"collection {settings.collection_name}: {count} chunks", flush=True)
    if count == 0:
        print("collection empty — ingesting corpus first", flush=True)
        result = ingest_corpus(settings)
        print(
            f"ingested {result['files']} files, {result['chunks']} chunks", flush=True
        )
    elif count != 20:
        print(f"WARNING: expected 20 chunks, found {count}", flush=True)

    out_path = Path(args.out)
    results: list[dict] = []
    for item in golden["questions"]:
        qid, question = item["id"], item["question"]
        t0 = time.perf_counter()
        try:
            res = rag_answer(question, top_k=top_k, settings=settings)
            error = None
        except Exception as exc:  # noqa: BLE001 - record and continue
            res, error = {"answer": "", "sources": []}, f"{type(exc).__name__}: {exc}"
        latency = round(time.perf_counter() - t0, 2)
        record = {
            "id": qid,
            "question": question,
            "answerable": item["answerable"],
            "golden_answer": item["golden_answer"],
            "source": item["source"],
            "model_answer": res["answer"],
            "sources": res["sources"],
            "latency_s": latency,
            "top_k": top_k,
            "error": error,
            "score": None,
            "scoring_notes": None,
        }
        results.append(record)
        # Incremental write so an interrupted run keeps what finished.
        out_path.write_text(
            json.dumps(
                {
                    "eval": golden["name"],
                    "top_k": top_k,
                    "system": golden["system"],
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[{qid}] {latency:6.2f}s err={error} :: "
            f"{res['answer'][:110].replace(chr(10), ' ')}",
            flush=True,
        )

    latencies = [r["latency_s"] for r in results]
    print(
        f"DONE n={len(results)} latency mean={statistics.mean(latencies):.2f}s "
        f"p50={percentile(latencies, 50)}s p95={percentile(latencies, 95)}s "
        f"max={max(latencies):.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
