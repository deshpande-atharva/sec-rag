#!/usr/bin/env python3
"""Fetch real SEC filing excerpts (drug-development pipeline text) from
SEC EDGAR and save them as the RAG corpus.

Usage:  python scripts/fetch_corpus.py [--out data/corpus]

Sources are public EDGAR filings. Each excerpt keeps its ticker, form,
filing date and source URL in SOURCES.md (and in the chunk metadata at
ingest time). Polite EDGAR access: a descriptive User-Agent is required.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

# This VM's NO_PROXY contains bracketed IPv6 entries ('[::1]') that make
# httpx raise InvalidURL at Client construction. Strip them; the proxy
# itself (env https_proxy) is still used for external hosts.
for _k in ("no_proxy", "NO_PROXY"):
    os.environ[_k] = ",".join(
        x for x in os.environ.get(_k, "").split(",") if not x.startswith("[")
    )

import httpx
from bs4 import BeautifulSoup

UA = "Atharva Deshpande deshpande.atha@northeastern.edu"
HEADERS = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}

# (slug, cik, ticker, form, filing_date, accession, primary_doc, anchors)
FILINGS = [
    (
        "alny-10k-2026-02-12",
        "1178670", "ALNY", "10-K", "2026-02-12",
        "0001628280-26-007497", "alny-20251231.htm",
        ["ONPATTRO", "AMVUTTRA", "GIVLAARI", "OXLUMO", "product pipeline",
         "clinical development", "RNAi therapeutic"],
    ),
    (
        "alny-10q-2026-10-29",
        "1178670", "ALNY", "10-Q", "2026-10-29",
        "0001178670-26-000076", "alny-20260930.htm",
        ["ONPATTRO", "AMVUTTRA", "GIVLAARI", "OXLUMO", "clinical",
         "product candidates", "pipeline"],
    ),
    (
        "wve-10k-2026-02-26",
        "1631574", "WVE", "10-K", "2026-02-26",
        "0001193125-26-073472", "wve-20251231.htm",
        ["WVE-006", "WVE-N531", "suvodirsen", "product pipeline",
         "clinical-stage", "RNA editing", "oligonucleotide"],
    ),
    (
        "wve-10q-2026-10-27",
        "1631574", "WVE", "10-Q", "2026-10-27",
        "0001193125-26-432714", "wve-20260930.htm",
        ["WVE-006", "WVE-N531", "clinical", "pipeline",
         "product candidates", "oligonucleotide"],
    ),
]

TARGET_MIN, TARGET_MAX = 2000, 4000


def doc_url(cik: str, accession: str, primary_doc: str) -> str:
    return (f"https://www.sec.gov/Archives/edgar/data/{cik}/"
            f"{accession.replace('-', '')}/{primary_doc}")


def clean_text(html: str) -> str:
    # Strip inline XBRL first: 10-K/10-Q HTML files embed huge XBRL tag
    # dumps (ix:header, ix:nonNumeric, ...) that would otherwise dominate
    # any keyword window with machine-readable fragments like
    # "alny:AmvuttraMember country:US 2024-01-01".
    html = re.sub(r"<ix:header>.*?</ix:header>", " ", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<ix:[a-zA-Z]+[^>]*>.*?</ix:[a-zA-Z]+>", " ", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<ix:[a-zA-Z]+[^>]*/>", " ", html, flags=re.IGNORECASE)
    html = re.sub(r"<ix:[a-zA-Z]+[^>]*>", " ", html, flags=re.IGNORECASE)
    html = re.sub(r"</ix:[a-zA-Z]+>", " ", html, flags=re.IGNORECASE)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.IGNORECASE)):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def best_window(text: str, anchors: list[str], target: int = 3200) -> str:
    """Pick the ~target-char window with the most anchor hits, trimmed to
    sentence boundaries."""
    low = text.lower()
    hits = []
    for a in anchors:
        start = 0
        while True:
            i = low.find(a.lower(), start)
            if i < 0:
                break
            hits.append(i)
            start = i + 1
    if not hits:
        raise ValueError(f"no anchor found among: {anchors}")
    best, best_score = "", -1
    for h in hits:
        s = max(0, h - target // 3)
        e = min(len(text), s + target)
        window = text[s:e]
        score = sum(window.lower().count(a.lower()) for a in anchors)
        if score > best_score:
            best, best_score = window, score
    # Trim to sentence boundaries.
    m = re.search(r"\.\s", best)
    if m:
        best = best[m.end():]
    tail = best.rfind(". ")
    if tail > len(best) * 0.6:
        best = best[: tail + 1]
    return best.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corpus")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sources = ["# Corpus sources\n",
               "Real, public SEC EDGAR filings. Excerpts are 2-4 KB windows",
               "around each company's drug-development pipeline discussion.\n"]
    manifest: dict[str, dict] = {}
    for slug, cik, ticker, form, date, acc, doc, anchors in FILINGS:
        url = doc_url(cik, acc, doc)
        print(f"fetching {ticker} {form} {date} ...", flush=True)
        with httpx.Client(headers=HEADERS, timeout=120, follow_redirects=True) as c:
            r = c.get(url)
            r.raise_for_status()
        text = clean_text(r.text)
        excerpt = best_window(text, anchors)
        if not (TARGET_MIN <= len(excerpt) <= TARGET_MAX + 600):
            print(f"  WARNING: excerpt is {len(excerpt)} chars (target "
                  f"{TARGET_MIN}-{TARGET_MAX})", file=sys.stderr)
        path = out / f"{slug}.txt"
        path.write_text(excerpt, encoding="utf-8")
        print(f"  wrote {path} ({len(excerpt)} chars)")
        manifest[path.name] = {
            "ticker": ticker, "form": form, "filing_date": date,
            "source_url": url,
        }
        sources.append(
            f"- `{slug}.txt` — {ticker}, {form}, filed {date}, "
            f"excerpt of the pipeline/business discussion. "
            f"Source: {url}\n")
    (out / "SOURCES.md").write_text("\n".join(sources), encoding="utf-8")
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print("wrote SOURCES.md and manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
