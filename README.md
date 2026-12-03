# SEC Drug RAG

Retrieval-augmented Q&A over real SEC drug-pipeline filings (Alnylam ALNY
and Wave Life Sciences WVE, 10-K/10-Q). Ask a question; the service
retrieves the most relevant filing excerpts by embedding similarity and
has a local LLM (Ollama) answer **only from those excerpts**, with
citations to the source file of each fact.

## Architecture

```
data/corpus/*.txt ──chunk (800 chars, 200 overlap)──▶ all-MiniLM-L6-v2
        (real SEC EDGAR excerpts, see data/corpus/SOURCES.md)   │ embeddings (sentence-transformers, Hugging Face, on PyTorch)
                                                                ▼
                                                    ChromaDB (persistent, cosine)
                                                                │ top-k retrieval
Question ──▶ FastAPI POST /ask ──▶ retrieve ──▶ Ollama (llama3.2:1b, local)
                                          └─▶ grounded answer + sources [{file, ticker, form, score}]
MCP server (stdio) exposes the same pipeline as tools: search_docs, ask.
```

## What this evidences (honest list)

Everything below is imported and used by the code in this repo — nothing
here is claimed from a requirements file alone:

- **RAG** — retrieve-then-generate with citations; the model is
  instructed to answer only from retrieved context and to say when the
  answer is not in the documents.
- **Embeddings** — `sentence-transformers/all-MiniLM-L6-v2` (a Hugging
  Face model); cosine similarity in ChromaDB.
- **Hugging Face + PyTorch** — sentence-transformers runs its transformer
  encoder on torch (`load_embedder` asserts torch loads and logs its
  version; `torch 2.x+cpu`, no CUDA).
- **Ollama** — local generation via the Ollama HTTP API
  (`llama3.2:1b`, CPU).
- **MCP** — a real MCP server (`mcp` SDK, stdio transport) with
  `search_docs` and `ask` tools, tested through the SDK client.
- **FastAPI** — `GET /health`, `POST /ask`; tested with TestClient.
- **Docker** — `Dockerfile` (python:3.12-slim) + `docker-compose.yaml`
  (app + ollama services). Build **verified Dec 3, 2026 on Docker
  Desktop 29.10.1**: compose stack up, `/health` 200,
  20 chunks ingested, Ollama reachable.
- **Kubernetes** — `k8s/` Deployment/Service/ConfigMap, YAML-validated.
  Ollama is expected to be provided separately (see `k8s/deployment.yaml`
  header note).
- **CI** — `.github/workflows/ci.yml` runs ruff + pytest (live tests excluded).

Explicitly **not** in this project: TensorFlow, supervised fine-tuning,
CUDA, MLflow, Kubeflow, LangChain, LlamaIndex, Hugging Face Transformers
training. They do not appear in the code.

## Quickstart (local venv)

```bash
python3.12 -m venv .venv && .venv/bin/pip install --upgrade pip
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

# 1. Corpus (already fetched; re-run to refresh from EDGAR)
.venv/bin/python scripts/fetch_corpus.py

# 2. Ingest (downloads all-MiniLM-L6-v2 from Hugging Face on first run)
PYTHONPATH=src .venv/bin/python -m sec_rag.cli ingest

# 3. Ollama (separate terminal)
ollama serve
ollama pull llama3.2:1b

# 4. Ask
PYTHONPATH=src .venv/bin/python -m sec_rag.cli ask "What drug does Alnylam sell for hereditary ATTR amyloidosis?"

# 5. API
PYTHONPATH=src .venv/bin/uvicorn sec_rag.app:app --port 8000
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "What is WVE-003?", "top_k": 3}'

# 6. MCP server (stdio)
PYTHONPATH=src .venv/bin/python -m sec_rag.mcp_server
```

## Docker

```bash
docker compose run --rm app python -m sec_rag.cli ingest
docker compose up app          # app on :8000
docker compose exec ollama ollama pull llama3.2:1b
```

Verified Dec 3, 2026 on Docker Desktop 29.10.1: the compose stack
builds and runs, `GET /health` returns 200 with 20 chunks ingested
and Ollama reachable, and a containerized `ask` retrieves the correct
ALNY 10-K chunks.

## Kubernetes

```bash
kubectl apply -f k8s/
kubectl port-forward svc/sec-rag 8000:80
```

The Deployment runs an init container that ingests the corpus into an
`emptyDir` Chroma volume on every pod start (replace with a PVC for
persistence). Ollama is **not** deployed by these manifests: point
`OLLAMA_HOST` at an Ollama Service you provide (e.g. the `ollama/ollama`
image as its own Deployment+Service) and pull `llama3.2:1b` into it.
Manifests are YAML-validated; a live-cluster `kubectl apply --dry-run`
was not run (no cluster in the dev VM).

## Example questions (verified live — see docs/example-qa.md)

- "What drug does Alnylam sell for hereditary ATTR amyloidosis?"
- "What is WVE-003 and what disease is it for?"
- "What is Wave Life Sciences' WVE-008 program?"
- "What is Alnylam's drug for acute hepatic porphyria?" (GIVLAARI)

## Evaluation (20-question golden set, measured 2026-12-03)

`eval/golden-20q.json` (18 answerable + 2 unanswerable), run with
`PYTHONPATH=src .venv/bin/python eval/run_eval.py`, full report in
`docs/eval-20q.md` (per-question scores + reasoning in
`eval/results-20q.json`). Headline numbers at top_k=4,
llama3.2:1b (Q8_0, temp 0):

- Groundedness: **7/18 = 39%** fully correct (9/18 = 50% correct or
  partially correct)
- Refusal accuracy: **2/2 = 100%** (both unanswerable questions
  correctly refused)
- Hallucinations: **0/20** — every wrong answer was a refusal or a
  wrong selection from real retrieved context, never an invented fact
- Latency: mean 40.7s, p50 39.6s, p95 66.5s (1b CPU model on a loaded
  dev VM; not a product benchmark)

Main failure mode: false refusals — the 1b model refused 7 answerable
questions, and in 5 of those the answer was in the retrieved context.
A larger generation model is the biggest lever; see
`docs/eval-20q.md` for the failure breakdown.

## Configuration

All via env vars (see `src/sec_rag/config.py`): `SEC_RAG_EMBED_MODEL`,
`SEC_RAG_CHROMA_DIR`, `SEC_RAG_COLLECTION`, `OLLAMA_HOST`,
`SEC_RAG_OLLAMA_MODEL` (default `llama3.2:1b`), `SEC_RAG_CHUNK_SIZE`
(800), `SEC_RAG_CHUNK_OVERLAP` (200), `SEC_RAG_TOP_K` (4).

## Tests

```bash
.venv/bin/python -m pytest -m "not live" -q     # unit + mocked-LLM integration
OLLAMA_LIVE=1 .venv/bin/python -m pytest -m live -q   # needs Ollama + ingested corpus
```
