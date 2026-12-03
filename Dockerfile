# python:3.12-slim, mirroring the clinic-bot project's container style.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    SEC_RAG_CHROMA_DIR=/app/data/chroma

WORKDIR /app

COPY requirements.txt .
# CPU-only torch (the default PyPI wheel bundles CUDA and is ~2.5 GB).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data/corpus ./data/corpus
COPY scripts ./scripts

# The embedding model (all-MiniLM-L6-v2, ~90 MB) downloads from Hugging Face
# on first use; set HF_HOME to a writable cache dir if needed.
EXPOSE 8000
CMD ["uvicorn", "sec_rag.app:app", "--host", "0.0.0.0", "--port", "8000"]
