FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# no docling/torch in production: the VPS has 1.6 GB RAM, docling needs 2-4 GB.
# Table pages of NEW uploads fall back to pymupdf4llm; for best quality parse locally and rsync out/parsed.
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD curl -fs http://localhost:8000/health || exit 1
# one worker: answers and upload jobs live in process memory, uploads go through one background thread
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]