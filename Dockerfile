FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS conversations
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 BIGDOC_DATABASE_URL=/data/conversations.sqlite3
WORKDIR /app
COPY requirements-conversations.txt ./
RUN pip install --no-cache-dir -r requirements-conversations.txt \
    && mkdir /data && chown 65532:65532 /data
COPY api ./api
COPY services ./services
COPY configs ./configs
COPY ingestion ./ingestion
COPY evaluation ./evaluation
COPY web ./web
USER 65532:65532
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.conversation_app:app", "--host", "0.0.0.0", "--port", "8000"]

# Default full analysis API with the original FAISS and model runtime.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt constraints.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
    && pip install -r requirements.txt -c constraints.txt

COPY . .
ENV HOME=/home/worker
RUN mkdir -p /home/worker /app/outputs && chown -R 65532:65532 /home/worker /app/outputs
USER 65532:65532

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
