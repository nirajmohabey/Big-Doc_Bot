# Code Intelligence Platform

**Repository:** [Big-Doc_Bot](https://github.com/nirajmohabey/Big-Doc_Bot) — RAG-based code intelligence API and evaluation stack.

**In-repo narrative:** see [docs/ABOUT.md](docs/ABOUT.md) for what this project is, who it is for, and how it relates to the original BigDocBot work.

---

## 1. Executive summary

This repository is an **end-to-end code intelligence stack** suitable for a **multi-worker FastAPI deployment**: repositories are ingested and chunked with metadata, **sentence-transformers** embeddings are cached, **FAISS** indices are **persisted on disk keyed by `repo_fingerprint`** (no in-process “active index”), and a **Hugging Face** generator produces **structured JSON** with **retrieval-grounded** context where requested. Model outputs include **`cited_chunk_ids`** validated against retrieved chunks, with retries when JSON or citations fail validation. **Pylint** / **ESLint** supply deterministic **static analysis** merged into per-file outputs.

The HTTP surface is **versioned under `/v1`**. Long-running analysis is **asynchronous**: `POST /v1/jobs/analyze` returns a `job_id`; clients poll `GET /v1/jobs/{id}` while workers write artifacts under `outputs/jobs/{job_id}/` (including optional **`timing.json`**). Stateless RAG for snippets uses **`repo_fingerprint`** to load the correct FAISS directory on each request.

Default generator **`google/flan-t5-small`** downloads from Hugging Face on first use. Optional fine-tuning assets live under `train/`.

---

## 2. Problem

Teams need **scalable understanding** of unfamiliar codebases. Raw LLM calls on whole files hallucinate and miss cross-file structure. This system **grounds generation in retrieved chunks** from the same tree, **separates probabilistic narrative from deterministic lint signals**, and stays **explainable** via **retrieval evidence**, **citations**, and **timings / throughput** in metadata.

---

## 3. Architecture (layered)

| Area | Role |
|------|------|
| `api/` | FastAPI app; **`api/v1/`** versioned routes and Pydantic schemas; SlowAPI rate limits. |
| `services/` | **Orchestration**: `execute_analyze`, async **jobs**, insight **disk cache**, `summarize_with_optional_rag`. |
| `core/` | Shared primitives (e.g. **stage timers** for `performance_ms`). |
| `infrastructure/` | **JSON logging**, **job queue** (local threads or optional **Celery**), **FAISS loader**, **in-process metrics**, **concurrency** for analyze jobs. |
| `configs/` | `pydantic-settings` (`CODE_INTEL_*`), paths, batch sizes, parallelism, caches. |
| `ingestion/` | Local path or shallow **git clone**; optional **parallel per-file chunking**; fingerprints. |
| `retrieval/` | Embedding cache, FAISS store, **batched query encode + batched FAISS search**, context strings. |
| `llm/` | Generator loading, **dynamic batching** and **OOM halving** on CUDA, **strict JSON** and **citation** validation. |
| `evaluation/` | Fixture JSONL benchmark; **full pipeline** eval on `fixtures/golden_repo` → `outputs/evaluation/report.json`. |
| `outputs/` | Caches, job artifacts, evaluation reports (see `.gitignore`). |
| `demo/` | Optional Streamlit client for `/v1`. |
| `tests/` | pytest: chunker, retrieval, **v1 API**, FAISS loader, citations, eval skip guard. |

---

## 4. Data flow

1. **Ingest** — local path or GitHub URL → `CodeChunk` list + stable **`repo_fingerprint`**.
2. **Embed** — batched encoding; numpy cache under `outputs/cache/emb/…`; index build timings appear in **`metadata.performance_ms`** (e.g. `embedding_encode_ms`, `faiss_load_ms`).
3. **Index** — FAISS + `chunks.json` + **`manifest.json`** under `outputs/cache/faiss/<repo_fingerprint>/`.
4. **Analyze job** — background worker runs `execute_analyze`; writes `status.json`, `result.json`, **`timing.json`** under `outputs/jobs/<job_id>/`.
5. **Summarize (RAG)** — `repo_fingerprint` loads the persisted index; **embedding model + revision** must match manifest or the call fails fast.
6. **Generate** — structured output with **`cited_chunk_ids`**; schema **3.1** field names (**`model_findings`**, **`static_analysis`**, retrieval evidence, **`metadata.performance_ms`**, **`metadata.throughput`**, **`files_llm_cached`** / **`files_llm_generated`**).

---

## 5. API (`/v1`)

Run from repo root:

```bash
pip install -r requirements.txt
# optional reproducible install:
# pip install -r requirements.txt -c constraints.txt

uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Docker:** `docker build -t code-intel .` then `docker run -p 8000:8000 code-intel`

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/v1/health` | **Liveness**: config, CUDA, **`faiss_available`**, **`job_backend`**, **`max_concurrent_analyze_jobs`** — does **not** load HF weights. |
| `GET` | `/v1/ready` | **Readiness**: initializes embedder (and generator if configured). |
| `GET` | `/v1/metrics` | In-process counters and recent job duration stats (per API worker). |
| `POST` | `/v1/jobs/analyze` | Body: `source` (`local` \| `github`), `path` or `url`, optional `branch`, optional `max_files`. Returns **`job_id`**. Rate-limited. |
| `GET` | `/v1/jobs/{job_id}` | `pending` \| `running` \| `completed` \| `failed`; includes **`timing`**, **`result`** when completed. |
| `POST` | `/v1/summarize` | Body: `content`, optional `path` / `language`, `use_repository_index`, **`repo_fingerprint`** (required when index is used). Rate-limited. |
| `POST` | `/v1/evaluation/fixtures` | Runs JSONL fixture eval → `outputs/evaluation.json`. |
| `POST` | `/v1/evaluation/pipeline` | Full golden-repo pipeline; writes **`outputs/evaluation/report.json`**. Skipped if `CODE_INTEL_SKIP_FULL_PIPELINE_EVAL` is set. |
| `GET` | `/v1/evaluation/report` | Returns last `report.json` if present. |

**OpenAPI:** `http://127.0.0.1:8000/docs`

**Optional UI:** `pip install -r requirements-demo.txt` then `streamlit run demo/streamlit_app.py`.

**Tests:** `pip install -r requirements-dev.txt` then `python -m pytest` (see `pytest.ini`).

**CI:** `.github/workflows/ci.yml` runs pytest on push/PR to `main` / `master`.

**Distributed jobs (optional):** `pip install -r requirements-jobs.txt`, set `CODE_INTEL_JOB_BACKEND=celery` and `CODE_INTEL_CELERY_BROKER_URL`, run a worker:  
`celery -A infrastructure.jobs.celery_app worker --loglevel=info`

---

## 6. Evaluation

- **Fixtures:** `evaluation/fixtures/eval_samples.jsonl` — ROUGE-L on summaries (RAG vs no-context); `python evaluation/runner.py` or `POST /v1/evaluation/fixtures`.
- **Full pipeline:** `evaluation/fixtures/golden_repo/` + optional `expected_summaries.json` for **ROUGE-1** mean vs references; report includes retrieval quality, citation grounding, optional **psutil** system metrics.
- **CI / local:** set `CODE_INTEL_SKIP_FULL_PIPELINE_EVAL=1` to skip the heavy pipeline in automation.

---

## 7. Results & schema

After a **completed** analyze job, inspect `result.json`:

- Per-file summaries: **`model_findings`**, **`cited_chunk_ids`**, **`retrieval`** evidence.
- Issues: **`static_analysis`**, **`model_findings`**, **`cited_chunk_ids`**, **`retrieval`**.
- **`metadata.performance_ms`**: ingestion, prep, retrieve, cache lookup, context build, generate, lint, plus index sub-stages when the index is built (`embedding_encode_ms`, etc.).
- **`metadata.throughput`**: e.g. **`files_per_sec_pipeline_wall`**, **`approx_llm_input_tokens_per_sec`** (when generation ran).

---

## 8. Limitations

- **GitHub:** requires **`git`** on `PATH`; public repos unless you extend auth; shallow clone; wrong branch → clone fails.
- **Languages:** heuristics favor Python/JS; TypeScript uses ESLint when installed.
- **Lint tools:** must be on `PATH`; failures appear in output text, not necessarily as HTTP 5xx.
- **Manifest:** changing **`CODE_INTEL_EMBEDDING_MODEL`** or **`CODE_INTEL_EMBEDDING_REVISION`** invalidates persisted FAISS for that fingerprint — re-run analyze.
- **Rate limits / metrics** are **per process**; global limits across many API replicas need a shared store (e.g. Redis).
- **Small seq2seq models:** may emit imperfect JSON; strict parsing, retries, and citation hints mitigate; see `llm/`.
- **ROUGE:** lexical overlap only; not semantic quality.

---

## Configuration

Copy **`.env.example`** to **`.env`**. Highlights:

| Area | Variables (prefix `CODE_INTEL_`) |
|------|-----------------------------------|
| Models | `EMBEDDING_MODEL`, `EMBEDDING_REVISION`, `GENERATOR_MODEL`, `GENERATOR_REVISION`, `GENERATOR_ARCH` |
| Retrieval | `RETRIEVAL_TOP_K`, `RETRIEVAL_FAISS_OVERSAMPLE` |
| Generation | `GENERATION_BATCH_SIZE`, `GENERATION_MAX_PROMPT_TOKENS_PER_BATCH`, `GENERATION_DYNAMIC_BATCHING`, `GENERATION_OOM_RETRY_HALVING`, `GENERATION_JSON_RETRIES`, `CITATION_JSON_RETRIES`, `MAX_NEW_TOKENS` |
| Jobs | `JOB_BACKEND` (`local` \| `celery`), `CELERY_BROKER_URL`, `JOB_EXECUTOR_WORKERS`, `MAX_CONCURRENT_ANALYZE_JOBS` |
| Parallelism | `MAX_ANALYZE_WORKERS`, `ANALYZE_PREP_WORKERS`, `CONTEXT_BUILD_WORKERS`, `INGESTION_FILE_WORKERS` (0 = auto or sequential where documented) |
| Caching | `ANALYZE_INSIGHT_CACHE` |
| HTTP | `RATE_LIMIT_DEFAULT`, `RATE_LIMIT_ANALYZE`, `RATE_LIMIT_SUMMARIZE` |
| Logging / eval | `LOG_JSON`, `SKIP_FULL_PIPELINE_EVAL` |

Full list and comments: **`.env.example`**.

---

## Legacy fine-tuning

Scripts under `train/` target JSON corpora under `data/processed/`. Install **`requirements-train.txt`** as needed; orthogonal to the API runtime.

---

## Authors

Original BigDocBot contributors: Niraj Mohabey, Manaswi Kulkarni, Mansi Mantri, Vaibhav Chavan. Platform redesign: production-oriented RAG API as above.
