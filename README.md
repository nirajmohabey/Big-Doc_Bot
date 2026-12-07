# Big-Doc Bot

Index a repository and ask for a code summary with references to the source. The FastAPI service stores FAISS indexes on disk and runs longer analysis jobs in the background.

## Resumable documentation conversations

[Open the documentation workspace](https://big-doc-bot.vercel.app/) · [Recovery test result](https://big-doc-bot.vercel.app/assets/recovery.json) · [Docker and CI](https://github.com/nirajmohabey/Big-Doc_Bot/actions/workflows/ci.yml)

Choose **Explain the pipeline** and **Pause after search**. Reload the page, select **Resume conversation**, then ask **Show the previous source**. Each answer cites saved lines at the repository revision used for that conversation. The public workspace uses deterministic search and source-reading tools on the two Python modules in the original evaluation fixture. The full analysis API can attach a conversation to a completed analysis of another repository. Its FAISS, model and static-analysis paths are available in the full Docker image.

The public app runs on Vercel Hobby with a dedicated Neon Free PostgreSQL database. The browser retains a private key to reopen its conversations; the server holds the turns, source snapshots, tool results and draft. Clearing browser storage loses access to those conversations. An inactive session expires after seven days, and each session accepts up to 12 questions. Local Docker uses a named SQLite volume. Both adapters commit one tool result and its checkpoint in one transaction. Repeating a request with the same key or a worker delivery with an older checkpoint returns the saved result.

**Run locally.** Start `docker compose up --build --wait` and open [the local workspace](http://127.0.0.1:8000/). Use `docker compose down` to stop it and keep the conversations. To build the original full analysis API, use `docker build -t code-intel .` and `docker run -p 8000:8000 code-intel` with a volume mounted at `/app/outputs` for persistence. Its documentation workspace is at `/conversations`; the Streamlit client offers **Ask about this analysis** when a job finishes.

**Verify recovery.** From the repository root run `python -m evaluation.recovery_drill --docker --output docker-recovery.json`. This test kills a worker after its search result commits and before the client receives the response. A replacement container mounts the same volume, receives the original request again, finishes the turn and reopens the original citations on a follow-up. The workflow also runs against PostgreSQL and builds the full analysis image. [Release evidence](https://github.com/nirajmohabey/Big-Doc_Bot/releases/tag/stateful-v1)

| Conversation API | Purpose |
|---|---|
| `POST /v1/conversations` | Create or reopen the same session using a client-generated UUID and a 32-byte random, base64url-encoded token. |
| `GET /v1/conversations/{id}` | Recover the saved turns and checkpoint with the bearer token. |
| `POST /v1/conversations/{id}/turns` | Submit a question with a stable request key. |
| `POST /v1/conversations/{id}/turns/{turn_id}/step` | Advance the supplied expected checkpoint. |
| `GET /v1/conversations/{id}/source?chunk_id=…` | Read the exact saved source lines. |
| `POST /v1/jobs/{job_id}/conversation` | Start a session from a completed job on the trusted full analysis API. |

---

## 1. Executive summary

This repository is an **end-to-end code intelligence stack** suitable for a **multi-worker FastAPI deployment**: repositories are ingested and chunked with metadata, **sentence-transformers** embeddings are cached, **FAISS** indices are **persisted on disk keyed by `repo_fingerprint`** (no in-process “active index”), and a **Hugging Face** generator produces **structured JSON** with **retrieval-grounded** context where requested. **Pylint** / **ESLint** supply deterministic **static analysis** merged into per-file outputs.

The HTTP surface is **versioned under `/v1`**. Long-running analysis is **asynchronous**: `POST /v1/jobs/analyze` returns a `job_id`; clients poll `GET /v1/jobs/{id}` while workers write artifacts under `outputs/jobs/{job_id}/`. Stateless RAG for snippets uses **`repo_fingerprint`** to load the correct FAISS directory on each request.

Default generator **`google/flan-t5-small`** downloads from Hugging Face on first use. Optional fine-tuning assets live under `train/`.

---

## 2. Problem

Teams need **scalable understanding** of unfamiliar codebases. Raw LLM calls on whole files hallucinate and miss cross-file structure. This system **grounds generation in retrieved chunks** from the same tree, **separates probabilistic narrative from deterministic lint signals**, and stays **explainable** via **retrieval evidence** and **timings** in responses.

---

## 3. Architecture (layered)

| Area | Role |
|------|------|
| `api/` | FastAPI app; **`api/v1/`** versioned routes and Pydantic schemas. |
| `services/` | **Orchestration**: `execute_analyze`, async **jobs**, `summarize_with_optional_rag`. |
| `core/` | Shared primitives (e.g. **stage timers** for `performance_ms`). |
| `infrastructure/` | **JSON logging**, **background executor**, **FAISS loader** (manifest validation), **model caches** (weights only — not business state). |
| `configs/` | `pydantic-settings` (`CODE_INTEL_*`), paths, batch sizes, retries. |
| `ingestion/` | Local path or shallow **git clone**; chunking and fingerprints. |
| `retrieval/` | Embedding cache, FAISS store, similarity search helpers. |
| `llm/` | Generator loading, **batched** generation, **strict JSON** decode with retries. |
| `evaluation/` | Fixture JSONL benchmark; **full pipeline** eval on `fixtures/golden_repo` → `outputs/evaluation/report.json`. |
| `outputs/` | Caches, job artifacts, evaluation reports (see `.gitignore`). |
| `demo/` | Optional Streamlit client for `/v1`. |
| `tests/` | pytest: chunker, retrieval payload, **v1 API**, FAISS loader, eval skip guard. |

---

## 4. Data flow

1. **Ingest** — local path or GitHub URL → `CodeChunk` list + stable **`repo_fingerprint`**.
2. **Embed** — batched encoding; numpy cache under `outputs/cache/emb/…`.
3. **Index** — FAISS + `chunks.json` + **`manifest.json`** under `outputs/cache/faiss/<repo_fingerprint>/`.
4. **Analyze job** — background thread runs `execute_analyze`; writes `status.json`, `result.json` under `outputs/jobs/<job_id>/`.
5. **Summarize (RAG)** — `repo_fingerprint` loads the persisted index; **embedding model + revision** must match manifest or the call fails fast.
6. **Generate** — structured output validated / retried; outputs use schema **3.1** field names (**`model_findings`**, **`static_analysis`**, **`cited_chunk_ids`**, retrieval evidence, **`metadata.performance_ms`** / throughput).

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
| `GET` | `/v1/health` | **Liveness**: config surface, CUDA, **`faiss_available`**, **`tools_on_path`** — does **not** load model weights. |
| `GET` | `/v1/ready` | **Readiness**: initializes embedder (and generator if configured). |
| `POST` | `/v1/jobs/analyze` | Body: `source` (`local` \| `github`), `path` or `url`, optional `branch`, optional `max_files`. Returns **`job_id`**. |
| `GET` | `/v1/jobs/{job_id}` | `pending` \| `running` \| `completed` \| `failed`; includes **`result`** when completed. |
| `POST` | `/v1/summarize` | Body: `content`, optional `path` / `language`, `use_repository_index`, **`repo_fingerprint`** (required when index is used). |
| `POST` | `/v1/evaluation/fixtures` | Runs JSONL fixture eval → `outputs/evaluation.json`. |
| `POST` | `/v1/evaluation/pipeline` | Full golden-repo pipeline; writes **`outputs/evaluation/report.json`**. Skipped if `CODE_INTEL_SKIP_FULL_PIPELINE_EVAL` is set. |
| `GET` | `/v1/evaluation/report` | Returns last `report.json` if present. |

**OpenAPI:** `http://127.0.0.1:8000/docs`

**Optional UI:** `pip install -r requirements-demo.txt` then `streamlit run demo/streamlit_app.py`.

**Tests:** `pip install -r requirements-dev.txt` then `python -m pytest` (see `pytest.ini`).

**CI:** `.github/workflows/ci.yml` runs pytest on push/PR to `main` / `master`.

---

## 6. Evaluation

- **Fixtures:** `evaluation/fixtures/eval_samples.jsonl` — ROUGE-L on summaries (RAG vs no-context); `python evaluation/runner.py` or `POST /v1/evaluation/fixtures`.
- **Full pipeline:** `evaluation/fixtures/golden_repo/` + optional `expected_summaries.json` for **ROUGE-1** mean vs references; metrics include retrieval hit counts, wall time, and `metadata.performance_ms` from the analyze run.
- **CI / local:** set `CODE_INTEL_SKIP_FULL_PIPELINE_EVAL=1` to skip the heavy pipeline in automation.

---

## 7. Results & schema

After a **completed** analyze job, inspect `result.json` (and optional copies under `outputs/` from older flows):

- Per-file summaries include **`model_findings`**, **`retrieval`** / evidence, and timings under **`metadata.performance_ms`**.
- Issues merge **`static_analysis`** (`tool`, counts, raw output) with model-derived findings.

---

## 8. Limitations

- **GitHub:** requires **`git`** on `PATH`; public repos unless you extend auth; shallow clone; wrong branch → clone fails.
- **Languages:** heuristics favor Python/JS; TypeScript uses ESLint when installed.
- **Lint tools:** must be on `PATH`; failures appear in output text, not necessarily as HTTP 5xx.
- **Manifest:** changing **`CODE_INTEL_EMBEDDING_MODEL`** or **`CODE_INTEL_EMBEDDING_REVISION`** invalidates persisted FAISS for that fingerprint — re-run analyze.
- **Small seq2seq models:** may emit imperfect JSON; strict parsing and retries mitigate; fallback behavior is documented in `llm/`.
- **ROUGE:** lexical overlap only; not semantic quality.

---

## Configuration

Copy `.env.example` to `.env`. Key variables:

- `CODE_INTEL_EMBEDDING_MODEL`, `CODE_INTEL_EMBEDDING_REVISION`
- `CODE_INTEL_GENERATOR_MODEL`, `CODE_INTEL_GENERATOR_REVISION`, `CODE_INTEL_GENERATOR_ARCH`
- `CODE_INTEL_JOB_EXECUTOR_WORKERS`, `CODE_INTEL_MAX_ANALYZE_WORKERS`, `CODE_INTEL_GENERATION_JSON_RETRIES`
- `CODE_INTEL_LOG_JSON`
- `CODE_INTEL_SKIP_FULL_PIPELINE_EVAL` — skip `POST /v1/evaluation/pipeline` heavy path

---

## Legacy fine-tuning

Scripts under `train/` target JSON corpora under `data/processed/`. Install `requirements-train.txt` as needed; orthogonal to the API runtime.

---

## Authors

Big-Doc Bot began as a documentation and reporting tool by Niraj Mohabey, Manaswi Kulkarni, Mansi Mantri, and Vaibhav Chavan.
