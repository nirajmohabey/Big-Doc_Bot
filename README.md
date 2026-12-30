# Big-Doc Bot

Index a repository and ask for a code summary with references to the source. The FastAPI service stores FAISS indexes on disk and runs longer analysis jobs in the background.

## Resumable documentation conversations

[Open the documentation workspace](https://big-doc-bot.vercel.app/) · [Inspect the recovery test](https://big-doc-bot.vercel.app/recovery) · [Docker and CI](https://github.com/nirajmohabey/Big-Doc_Bot/actions/workflows/ci.yml)

Choose **Explain the pipeline** and **Pause after search**. Reload the page, select **Resume conversation**, then ask **Show the previous source**. Each answer cites saved lines at the repository revision used for that conversation. The public workspace uses deterministic search and source-reading tools on the two Python modules in the original evaluation fixture. The full analysis API can attach a conversation to a completed analysis of another repository. Its FAISS, model and static-analysis paths are available in the full Docker image.

The public app runs on Vercel Hobby with a dedicated Neon Free PostgreSQL database. The browser retains a private key to reopen its conversations; the server holds the turns, source snapshots, tool results and draft. Clearing browser storage loses access to those conversations. A new public reservation expires after ten minutes unless you submit a question. Each network address can have eight active public conversations. Sessions with a question expire after seven days of inactivity and accept up to 12 questions. The public workspace can use 224 of the 256 slots. Local Docker uses a named SQLite volume. Both adapters commit one tool result and its checkpoint in one transaction. Repeating a request with the same key or a worker delivery with an older checkpoint returns the saved result.

**Run locally.** Start `docker compose up --build --wait` and open [the local workspace](http://127.0.0.1:8000/). Use `docker compose down` to stop it and keep the conversations. To build the original full analysis API, use `docker build -t code-intel .` and `docker run --env-file .env -p 127.0.0.1:8000:8000 code-intel` with a volume writable by UID 65532 at `/app/outputs` for persistence. Its documentation workspace is at `/conversations`; the Streamlit client offers **Ask about this analysis** when a job finishes.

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

The HTTP surface is **versioned under `/v1`**. Long-running analysis is **asynchronous**: `POST /v1/jobs/analyze` returns a `job_id`; clients poll `GET /v1/jobs/{id}` while workers write artifacts under `outputs/operators/<operator-hash>/jobs/{job_id}/`. Stateless RAG for snippets uses **`repo_fingerprint`** to load the correct FAISS directory on each request.

The default generator and embedder use pinned Hugging Face commits and safetensors. For another Hub model, specify its full commit SHA in the matching revision setting. Custom remote Python is disabled. Optional fine-tuning assets live under `train/`.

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
| `ingestion/` | Configured local repository or bounded GitHub branch archive; chunking and fingerprints. |
| `retrieval/` | Embedding cache, FAISS store, similarity search helpers. |
| `llm/` | Generator loading, **batched** generation, **strict JSON** decode with retries. |
| `evaluation/` | Fixture JSONL benchmark; **full pipeline** eval on `fixtures/golden_repo` → `outputs/evaluation/report.json`. |
| `outputs/` | Caches, job artifacts, evaluation reports (see `.gitignore`). |
| `demo/` | Optional Streamlit client for `/v1`. |
| `tests/` | pytest: chunker, retrieval payload, **v1 API**, FAISS loader, eval skip guard. |

---

## 4. Data flow

1. **Ingest** — local path or GitHub URL → `CodeChunk` list + stable **`repo_fingerprint`**.
2. **Embed** — batched encoding; numpy cache under `outputs/cache/operators/<operator-hash>/emb/…`.
3. **Index** — FAISS + `chunks.json` + **`manifest.json`** under `outputs/cache/operators/<operator-hash>/faiss/<repo_fingerprint>/`.
4. **Analyze job** — background thread runs `execute_analyze`; writes `status.json`, `result.json` under `outputs/operators/<operator-hash>/jobs/<job_id>/`.
5. **Summarize (RAG)** — `repo_fingerprint` loads the persisted index; **embedding model + revision** must match manifest or the call fails fast.
6. **Generate** — structured output validated / retried; outputs use schema **3.1** field names (**`model_findings`**, **`static_analysis`**, **`cited_chunk_ids`**, retrieval evidence, **`metadata.performance_ms`** / throughput).

---

## 5. API (`/v1`)

The full API requires an `X-Analysis-Key` header for analysis, job status, job conversations, summarization, readiness and evaluation. To enable analysis, set `CODE_INTEL_ANALYSIS_KEYS` to a JSON object mapping each operator name to a unique random key of at least 32 characters. Keep keys private and use HTTPS outside local development. Key rotation retains access under the same operator name. Start a fresh analysis for old jobs without an owner.

Pages on other sites cannot call the full API by default. To allow one, list its exact origin in `CODE_INTEL_CORS_ORIGINS`, for example `["https://docs.example.com"]`. Wildcards and paths are refused at startup. The bundled pages and server-side clients need no entry. The public conversation service on Vercel allows no other sites.

Configure local repositories in `CODE_INTEL_LOCAL_REPOSITORIES`, for example `{"sample":"/mnt/sample"}`. Mount approved folders read-only at the same location on all workers. Every configured operator can analyze these sources. Send `{"source":{"kind":"local","repository":"sample"}}` or `{"source":{"kind":"github","url":"https://github.com/owner/repo","branch":"main"}}`. The Streamlit demo and job conversation page prompt for the key.

Each operator can queue or run four jobs at once and keep 64 job records. Archive completed jobs out of the jobs directory to make room. API and job workers must share a filesystem with file locking. Analysis reads at most 128 files, 512 KiB per file, 4 MiB of source and 4,096 chunks. GitHub archives are capped at 16 MiB. A smaller `max_files` also limits indexing.

Run from the repository root.

```bash
pip install -r requirements.txt
# optional reproducible install:
# pip install -r requirements.txt -c constraints.txt

uvicorn api.main:app --host 127.0.0.1 --port 8000
```

**Docker:** `docker build -t code-intel .` then `docker run --env-file .env -p 127.0.0.1:8000:8000 code-intel`

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/v1/health` | **Liveness**: config surface, CUDA, **`faiss_available`**, **`tools_on_path`** — does **not** load model weights. |
| `GET` | `/v1/ready` | **Readiness**: initializes embedder (and generator if configured). |
| `POST` | `/v1/jobs/analyze` | Body: `source` (`local` \| `github`), configured `repository` or GitHub `url`, optional GitHub `branch`, optional `max_files`. Returns **`job_id`**. |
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

- **Fixtures:** `evaluation/fixtures/eval_samples.jsonl` — ROUGE-L on summaries (RAG vs no-context). Context is retrieved from the other fixture files, never the target; `python evaluation/runner.py` or `POST /v1/evaluation/fixtures`.
- **Full pipeline:** `evaluation/fixtures/golden_repo/` + optional `expected_summaries.json` for **ROUGE-1** mean vs references; metrics include retrieval hit counts, wall time, and `metadata.performance_ms` from the analyze run.
- **CI / local:** set `CODE_INTEL_SKIP_FULL_PIPELINE_EVAL=1` to skip the heavy pipeline in automation.

---

## 7. Results & schema

After a **completed** analyze job, inspect `result.json` (and optional copies under `outputs/` from older flows):

- Per-file summaries include **`model_findings`**, **`retrieval`** / evidence, and timings under **`metadata.performance_ms`**.
- Issues merge **`static_analysis`** (`tool`, `status`, `num_issues`, raw output) with model-derived findings. `num_issues` is `null` with status `not_checked` when the linter could not run.

---

## 8. Limitations

- **GitHub** accepts HTTPS public repository URLs and downloads the named branch from GitHub's archive host. Use the current repository name because redirects are disabled.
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

Set `CODE_INTEL_DEEPSEEK_CHECKPOINT` to an audited local safetensors directory before running the DeepSeek trainer. Scripts under `train/` target JSON corpora under `data/processed/`. Install `requirements-train.txt` as needed; orthogonal to the API runtime.

---

## Authors

Big-Doc Bot began as a documentation and reporting tool by Niraj Mohabey, Manaswi Kulkarni, Mansi Mantri, and Vaibhav Chavan.
