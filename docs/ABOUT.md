# About this repository

**Big-Doc_Bot** hosts the **Code Intelligence Platform**: a research-grade, production-oriented stack for turning repositories into **structured, grounded insights** you can ship behind an API.

## What it is

The system walks a codebase (local tree or shallow GitHub clone), builds **chunk-level embeddings** (sentence-transformers), persists a **FAISS** index on disk keyed by a stable **`repo_fingerprint`**, and runs a **Hugging Face** generator to produce **JSON-shaped outputs** (summary, docstring-style text, issues, and **grounded `cited_chunk_ids`**) using **retrieval-augmented generation** where configured. **Pylint** and **ESLint** outputs are merged as **static analysis**, separate from model **findings**.

It is designed to behave like an internal ML service: **versioned HTTP API**, **async jobs**, **stateless retrieval** across workers, **rate limits**, **observability** (structured logs, metrics endpoint, per-job timing files), and optional **Celery + Redis** for distributed job execution.

## Who it is for

- Engineers who want a **credible portfolio** or internal tool for **repo onboarding**, **audit prep**, or **documentation drafts** grounded in real sources.
- Teams evaluating **RAG + lint** as a pattern without committing to a proprietary vendor.

## What it is not

- Not a drop-in replacement for human code review or security sign-off.
- Not guaranteed semantic “correctness”: small seq2seq models can still produce imperfect JSON; the pipeline **retries and validates** and falls back safely where configured.

## Repository layout (conceptual)

| Path | Purpose |
|------|---------|
| `api/` | FastAPI entry and **`/v1`** routes. |
| `services/` | Analyze orchestration, jobs, summarize. |
| `infrastructure/` | FAISS load, job backends, metrics, JSON logging, thread executor. |
| `retrieval/` | Embeddings, FAISS store, batched search, context building. |
| `llm/` | Model load, strict JSON, grounded citations, static analysis wrappers. |
| `ingestion/` | Scan, chunk, fingerprint repos. |
| `evaluation/` | Fixture eval and full golden-repo pipeline reports. |
| `configs/` | Central `CODE_INTEL_*` settings. |
| `tests/` | pytest suite (CI runs this). |
| `demo/` | Optional Streamlit client. |

## History

The project began as **BigDocBot** (documentation and report-oriented tooling). The current tree is a **platform redesign**: same repository, different architecture—**API-first**, **disk-backed indices**, and **explicit contracts** for outputs and configuration.

## Authors

Original BigDocBot contributors: Niraj Mohabey, Manaswi Kulkarni, Mansi Mantri, Vaibhav Chavan. Platform evolution: production-oriented RAG stack as documented in the root `README.md`.

## Links

- **Remote:** see your Git host (e.g. `origin` on GitHub).
- **Runbook:** root `README.md` (install, API table, Docker, evaluation).
