"""Central configuration (env + defaults). Loaded once per process."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CODE_INTEL_",
        env_file=".env",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    # Operator names are stable identities, independent of API key rotation.
    analysis_keys: dict[str, SecretStr] = Field(default_factory=dict)
    local_repositories: dict[str, Path] = Field(default_factory=dict)

    def for_operator(self, owner: str) -> "Settings":
        # The same namespace is used in API and task worker processes.
        if len(owner) != 64 or any(char not in "0123456789abcdef" for char in owner):
            raise ValueError("Invalid operator")
        return self.model_copy(update={
            "outputs_dir": self.outputs_dir / "operators" / owner,
            "cache_dir": self.cache_dir / "operators" / owner,
        })

    # Embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Hugging Face id for sentence-transformers",
    )
    embedding_revision: Optional[str] = Field(
        default=None,
        description="HF git revision for embedding model (pin weights for reproducibility)",
    )
    embedding_batch_size: int = 32
    chunk_size_chars: int = 2000
    chunk_overlap_chars: int = 200
    retrieval_top_k: int = 8
    retrieval_faiss_oversample: int = Field(
        default=3,
        ge=1,
        description="Fetch top_k * oversample neighbors before per-query path filtering",
    )

    # Generator (optional local dir or HF model id for seq2seq / causal)
    generator_model: Optional[str] = Field(
        default="google/flan-t5-small",
        description="HF model id or local path; seq2seq recommended for JSON-style outputs on CPU",
    )
    generator_revision: Optional[str] = Field(
        default=None,
        description="HF git revision for generator tokenizer+weights when using a Hub id",
    )
    generator_baseline_revision: Optional[str] = None
    generator_baseline_model: Optional[str] = Field(
        default=None,
        description="Second model for evaluation compare (e.g. base checkpoint)",
    )
    generator_arch: Literal["auto", "causal", "seq2seq"] = Field(
        default="auto",
        description="LLM head type: auto uses path heuristics; override for custom local checkpoints",
    )
    generation_batch_size: int = 8
    max_new_tokens: int = 256
    generation_max_input_tokens: int = Field(
        default=1024,
        ge=512,
        description="Prompt length limit. Context is shortened first, so the target code stays in the prompt",
    )
    generation_max_prompt_tokens_per_batch: int = Field(
        default=8192,
        ge=512,
        description="Soft cap: max(prompt_lens)*batch_size heuristic for dynamic batching",
    )
    generation_dynamic_batching: bool = Field(
        default=True,
        description="Pack prompts by length; reduces padding waste vs fixed batch_size",
    )
    generation_oom_retry_halving: bool = Field(
        default=True,
        description="On CUDA OOM, retry generation with smaller sub-batches",
    )

    @model_validator(mode="after")
    def pin_hub_models(self):
        pins = {
            "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            "google/flan-t5-small": "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab",
        }
        for role in ("embedding", "generator", "generator_baseline"):
            name = getattr(self, f"{role}_model")
            if not name or Path(name).is_dir():
                continue
            revision = getattr(self, f"{role}_revision") or pins.get(name)
            if not revision or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
                raise ValueError(f"Set the full Hub commit SHA in CODE_INTEL_{role.upper()}_REVISION")
            setattr(self, f"{role}_revision", revision)
        return self

    # Paths
    outputs_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent / "outputs")
    cache_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent / "outputs" / "cache")

    # Jobs + parallelism
    job_backend: Literal["local", "celery"] = Field(
        default="local",
        description="local=ThreadPoolExecutor; celery=distributed worker (requires broker)",
    )
    celery_broker_url: Optional[str] = Field(
        default=None,
        description="Redis URL for Celery (e.g. redis://localhost:6379/0) when job_backend=celery",
    )
    job_executor_workers: int = Field(default=2, ge=1, description="Background analyze threads (local backend)")
    max_concurrent_analyze_jobs: int = Field(
        default=2,
        ge=1,
        description="Max concurrent execute_analyze runs per process (semaphore)",
    )
    max_analyze_workers: int = Field(default=4, ge=1, description="ThreadPool for per-file static analysis")
    analyze_prep_workers: int = Field(
        default=0,
        ge=0,
        description="ThreadPool for per-file read/lang/query prep (0 = min(8, CPU count))",
    )
    context_build_workers: int = Field(
        default=0,
        ge=0,
        description="ThreadPool for building RAG context strings (0 = min(8, CPU count))",
    )
    analyze_insight_cache: bool = Field(
        default=True,
        description="Reuse LLM outputs when file+retrieval signature unchanged (lint still runs)",
    )
    ingestion_file_workers: int = Field(
        default=0,
        ge=0,
        description="Parallel per-file chunking during ingest (0 = sequential; 4+ recommended for large trees)",
    )
    generation_json_retries: int = Field(default=3, ge=1, description="Attempts to obtain valid JSON from the LLM")
    citation_json_retries: int = Field(
        default=3,
        ge=1,
        description="Extra passes when JSON parses but cited_chunk_ids are invalid",
    )

    # HTTP controls (SlowAPI; in-memory per process)
    rate_limit_default: str = Field(default="120/minute", description="Default limit for decorated routes")
    rate_limit_analyze: str = Field(default="20/minute", description="POST /v1/jobs/analyze")
    rate_limit_summarize: str = Field(default="60/minute", description="POST /v1/summarize")

    # Browser origins allowed to call the full API from another site. Empty allows none.
    cors_origins: tuple[str, ...] = Field(
        default=(),
        description='JSON list of exact origins, for example ["https://docs.example.com"]',
    )

    @field_validator("cors_origins")
    @classmethod
    def exact_origins(cls, origins: tuple[str, ...]) -> tuple[str, ...]:
        for origin in origins:
            if not re.fullmatch(r"https?://[a-z0-9.-]+(:[0-9]{1,5})?", origin):
                raise ValueError("List each CORS origin as scheme and host in lower case, with no path or wildcard")
        return origins

    # Logging
    log_json: bool = Field(default=True, description="Emit one JSON object per log line on stderr")

    # Ingestion
    default_branch: str = "main"
    allowed_extensions: tuple[str, ...] = (".py", ".js", ".ts", ".tsx", ".ipynb")

    # Quality tools
    pylint_timeout_sec: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
