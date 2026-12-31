from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="JEE_", env_file=".env", extra="ignore")

    env: str = "local"
    log_level: str = "INFO"
    log_json: bool = True

    database_url: str = "postgresql://jee:jee@localhost:8432/jee_lens"
    db_pool_min: int = 1
    db_pool_max: int = 10

    redis_url: str = "redis://localhost:8479/0"
    queue_name: str = "ingestion"
    job_timeout_s: int = 3600

    s3_endpoint: str = "localhost:8490"
    s3_access_key: str = "jeelens"
    s3_secret_key: SecretStr = SecretStr("jeelens-secret")
    s3_bucket: str = "jee-corpus"
    s3_secure: bool = False

    ollama_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768
    embed_batch: int = 32
    embed_timeout_s: float = 120.0

    # Optional cross-encoder served by HuggingFace TEI (/rerank). Empty disables reranking.
    reranker_url: str = ""
    reranker_timeout_s: float = 30.0

    rrf_k: int = 60
    search_candidates: int = 50
    # Full-corpus retrieval check (docs/PROGRESS.md): keyword search is weak on maths, so it gets half
    # weight in RRF, and the researcher (question-style queries) uses dense search, which measured best.
    search_sparse_weight: float = 0.5
    researcher_mode: str = "dense"

    chunk_target_chars: int = 1800
    chunk_max_chars: int = 3000

    corpus_dir: Path = Field(default=PROJECT_ROOT / "corpus")
    cache_dir: Path = Field(default=PROJECT_ROOT / "corpus" / ".cache")
    render_page_images: bool = True
    page_image_dpi: int = 110

    otel_endpoint: str = ""
    service_name: str = "jee-lens"

    # Model gateway. "openai" (default) talks to any OpenAI-compatible endpoint: the shared LiteLLM gateway,
    # which routes each model name to a free hosted provider (Groq, falling back to Cloudflare; Gemini) or
    # to local Ollama. "ollama" talks to Ollama's /api/chat at ollama_url directly (fully local).
    # Agents are spread across models because free tiers rate-limit per model.
    llm_backend: str = "openai"
    llm_url: str = "http://localhost:8090/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_timeout_s: float = 600.0
    llm_num_ctx: int = 16384
    reader_model: str = "gemini-flash"
    classifier_model: str = "gpt-oss-20b"
    solver_model: str = "gpt-oss-120b"
    maths_model: str = ""
    physics_model: str = ""
    chemistry_model: str = ""
    verifier_model: str = "qwen3.8-27b"
    explainer_model: str = "llama-3.3-70b"

    # Per-solve budgets (design §1.4): exceeding any returns the best candidate with verified=false.
    solve_max_resolves: int = 2
    solve_token_budget: int = 40000
    solve_timeout_s: float = 900.0
    solver_max_tokens: int = 6144
    verifier_max_tokens: int = 4096
    tool_rounds: int = 4
    tool_top_k: int = 4
    sympy_timeout_s: float = 10.0
    citation_min_score: float = 85.0
    question_image_dpi: int = 150


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
