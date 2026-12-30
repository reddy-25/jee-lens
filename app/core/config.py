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

    chunk_target_chars: int = 1800
    chunk_max_chars: int = 3000

    corpus_dir: Path = Field(default=PROJECT_ROOT / "corpus")
    cache_dir: Path = Field(default=PROJECT_ROOT / "corpus" / ".cache")
    render_page_images: bool = True
    page_image_dpi: int = 110

    otel_endpoint: str = ""
    service_name: str = "jee-lens"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
