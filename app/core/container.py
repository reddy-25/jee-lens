"""Composition root: builds every dependency once and wires them by constructor injection."""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from redis import Redis

from app.core.config import Settings
from app.pipeline.ingestion.chunker import NcertChunker
from app.repositories.postgres.content import PgChunkSearchRepository, PgContentRepository
from app.repositories.postgres.db import Pool, make_pool
from app.repositories.postgres.documents import PgDocumentRepository
from app.repositories.postgres.jobs import PgJobRepository
from app.repositories.postgres.questions import PgQuestionRepository
from app.services.catalog_service import CatalogService
from app.services.embeddings import OllamaEmbedder
from app.services.ingestion_service import IngestionService
from app.services.reranker import NoopReranker, Reranker, TeiReranker
from app.services.search_service import SearchService
from app.services.storage import MinioStore
from app.workers.queue import IngestionQueue


@dataclass
class Container:
    settings: Settings
    pool: Pool
    ollama_http: httpx.AsyncClient
    reranker_http: httpx.AsyncClient | None
    redis: Redis  # type: ignore[type-arg]
    store: MinioStore
    embedder: OllamaEmbedder
    search: SearchService
    catalog: CatalogService
    ingestion: IngestionService
    queue: IngestionQueue

    @classmethod
    def build(cls, settings: Settings) -> Container:
        pool = make_pool(settings.database_url, settings.db_pool_min, settings.db_pool_max)
        ollama_http = httpx.AsyncClient(base_url=settings.ollama_url, timeout=settings.embed_timeout_s)
        reranker_http = (
            httpx.AsyncClient(base_url=settings.reranker_url, timeout=settings.reranker_timeout_s)
            if settings.reranker_url
            else None
        )
        reranker: Reranker = TeiReranker(reranker_http) if reranker_http else NoopReranker()
        redis = Redis.from_url(settings.redis_url)
        store = MinioStore.from_settings(settings)
        embedder = OllamaEmbedder(ollama_http, settings.embed_model, settings.embed_dim, settings.embed_batch)
        documents = PgDocumentRepository(pool)
        content = PgContentRepository(pool)
        questions = PgQuestionRepository(pool)
        jobs = PgJobRepository(pool)
        return cls(
            settings=settings,
            pool=pool,
            ollama_http=ollama_http,
            reranker_http=reranker_http,
            redis=redis,
            store=store,
            embedder=embedder,
            search=SearchService(
                PgChunkSearchRepository(pool),
                embedder,
                reranker,
                rrf_k=settings.rrf_k,
                candidates=settings.search_candidates,
            ),
            catalog=CatalogService(documents, questions, jobs),
            ingestion=IngestionService(
                documents,
                content,
                questions,
                jobs,
                store,
                embedder,
                NcertChunker(settings.chunk_target_chars, settings.chunk_max_chars),
                settings.page_image_dpi if settings.render_page_images else None,
            ),
            queue=IngestionQueue(redis, documents, jobs, settings.queue_name, settings.job_timeout_s),
        )

    async def start(self) -> None:
        await self.pool.open(wait=False)

    async def close(self) -> None:
        await self.pool.close()
        await self.ollama_http.aclose()
        if self.reranker_http:
            await self.reranker_http.aclose()
        self.redis.close()
