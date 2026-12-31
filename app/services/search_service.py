from __future__ import annotations

import asyncio
import logging
import time

from app.core.errors import DependencyError, ValidationError
from app.core.telemetry import tracer
from app.models.domain import ScoredChunk, SearchFilters, SearchResponse
from app.pipeline.retrieval.rrf import reciprocal_rank_fusion
from app.repositories.interfaces import ChunkSearchRepository
from app.services.embeddings import Embedder
from app.services.reranker import Reranker

log = logging.getLogger(__name__)
_tracer = tracer(__name__)


class SearchService:
    """Hybrid retrieval: pgvector (dense) + Postgres FTS (sparse), fused with RRF, optionally reranked."""

    def __init__(
        self,
        repo: ChunkSearchRepository,
        embedder: Embedder,
        reranker: Reranker,
        rrf_k: int = 60,
        candidates: int = 50,
        sparse_weight: float = 1.0,
    ) -> None:
        self._repo = repo
        self._embedder = embedder
        self._reranker = reranker
        self._rrf_k = rrf_k
        self._candidates = candidates
        self.sparse_weight = sparse_weight

    async def search(
        self,
        query: str,
        filters: SearchFilters | None = None,
        top_k: int = 8,
        mode: str = "hybrid",
        rerank: bool = True,
    ) -> SearchResponse:
        query = query.strip()
        if not query:
            raise ValidationError("query must not be empty")
        if mode not in ("hybrid", "dense", "sparse"):
            raise ValidationError("mode must be hybrid, dense or sparse")
        filters = filters or SearchFilters()
        started = time.perf_counter()
        with _tracer.start_as_current_span("search") as span:
            span.set_attribute("search.mode", mode)
            dense: list[int] = []
            sparse: list[int] = []
            if mode in ("hybrid", "dense"):
                embedding = await self._embedder.embed_query(query)
                if mode == "hybrid":
                    dense, sparse = await asyncio.gather(
                        self._repo.dense(embedding, filters, self._candidates),
                        self._repo.sparse(query, filters, self._candidates),
                    )
                else:
                    dense = await self._repo.dense(embedding, filters, self._candidates)
            else:
                sparse = await self._repo.sparse(query, filters, self._candidates)

            fused = reciprocal_rank_fusion(
                {"dense": dense, "sparse": sparse},
                k=self._rrf_k,
                weights={"dense": 1.0, "sparse": self.sparse_weight},
            )
            pool_size = max(top_k, 20) if rerank and self._reranker.enabled else top_k
            head = fused[:pool_size]
            hydrated = await self._repo.hydrate([f.key for f in head])
            results: list[ScoredChunk] = []
            for f in head:
                chunk = hydrated.get(f.key)
                if chunk is None:
                    continue
                chunk.rrf_score = round(f.score, 6)
                chunk.dense_rank = f.ranks.get("dense")
                chunk.sparse_rank = f.ranks.get("sparse")
                results.append(chunk)

            reranked = False
            if rerank and self._reranker.enabled and results:
                try:
                    scores = await self._reranker.scores(query, [r.content for r in results])
                    for r, s in zip(results, scores, strict=True):
                        r.rerank_score = round(s, 6)
                    results.sort(key=lambda r: -(r.rerank_score or 0.0))
                    reranked = True
                except DependencyError:
                    # Reranking is an optimisation; fall back to the fused order rather than failing.
                    log.warning("reranker unavailable, returning fused order")
            results = results[:top_k]
            span.set_attribute("search.results", len(results))
        return SearchResponse(
            query=query,
            took_ms=round((time.perf_counter() - started) * 1000, 1),
            reranked=reranked,
            results=results,
        )
