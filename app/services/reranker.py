from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import httpx

from app.core.errors import DependencyError


class Reranker(Protocol):
    enabled: bool

    async def scores(self, query: str, passages: Sequence[str]) -> list[float]: ...


class NoopReranker:
    enabled = False

    async def scores(self, query: str, passages: Sequence[str]) -> list[float]:
        return [0.0] * len(passages)


class TeiReranker:
    """Cross-encoder served by HuggingFace text-embeddings-inference (POST /rerank)."""

    enabled = True

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def scores(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        try:
            r = await self._client.post(
                "/rerank", json={"query": query, "texts": list(passages), "truncate": True}
            )
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise DependencyError(f"reranker failed: {exc}") from exc
        out = [0.0] * len(passages)
        for item in r.json():
            out[int(item["index"])] = float(item["score"])
        return out
