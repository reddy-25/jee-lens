from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import httpx

from app.core.errors import DependencyError


class Embedder(Protocol):
    dim: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """nomic-embed-text via Ollama /api/embed.

    nomic-embed-text was trained with task prefixes; leaving them out measurably hurts retrieval, so
    documents and queries are prefixed differently.
    """

    DOC_PREFIX = "search_document: "
    QUERY_PREFIX = "search_query: "

    def __init__(self, client: httpx.AsyncClient, model: str, dim: int, batch_size: int = 32) -> None:
        self._client = client
        self._model = model
        self.dim = dim
        self._batch = batch_size

    async def _embed(self, inputs: list[str]) -> list[list[float]]:
        try:
            r = await self._client.post(
                "/api/embed", json={"model": self._model, "input": inputs, "truncate": True}
            )
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise DependencyError(f"ollama embed failed: {exc}") from exc
        vectors: list[list[float]] = r.json()["embeddings"]
        if len(vectors) != len(inputs) or any(len(v) != self.dim for v in vectors):
            raise DependencyError(f"ollama returned unexpected embedding shape for {self._model}")
        return vectors

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            out.extend(await self._embed([self.DOC_PREFIX + t for t in texts[i : i + self._batch]]))
        return out

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([self.QUERY_PREFIX + text]))[0]

    async def ping(self) -> bool:
        try:
            r = await self._client.get("/api/tags")
            return r.status_code == 200 and any(
                m["name"].split(":")[0] == self._model.split(":")[0] for m in r.json().get("models", [])
            )
        except httpx.HTTPError:
            return False
