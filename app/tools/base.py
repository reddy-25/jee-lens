"""Tools shared by the solver agents and the MCP server.

A tool is a name, a description, a JSON schema for its arguments and an async handler. The registry
renders them in the function-calling format both Ollama and OpenAI-compatible APIs accept, runs calls
with typed errors turned into tool messages, and selects the top-k tools for a request by embedding
similarity so the model only sees schemas it is likely to need (design §2.7).
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.core.telemetry import tracer
from app.services.embeddings import Embedder

log = logging.getLogger(__name__)
_tracer = tracer(__name__)

Handler = Callable[..., Awaitable[dict[str, Any]]]


class ToolError(Exception):
    """Bad arguments or a failed computation; reported back to the model, not raised to the caller."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    tags: tuple[str, ...] = ()
    embedding: list[float] = field(default_factory=list)

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class ToolRegistry:
    def __init__(self, tools: Sequence[Tool], embedder: Embedder | None = None) -> None:
        self._tools = {t.name: t for t in tools}
        self._embedder = embedder

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    @property
    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def subset(self, names: Sequence[str]) -> list[Tool]:
        return [self._tools[n] for n in names if n in self._tools]

    async def index(self) -> None:
        """Embed every tool description once (lazily, on first selection)."""
        if self._embedder is None:
            return
        pending = [t for t in self._tools.values() if not t.embedding]
        if not pending:
            return
        vectors = await self._embedder.embed_documents([f"{t.name}: {t.description}" for t in pending])
        for tool, vec in zip(pending, vectors, strict=True):
            tool.embedding = vec

    async def rank(self, request: str, candidates: Sequence[Tool] | None = None) -> list[tuple[Tool, float]]:
        pool = list(candidates) if candidates is not None else self.tools
        if self._embedder is None:
            return [(t, 0.0) for t in pool]
        await self.index()
        query = await self._embedder.embed_query(request[:2000])
        scored = [(t, _cosine(query, t.embedding)) for t in pool]
        return sorted(scored, key=lambda s: -s[1])

    async def select(self, request: str, k: int, candidates: Sequence[Tool] | None = None) -> list[Tool]:
        return [t for t, _ in (await self.rank(request, candidates))[:k]]

    async def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool {name}; available: {sorted(self._tools)}"}
        with _tracer.start_as_current_span("tool.call") as span:
            span.set_attribute("tool.name", name)
            try:
                result = await tool.handler(**arguments)
            except ToolError as exc:
                span.set_attribute("tool.error", str(exc))
                return {"error": str(exc)}
            except TypeError as exc:
                return {"error": f"bad arguments for {name}: {exc}"}
        return result


def to_tool_message(result: dict[str, Any], limit: int = 4000) -> str:
    text = json.dumps(result, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "...(truncated)"
