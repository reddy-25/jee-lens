"""Embedding-based tool selection: recall@k on a labelled request set, and prompt tokens saved.

Recall@k: share of requests whose expected tool is among the top-k tools ranked by cosine similarity
between the request embedding and each tool's "name: description" embedding (nomic-embed-text).

Tokens: the model's real prompt token count (Ollama prompt_eval_count) with all tool schemas vs only the
top-k, minus the count with no tools, i.e. the context the tool schemas cost per request. A random nonce
leads the system message so Ollama's prefix cache cannot hide tokens.
"""

from __future__ import annotations

import json
import statistics
import uuid
from pathlib import Path
from typing import Any

from app.services.llm import LLM, Message
from app.tools.base import Tool, ToolRegistry


def load_requests(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def recall(
    registry: ToolRegistry, requests: list[dict[str, Any]], ks: tuple[int, ...]
) -> dict[str, Any]:
    hits = {k: 0 for k in ks}
    rr: list[float] = []
    misses: list[dict[str, Any]] = []
    for r in requests:
        ranked = [t.name for t, _ in await registry.rank(r["request"])]
        rank = next((i + 1 for i, name in enumerate(ranked) if name in r["tools"]), None)
        rr.append(1 / rank if rank else 0.0)
        for k in ks:
            hits[k] += int(rank is not None and rank <= k)
        if rank != 1:
            misses.append({"request": r["request"], "expected": r["tools"], "top3": ranked[:3]})
    return {
        **{f"recall@{k}": round(hits[k] / len(requests), 3) for k in ks},
        "mrr": round(statistics.mean(rr), 3),
        "not_first": misses,
    }


async def _prompt_tokens(llm: LLM, model: str, request: str, tools: list[Tool]) -> int:
    res = await llm.chat(
        model,
        [Message("system", f"nonce {uuid.uuid4().hex}"), Message("user", request)],
        tools=[t.schema() for t in tools] or None,
        max_tokens=1,
    )
    return res.prompt_tokens


async def tokens(
    llm: LLM, model: str, registry: ToolRegistry, requests: list[dict[str, Any]], ks: tuple[int, ...]
) -> dict[str, Any]:
    overhead: dict[str, list[int]] = {"all": [], **{f"top{k}": [] for k in ks}}
    for r in requests:
        base = await _prompt_tokens(llm, model, r["request"], [])
        overhead["all"].append(await _prompt_tokens(llm, model, r["request"], registry.tools) - base)
        for k in ks:
            selected = await registry.select(r["request"], k)
            overhead[f"top{k}"].append(await _prompt_tokens(llm, model, r["request"], selected) - base)
    mean_all = statistics.mean(overhead["all"])
    out: dict[str, Any] = {"model": model, "requests": len(requests), "tools": len(registry.tools)}
    for key, values in overhead.items():
        mean = statistics.mean(values)
        out[f"schema_tokens_{key}"] = round(mean, 1)
        if key != "all":
            out[f"saved_{key}"] = round(1 - mean / mean_all, 3)
    return out
