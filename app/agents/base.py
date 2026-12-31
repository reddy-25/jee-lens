from __future__ import annotations

import time
from typing import Any, Protocol

from app.models.solve import AgentStep, SolveState
from app.services.llm import ChatResult


class Agent(Protocol):
    name: str

    async def run(self, state: SolveState) -> dict[str, Any]: ...


def step(agent: str, results: list[ChatResult], summary: str, started: float) -> AgentStep:
    return AgentStep(
        agent=agent,
        model=results[-1].model if results else None,
        served=",".join(sorted({r.served for r in results if r.served})) or None,
        prompt_tokens=sum(r.prompt_tokens for r in results),
        completion_tokens=sum(r.completion_tokens for r in results),
        seconds=round(time.perf_counter() - started, 2),
        summary=summary[:500],
    )


def tokens(results: list[ChatResult]) -> int:
    return sum(r.tokens for r in results)


def over_budget(state: SolveState) -> str | None:
    if state.tokens_used >= state.token_budget:
        return "token_budget"
    if time.time() >= state.deadline:
        return "timeout"
    return None
