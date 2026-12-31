"""Orchestrator: a LangGraph state machine over the five subagents (design §2.7).

    START -> reader -> researcher -> solver -> verifier
    verifier --pass--> finalize -> explainer -> END
    verifier --fail & resolves left & budget ok--> solver (with the failure reason)
    verifier --fail & exhausted--> finalize(verified=false) -> explainer -> END

The flow is fixed except for the verification loop, which keeps runs predictable and cheap to trace.
Budgets (re-solves, tokens, wall clock) end the loop early with the best candidate marked unverified.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import AsyncIterator
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.base import Agent, over_budget
from app.agents.explainer import ExplainerAgent
from app.agents.reader import ReaderAgent
from app.agents.researcher import ResearcherAgent
from app.agents.solver import SolverAgent
from app.agents.verifier import VerifierAgent
from app.core.telemetry import tracer
from app.models.solve import SolveRequest, SolveResult, SolveState
from app.pipeline.solve.answers import same_answer
from app.repositories.interfaces import SolveRunRepository

log = logging.getLogger(__name__)
_tracer = tracer(__name__)


def pick_final(state: SolveState) -> tuple[str | None, bool]:
    """Answer to report. Verified if the last verdict passed; otherwise the answer most often reached
    by any attempt or independent re-solve (ties go to the latest attempt)."""
    if not state.attempts:
        return None, False
    last = state.attempts[-1]
    if state.verdicts and state.verdicts[-1].passed and len(state.verdicts) == len(state.attempts):
        return last.answer, True
    if state.problem is None:
        return last.answer, False
    qtype = state.problem.qtype
    candidates = [a.answer for a in state.attempts] + [v.independent_answer for v in state.verdicts]
    votes: Counter[str] = Counter()
    for c in candidates:
        if c is None:
            continue
        key = next((k for k in votes if same_answer(k, c, qtype)), c)
        votes[key] += 1
    if not votes:
        return None, False
    top = max(votes.values())
    leaders = [k for k, n in votes.items() if n == top]
    for a in reversed(state.attempts):
        for k in leaders:
            if a.answer is not None and same_answer(k, a.answer, qtype):
                return k, False
    return leaders[0], False


class SolveService:
    def __init__(
        self,
        reader: ReaderAgent,
        researcher: ResearcherAgent,
        solver: SolverAgent,
        verifier: VerifierAgent,
        explainer: ExplainerAgent,
        runs: SolveRunRepository | None,
        *,
        max_resolves: int,
        token_budget: int,
        timeout_s: float,
    ) -> None:
        self._agents: dict[str, Agent] = {
            "reader": reader,
            "researcher": researcher,
            "solver": solver,
            "verifier": verifier,
            "explainer": explainer,
        }
        self._runs = runs
        self._max_resolves = max_resolves
        self._token_budget = token_budget
        self._timeout_s = timeout_s
        self._graph = self._build()

    def _node(self, name: str) -> Any:
        agent = self._agents[name]

        async def run(state: SolveState) -> dict[str, Any]:
            with _tracer.start_as_current_span(f"agent.{name}") as span:
                update: dict[str, Any] = await agent.run(state)
                for s in update.get("steps", []):
                    span.set_attribute("agent.prompt_tokens", s.prompt_tokens)
                    span.set_attribute("agent.completion_tokens", s.completion_tokens)
                    span.set_attribute("agent.summary", s.summary[:200])
                return update

        return run

    @staticmethod
    async def _finalize(state: SolveState) -> dict[str, Any]:
        answer, verified = pick_final(state)
        reason = state.stop_reason
        if reason is None:
            if verified:
                reason = "verified"
            elif not state.request.config.verify:
                reason = "not_verified (verifier off)"
            else:
                reason = over_budget(state) or "resolves_exhausted"
        return {"final_answer": answer, "verified": verified, "stop_reason": reason}

    def _after_reader(self, state: SolveState) -> str:
        return END if state.error else "researcher"

    def _after_solver(self, state: SolveState) -> str:
        return "verifier" if state.request.config.verify else "finalize"

    def _after_verifier(self, state: SolveState) -> str:
        if state.verdicts[-1].passed:
            return "finalize"
        resolves_done = len(state.attempts) - 1
        if resolves_done >= state.max_resolves or over_budget(state):
            return "finalize"
        return "solver"

    def _build(self) -> Any:
        g = StateGraph(SolveState)
        for name in self._agents:
            g.add_node(name, self._node(name))
        g.add_node("finalize", self._finalize)
        g.add_edge(START, "reader")
        g.add_conditional_edges("reader", self._after_reader, ["researcher", END])
        g.add_edge("researcher", "solver")
        g.add_conditional_edges("solver", self._after_solver, ["verifier", "finalize"])
        g.add_conditional_edges("verifier", self._after_verifier, ["solver", "finalize"])
        g.add_edge("finalize", "explainer")
        g.add_edge("explainer", END)
        return g.compile()

    def _initial(self, request: SolveRequest) -> SolveState:
        resolves = request.config.max_resolves
        return SolveState(
            request=request,
            deadline=time.time() + self._timeout_s,
            token_budget=self._token_budget,
            max_resolves=self._max_resolves if resolves is None else resolves,
        )

    async def stream(self, request: SolveRequest) -> AsyncIterator[dict[str, Any]]:
        """Yields {"node": name, "update": {...}} per finished node, then {"result": SolveResult}."""
        started = time.perf_counter()
        state = self._initial(request)
        with _tracer.start_as_current_span("solve") as span:
            trace_id = format(span.get_span_context().trace_id, "032x") if span.is_recording() else None
            merged = state.model_dump()
            async for chunk in self._graph.astream(state, stream_mode="updates"):
                for node, update in chunk.items():
                    if not update:
                        continue
                    for key, value in update.items():
                        if key in ("attempts", "verdicts", "steps"):
                            merged[key] = merged[key] + list(value)
                        elif key == "tokens_used":
                            merged[key] += value
                        else:
                            merged[key] = value
                    yield {"node": node, "update": update}
            final = SolveState.model_validate(merged)
            result = self._result(final, time.perf_counter() - started, trace_id)
            span.set_attribute("solve.verified", result.verified)
            span.set_attribute("solve.prompt_tokens", result.prompt_tokens)
            span.set_attribute("solve.completion_tokens", result.completion_tokens)
        if self._runs is not None:
            result.run_id = await self._runs.save(request, result)
        yield {"result": result}

    async def solve(self, request: SolveRequest) -> SolveResult:
        result: SolveResult | None = None
        async for event in self.stream(request):
            if "result" in event:
                result = event["result"]
        assert result is not None
        return result

    @staticmethod
    def _result(state: SolveState, seconds: float, trace_id: str | None) -> SolveResult:
        return SolveResult(
            problem=state.problem,
            answer=state.final_answer,
            verified=state.verified,
            stop_reason=state.stop_reason,
            attempts=state.attempts,
            verdicts=state.verdicts,
            evidence=state.evidence,
            explanation=state.explanation,
            steps=state.steps,
            prompt_tokens=sum(s.prompt_tokens for s in state.steps),
            completion_tokens=sum(s.completion_tokens for s in state.steps),
            seconds=round(seconds, 2),
            trace_id=trace_id,
            error=state.error,
        )

