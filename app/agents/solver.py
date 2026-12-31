"""Solver: subject specialists (maths / physics / chemistry) or one generalist, with tool calling.

Each specialist has its own prompt, model and tool set. The loop lets the model call tools for up to
`tool_rounds` rounds; if the reasoning model runs out of tokens before stating an answer, one short
follow-up asks for the final line only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from app.agents import prompts
from app.agents.base import over_budget, step, tokens
from app.models.solve import Attempt, Evidence, ReadProblem, SolveState, ToolTrace
from app.pipeline.solve.answers import extract, raw_final
from app.services.llm import LLM, NO_THINK, ChatResult, Message
from app.tools.base import Tool, ToolRegistry, to_tool_message


@dataclass(frozen=True)
class SolverProfile:
    name: str
    model: str
    prompt: str
    tools: tuple[str, ...]


def render_problem(problem: ReadProblem) -> str:
    lines = [f"Subject: {problem.subject}. Question type: {problem.qtype.value}.", "", problem.text]
    if problem.diagram:
        lines += ["", f"Figure: {problem.diagram}"]
    if problem.options:
        lines += [""] + [f"({o.label}) {o.text}" for o in problem.options]
    return "\n".join(lines)


def render_evidence(evidence: list[Evidence]) -> str:
    if not evidence:
        return ""
    blocks = [f"[{e.ref}] {e.citation.label()} - {e.heading or ''}\n{e.content}" for e in evidence]
    return "Relevant NCERT excerpts (may or may not be needed):\n\n" + "\n\n".join(blocks)


class SolverAgent:
    name = "solver"

    def __init__(
        self,
        llm: LLM,
        registry: ToolRegistry,
        profiles: dict[str, SolverProfile],
        generalist: SolverProfile,
        *,
        max_tokens: int,
        tool_rounds: int,
        tool_top_k: int,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._profiles = profiles
        self._generalist = generalist
        self._max_tokens = max_tokens
        self._tool_rounds = tool_rounds
        self._tool_top_k = tool_top_k

    def profile_for(self, subject: str, specialists: bool) -> SolverProfile:
        return self._profiles.get(subject, self._generalist) if specialists else self._generalist

    async def _tools_for(self, state: SolveState, profile: SolverProfile, query: str) -> list[Tool]:
        cfg = state.request.config
        if not cfg.use_tools:
            return []
        candidates = self._registry.subset(profile.tools)
        if cfg.tool_selection == "embedding":
            return await self._registry.select(query, self._tool_top_k, candidates)
        return candidates

    async def run(self, state: SolveState) -> dict[str, Any]:
        started = time.perf_counter()
        problem = state.problem
        assert problem is not None, "solver runs after the reader"
        cfg = state.request.config
        profile = self.profile_for(problem.subject, cfg.specialists)
        feedback = None
        if state.verdicts and not state.verdicts[-1].passed and state.attempts:
            last = state.attempts[-1]
            feedback = (
                f"A previous attempt answered {last.raw_answer or 'nothing'}, and an independent check "
                f"rejected it: {state.verdicts[-1].reason}. Re-solve from scratch, find the mistake, and "
                "answer again."
            )
        user = render_problem(problem)
        if cfg.use_rag and state.evidence:
            user = render_evidence(state.evidence) + "\n\n---\n\n" + user
        if feedback:
            user += "\n\n" + feedback
        system = profile.prompt + "\n\n" + prompts.ANSWER_FORMAT[problem.qtype]
        tools = await self._tools_for(state, profile, problem.text)
        messages = [Message("system", system), Message("user", user)]
        results: list[ChatResult] = []
        traces: list[ToolTrace] = []
        res: ChatResult | None = None
        for _round in range(self._tool_rounds + 1):
            offer = tools if _round < self._tool_rounds else []
            res = await self._llm.chat(
                profile.model,
                messages,
                tools=[t.schema() for t in offer] or None,
                think=cfg.think,
                max_tokens=self._max_tokens,
                prefill=None if cfg.think else NO_THINK,
            )
            results.append(res)
            if not res.tool_calls:
                break
            messages.append(Message("assistant", res.content, tool_calls=res.tool_calls))
            for call in res.tool_calls:
                t0 = time.perf_counter()
                out = await self._registry.call(call.name, call.arguments)
                text = to_tool_message(out)
                traces.append(
                    ToolTrace(
                        name=call.name,
                        arguments=call.arguments,
                        result=text[:1000],
                        seconds=round(time.perf_counter() - t0, 2),
                    )
                )
                messages.append(Message("tool", text, tool_name=call.name))
            if over_budget(state.model_copy(update={"tokens_used": state.tokens_used + tokens(results)})):
                break
        assert res is not None
        working = res.content
        if raw_final(working) is None:
            # Reasoning ran out (or the model forgot the format): ask once for the final line only.
            messages.append(Message("assistant", working or (res.thinking[-3000:] if res.thinking else "")))
            messages.append(
                Message(
                    "user",
                    "Stop here. Reply with only the final line: " + prompts.ANSWER_FORMAT[problem.qtype],
                )
            )
            nudge = await self._llm.chat(
                profile.model, messages, think=False, max_tokens=60, prefill=NO_THINK + "FINAL: "
            )
            results.append(nudge)
            working = (working + "\n\nFINAL: " + nudge.content).strip()
        raw = raw_final(working)
        attempt = Attempt(
            solver=profile.name,
            model=profile.model,
            answer=extract(working, problem.qtype),
            raw_answer=raw,
            working=working[-6000:],
            tools_offered=[t.name for t in tools],
            tool_calls=traces,
            feedback=feedback,
            truncated=any(r.truncated for r in results),
        )
        summary = f"{profile.name}: answer {attempt.answer or raw or 'none'}, {len(traces)} tool calls"
        return {
            "attempts": [attempt],
            "steps": [step(f"solver[{profile.name}]", results, summary, started)],
            "tokens_used": tokens(results),
        }
