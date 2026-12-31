"""Verifier: an independent re-solve by a different method plus deterministic format checks.

The verifier sees the candidate's final answer but not its working, so it cannot simply agree with the
reasoning. It passes when the candidate is well formed for the question type and the verifier's own
answer matches it; a VERDICT line is only used when the verifier gives no parseable answer.
"""

from __future__ import annotations

import re
import time
from typing import Any

from app.agents import prompts
from app.agents.base import step, tokens
from app.agents.solver import render_problem
from app.models.solve import SolveState, Verdict
from app.pipeline.solve.answers import extract, raw_final, same_answer
from app.services.llm import LLM, NO_THINK, ChatResult, Message

_VERDICT = re.compile(r"VERDICT\s*:\s*(PASS|FAIL)\s*[-:–]?\s*(.*)", re.I)


class VerifierAgent:
    name = "verifier"

    def __init__(self, llm: LLM, model: str, max_tokens: int) -> None:
        self._llm = llm
        self._model = model
        self._max_tokens = max_tokens

    async def run(self, state: SolveState) -> dict[str, Any]:
        started = time.perf_counter()
        problem, attempt = state.problem, state.attempts[-1]
        assert problem is not None
        if attempt.answer is None:
            verdict = Verdict(
                passed=False,
                format_ok=False,
                reason=f"the answer {attempt.raw_answer!r} is not a valid {problem.qtype.value} answer",
            )
            return {"verdicts": [verdict], "steps": [step(self.name, [], verdict.reason, started)]}
        user = (
            render_problem(problem)
            + f"\n\nProposed answer: {attempt.answer}\n\n"
            + prompts.ANSWER_FORMAT[problem.qtype]
        )
        results: list[ChatResult] = []
        res = await self._llm.chat(
            self._model,
            [Message("system", prompts.VERIFIER), Message("user", user)],
            think=state.request.config.think,
            max_tokens=self._max_tokens,
            prefill=None if state.request.config.think else NO_THINK,
        )
        results.append(res)
        text = res.content
        if raw_final(text) is None:
            # Without its own answer the verifier's PASS is just agreement; ask for the answer.
            nudge = await self._llm.chat(
                self._model,
                [
                    Message("system", prompts.VERIFIER),
                    Message("user", user),
                    Message("assistant", text or res.thinking[-3000:]),
                    Message("user", "Stop. Give only `FINAL: <answer>` and the `VERDICT:` line."),
                ],
                think=False,
                max_tokens=120,
                prefill=NO_THINK + "FINAL: ",
            )
            results.append(nudge)
            text = text + "\nFINAL: " + nudge.content
        independent = extract(text, problem.qtype)
        verdict_line = _VERDICT.findall(text)
        if independent is not None:
            passed = same_answer(independent, attempt.answer, problem.qtype)
            reason = (
                f"independent re-solve agrees ({independent})"
                if passed
                else f"independent re-solve got {independent}, not {attempt.answer}"
            )
            if not passed and verdict_line and verdict_line[-1][1].strip():
                reason += f": {verdict_line[-1][1].strip()[:300]}"
        elif verdict_line:
            passed = verdict_line[-1][0].upper() == "PASS"
            reason = verdict_line[-1][1].strip()[:300] or ("verifier passed" if passed else "verifier failed")
        else:
            passed, reason = False, "verifier gave no answer"
        verdict = Verdict(passed=passed, reason=reason, independent_answer=independent)
        return {
            "verdicts": [verdict],
            "steps": [step(self.name, results, ("PASS: " if passed else "FAIL: ") + reason, started)],
            "tokens_used": tokens(results),
        }
