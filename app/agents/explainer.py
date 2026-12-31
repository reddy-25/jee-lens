"""Explainer + citation check (design §2.7).

The explainer writes a cited explanation and returns, for every citation, a phrase quoted from the
excerpt. cite_check resolves each citation to the real NCERT page rows and fuzzy-matches the quote
against the page text; citations that fail are dropped from the answer and counted in evals.
"""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel, ValidationError

from app.agents import prompts
from app.agents.base import step, tokens
from app.agents.solver import render_problem
from app.models.solve import CheckedCitation, Explanation, SolveState
from app.pipeline.solve.citations import match_score, strip_refs
from app.pipeline.solve.jsontext import json_object
from app.repositories.interfaces import ContentRepository
from app.services.llm import LLM, ChatResult, Message

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"ref": {"type": "integer"}, "quote": {"type": "string"}},
                "required": ["ref", "quote"],
            },
        },
    },
    "required": ["explanation", "citations"],
}


class _Cite(BaseModel):
    ref: int
    quote: str


class _Out(BaseModel):
    explanation: str
    citations: list[_Cite] = []


class ExplainerAgent:
    name = "explainer"

    def __init__(self, llm: LLM, model: str, content: ContentRepository, min_score: float = 85.0) -> None:
        self._llm = llm
        self._model = model
        self._content = content
        self._min_score = min_score

    async def run(self, state: SolveState) -> dict[str, Any]:
        started = time.perf_counter()
        problem = state.problem
        assert problem is not None
        if not state.request.config.explain:
            return {"steps": [step(self.name, [], "skipped", started)]}
        attempt = state.attempts[-1] if state.attempts else None
        answer = state.final_answer or (attempt.answer if attempt else None)
        # Question first and last: with the excerpts first, gemma3:4b explained a worked example from an
        # excerpt instead of the question in our first end-to-end test.
        excerpts = "\n\n".join(
            f"[{e.ref}] {e.citation.label()} - {e.heading or ''}\n{e.content}" for e in state.evidence
        )
        user = (
            "QUESTION TO EXPLAIN:\n"
            + render_problem(problem)
            + f"\n\nCorrect answer: {answer}\n\nSolver's working (for reference):\n"
            + (attempt.working[-2500:] if attempt else "")
            + "\n\n---\nTextbook excerpts you may cite (they are background, not the question):\n\n"
            + (excerpts or "(none)")
            + "\n\n---\nNow explain the QUESTION TO EXPLAIN above and why the answer is "
            + f"{answer}. Return JSON."
        )
        results: list[ChatResult] = []
        res = await self._llm.chat(
            self._model,
            [Message("system", prompts.EXPLAINER), Message("user", user)],
            json_schema=_SCHEMA,
            temperature=0.2,
            max_tokens=1500,
        )
        results.append(res)
        try:
            out = _Out.model_validate(json.loads(json_object(res.content)))
        except (json.JSONDecodeError, ValidationError):
            out = _Out(explanation=res.content.strip())
        explanation = await self.cite_check(out, state)
        valid = sum(c.valid for c in explanation.citations)
        summary = f"{len(explanation.citations)} citations, {valid} verified against the page text"
        return {
            "explanation": explanation,
            "steps": [step(self.name, results, summary, started)],
            "tokens_used": tokens(results),
        }

    async def cite_check(self, out: _Out, state: SolveState) -> Explanation:
        by_ref = {e.ref: e for e in state.evidence}
        checked: list[CheckedCitation] = []
        for c in out.citations:
            ev = by_ref.get(c.ref)
            if ev is None:
                checked.append(CheckedCitation(ref=c.ref, quote=c.quote, valid=False, score=0.0))
                continue
            pages = await self._content.page_texts(
                ev.citation.doc_id, ev.citation.page_start, ev.citation.page_end
            )
            best_page, best = None, 0.0
            for number, text in pages.items():
                s = match_score(c.quote, text)
                if s > best:
                    best_page, best = number, s
            checked.append(
                CheckedCitation(
                    ref=c.ref,
                    quote=c.quote,
                    valid=best >= self._min_score,
                    score=round(best, 1),
                    citation=ev.citation,
                    page_number=best_page,
                )
            )
        invalid = {c.ref for c in checked if not c.valid}
        valid_refs = {c.ref for c in checked if c.valid}
        return Explanation(text=strip_refs(out.explanation, invalid - valid_refs), citations=checked)
