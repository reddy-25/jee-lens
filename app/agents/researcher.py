"""Researcher: hybrid search over NCERT with the reader's subject as a soft filter (design §2.7)."""

from __future__ import annotations

import time
from typing import Any

from app.agents.base import step
from app.models.domain import ChunkKind, SearchFilters
from app.models.solve import Evidence, ReadProblem, SolveState
from app.services.search_service import SearchService


def research_query(problem: ReadProblem) -> str:
    parts = [problem.text]
    if problem.chapter_guess:
        parts.insert(0, problem.chapter_guess)
    parts.extend(o.text for o in problem.options)
    return " ".join(" ".join(parts).split())[:1500]


class ResearcherAgent:
    name = "researcher"

    def __init__(
        self, search: SearchService, top_k: int = 4, max_chars: int = 1200, mode: str = "dense"
    ) -> None:
        self._search = search
        self._mode = mode
        self._top_k = top_k
        self._max_chars = max_chars

    async def run(self, state: SolveState) -> dict[str, Any]:
        started = time.perf_counter()
        problem = state.problem
        if problem is None or not state.request.config.use_rag:
            return {"steps": [step(self.name, [], "skipped (RAG off)", started)]}
        query = research_query(problem)
        k = self._top_k * 2
        res = await self._search.search(
            query, SearchFilters(subject=problem.subject), top_k=k, mode=self._mode
        )
        if not res.results:
            res = await self._search.search(query, SearchFilters(), top_k=k, mode=self._mode)
        # Exercises are questions, not explanations; prefer text, worked examples and summaries.
        chunks = [r for r in res.results if r.kind is not ChunkKind.EXERCISE][: self._top_k]
        evidence = [
            Evidence(
                ref=i,
                chunk_id=c.chunk_id,
                heading=c.heading,
                content=c.content[: self._max_chars],
                citation=c.citation,
            )
            for i, c in enumerate(chunks, 1)
        ]
        summary = "; ".join(e.citation.label() for e in evidence) or "no evidence found"
        return {"evidence": evidence, "steps": [step(self.name, [], summary, started)]}
