"""Tools over our own corpus: NCERT search and past-paper lookup (never returns answers)."""

from __future__ import annotations

from typing import Any

from app.models.domain import SearchFilters
from app.repositories.interfaces import QuestionRepository
from app.services.search_service import SearchService
from app.tools.base import Tool, ToolError

_SUBJECT = {"type": "string", "enum": ["maths", "physics", "chemistry"]}


def search_textbook_tool(search: SearchService) -> Tool:
    async def run(query: str, subject: str | None = None, top_k: int = 4) -> dict[str, Any]:
        if not query.strip():
            raise ToolError("query must not be empty")
        res = await search.search(query, SearchFilters(subject=subject), top_k=max(1, min(int(top_k), 8)))
        return {
            "results": [
                {
                    "citation": r.citation.label(),
                    "doc_id": r.citation.doc_id,
                    "page": r.citation.page_start,
                    "heading": r.heading,
                    "text": r.content[:800],
                }
                for r in res.results
            ]
        }

    return Tool(
        name="search_textbook",
        description=(
            "Search the NCERT class 11 and 12 Physics, Chemistry and Mathematics textbooks (hybrid dense + "
            "keyword search). Returns passages with book, chapter and page citations. Use it to look up a "
            "definition, law, formula, reaction or worked example."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "subject": _SUBJECT,
                "top_k": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["query"],
        },
        handler=run,
        tags=("maths", "physics", "chemistry", "corpus"),
    )


def past_paper_tool(questions: QuestionRepository) -> Tool:
    async def run(query: str, subject: str | None = None, limit: int = 5) -> dict[str, Any]:
        found = await questions.search_text(query, max(1, min(int(limit), 10)), subject)
        return {
            "questions": [
                {
                    "exam": q.exam,
                    "year": q.year,
                    "paper": q.paper,
                    "number": q.number,
                    "subject": q.subject,
                    "qtype": q.qtype.value,
                    "text": q.text[:600],
                }
                for q in found
            ]
        }

    return Tool(
        name="past_paper_lookup",
        description=(
            "Find similar questions from past JEE (Advanced) papers by keywords, with exam, year, paper, "
            "number and type. Answers are not returned. Use it to see how a topic has been asked before."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "subject": _SUBJECT,
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
        },
        handler=run,
        tags=("corpus",),
    )
