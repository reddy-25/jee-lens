from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from app.controllers.deps import ContainerDep
from app.models.domain import ChunkKind, SearchFilters, SearchResponse

router = APIRouter(tags=["search"])


class SearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    top_k: int = Field(default=8, ge=1, le=50)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    rerank: bool = True


@router.get("/search", response_model=SearchResponse)
async def search_get(
    c: ContainerDep,
    q: Annotated[str, Query(min_length=1, max_length=4000)],
    subject: str | None = None,
    class_level: Annotated[int | None, Query(ge=11, le=12)] = None,
    chapter: int | None = None,
    kind: ChunkKind | None = None,
    top_k: Annotated[int, Query(ge=1, le=50)] = 8,
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
    rerank: bool = True,
) -> SearchResponse:
    filters = SearchFilters(subject=subject, class_level=class_level, chapter_number=chapter, kind=kind)
    return await c.search.search(q, filters, top_k=top_k, mode=mode, rerank=rerank)


@router.post("/search", response_model=SearchResponse)
async def search_post(c: ContainerDep, body: SearchBody) -> SearchResponse:
    return await c.search.search(
        body.query, body.filters, top_k=body.top_k, mode=body.mode, rerank=body.rerank
    )
