from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Query

from app.controllers.deps import ContainerDep
from app.models.domain import Document, DocumentStatus, Question

router = APIRouter(tags=["catalog"])

Limit = Annotated[int, Query(ge=1, le=1000)]
Offset = Annotated[int, Query(ge=0)]


@router.get("/documents", response_model=list[Document])
async def list_documents(
    c: ContainerDep,
    exam: str | None = None,
    subject: str | None = None,
    class_level: Annotated[int | None, Query(ge=11, le=12)] = None,
    year: int | None = None,
    kind: str | None = None,
    status: DocumentStatus | None = None,
    limit: Limit = 100,
    offset: Offset = 0,
) -> list[Document]:
    return await c.catalog.list_documents(
        exam=exam,
        subject=subject,
        class_level=class_level,
        year=year,
        kind=kind,
        status=status,
        limit=limit,
        offset=offset,
    )


@router.get("/documents/{doc_id}")
async def get_document(c: ContainerDep, doc_id: str) -> dict[str, Any]:
    doc, job = await c.catalog.get_document(doc_id)
    return {"document": doc.model_dump(mode="json"), "latest_job": job}


@router.get("/questions", response_model=list[Question])
async def list_questions(
    c: ContainerDep,
    exam: str | None = None,
    year: int | None = None,
    paper: int | None = None,
    session: int | None = None,
    subject: str | None = None,
    qtype: str | None = None,
    has_answer: bool | None = None,
    limit: Limit = 100,
    offset: Offset = 0,
) -> list[Question]:
    return await c.catalog.list_questions(
        exam=exam,
        year=year,
        paper=paper,
        session=session,
        subject=subject,
        qtype=qtype,
        has_answer=has_answer,
        limit=limit,
        offset=offset,
    )


@router.get("/questions/stats")
async def question_stats(c: ContainerDep) -> list[dict[str, Any]]:
    return await c.catalog.question_stats()


@router.get("/questions/{question_id}", response_model=Question)
async def get_question(c: ContainerDep, question_id: UUID) -> Question:
    return await c.catalog.get_question(question_id)
