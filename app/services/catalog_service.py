from __future__ import annotations

from typing import Any
from uuid import UUID

from app.core.errors import NotFoundError
from app.models.domain import Document, DocumentStatus, Question
from app.repositories.interfaces import DocumentRepository, JobRepository, QuestionRepository


class CatalogService:
    def __init__(
        self, documents: DocumentRepository, questions: QuestionRepository, jobs: JobRepository
    ) -> None:
        self._documents = documents
        self._questions = questions
        self._jobs = jobs

    async def list_documents(self, **filters: Any) -> list[Document]:
        return await self._documents.list(**filters)

    async def get_document(self, doc_id: str) -> tuple[Document, dict[str, Any] | None]:
        doc = await self._documents.get_by_doc_id(doc_id)
        if doc is None:
            raise NotFoundError(f"document {doc_id} not found")
        return doc, await self._jobs.latest_for(doc.id)

    async def pending_documents(self, kinds: set[str], force: bool) -> list[Document]:
        docs = await self._documents.list(limit=10_000)
        return [
            d
            for d in docs
            if d.kind in kinds
            and (force or d.status != DocumentStatus.INGESTED or d.ingested_sha256 != d.sha256)
        ]

    async def list_questions(self, **filters: Any) -> list[Question]:
        return await self._questions.list(**filters)

    async def get_question(self, question_id: UUID) -> Question:
        q = await self._questions.get(question_id)
        if q is None:
            raise NotFoundError(f"question {question_id} not found")
        return q

    async def question_stats(self) -> list[dict[str, Any]]:
        return await self._questions.stats()
