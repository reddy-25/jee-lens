from __future__ import annotations

import asyncio
from collections import OrderedDict

from app.core.errors import NotFoundError
from app.models.domain import Question
from app.pipeline.papers.crop import crop_question
from app.repositories.interfaces import DocumentRepository
from app.services.storage import ObjectStore


class QuestionImageService:
    """Crops a stored question out of its paper PDF (for the VLM reader and the UI)."""

    def __init__(
        self, documents: DocumentRepository, store: ObjectStore, dpi: int, cache_docs: int = 4
    ) -> None:
        self._documents = documents
        self._store = store
        self._dpi = dpi
        self._cache: OrderedDict[str, bytes] = OrderedDict()
        self._cache_docs = cache_docs

    async def _pdf(self, s3_key: str) -> bytes:
        if s3_key in self._cache:
            self._cache.move_to_end(s3_key)
            return self._cache[s3_key]
        data = await asyncio.to_thread(self._store.get_bytes, s3_key)
        self._cache[s3_key] = data
        while len(self._cache) > self._cache_docs:
            self._cache.popitem(last=False)
        return data

    async def crops(self, question: Question) -> list[bytes]:
        doc = await self._documents.get(question.document_id)
        if doc is None:
            raise NotFoundError(f"document for question {question.id} not found")
        pdf = await self._pdf(doc.s3_key)
        first_page = min(question.page_numbers) if question.page_numbers else 1
        return await asyncio.to_thread(
            crop_question, pdf, question.exam, question.number, first_page, self._dpi
        )
