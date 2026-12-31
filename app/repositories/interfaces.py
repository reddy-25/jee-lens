from __future__ import annotations

import builtins
from collections.abc import Sequence
from typing import Any, Protocol
from uuid import UUID

from app.models.domain import (
    ChunkDraft,
    Document,
    DocumentStatus,
    PageText,
    Question,
    QuestionRecord,
    ScoredChunk,
    SearchFilters,
)
from app.models.manifest import ManifestEntry
from app.models.solve import SolveRequest, SolveResult


class DocumentRepository(Protocol):
    async def upsert_from_manifest(self, entry: ManifestEntry) -> Document: ...
    async def get(self, document_id: UUID) -> Document | None: ...
    async def get_by_doc_id(self, doc_id: str) -> Document | None: ...
    async def list(
        self,
        *,
        exam: str | None = None,
        subject: str | None = None,
        class_level: int | None = None,
        year: int | None = None,
        kind: str | None = None,
        status: DocumentStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Document]: ...
    async def set_status(
        self, document_id: UUID, status: DocumentStatus, error: str | None = None, sha256: str | None = None
    ) -> None: ...


class ContentRepository(Protocol):
    """Pages and chunks of a document; replaced atomically on re-ingestion."""

    async def replace_pages(self, document_id: UUID, pages: Sequence[PageText]) -> None: ...
    async def replace_chunks(
        self, document_id: UUID, chunks: Sequence[ChunkDraft], embeddings: Sequence[list[float]]
    ) -> int: ...
    async def count_chunks(self) -> int: ...
    async def page_texts(self, doc_id: str, first: int, last: int) -> dict[int, str]: ...
    async def page_image_key(self, doc_id: str, page_number: int) -> str | None: ...


class ChunkSearchRepository(Protocol):
    async def dense(self, embedding: list[float], filters: SearchFilters, limit: int) -> list[int]: ...
    async def sparse(self, query: str, filters: SearchFilters, limit: int) -> list[int]: ...
    async def hydrate(self, chunk_ids: Sequence[int]) -> dict[int, ScoredChunk]: ...


class QuestionRepository(Protocol):
    async def replace_for_document(self, document: Document, records: Sequence[QuestionRecord]) -> int: ...
    async def list(
        self,
        *,
        exam: str | None = None,
        year: int | None = None,
        paper: int | None = None,
        session: int | None = None,
        subject: str | None = None,
        qtype: str | None = None,
        has_answer: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Question]: ...
    async def get(self, question_id: UUID) -> Question | None: ...
    async def stats(self) -> builtins.list[dict[str, Any]]: ...
    async def merge_metadata(self, question_id: UUID, patch: dict[str, Any]) -> None: ...
    async def search_text(
        self, query: str, limit: int = 5, subject: str | None = None
    ) -> builtins.list[Question]: ...


class JobRepository(Protocol):
    async def create(self, document_id: UUID, queue_job_id: str | None) -> UUID: ...
    async def start(self, job_id: UUID) -> None: ...
    async def finish(self, job_id: UUID, stats: dict[str, Any]) -> None: ...
    async def fail(self, job_id: UUID, error: str) -> None: ...
    async def latest_for(self, document_id: UUID) -> dict[str, Any] | None: ...


class SolveRunRepository(Protocol):
    async def save(self, request: SolveRequest, result: SolveResult) -> UUID: ...
    async def get(self, run_id: UUID) -> dict[str, Any] | None: ...
