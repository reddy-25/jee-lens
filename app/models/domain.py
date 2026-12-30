from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentStatus(StrEnum):
    REGISTERED = "registered"
    QUEUED = "queued"
    PROCESSING = "processing"
    INGESTED = "ingested"
    FAILED = "failed"


class Document(BaseModel):
    id: UUID
    doc_id: str
    kind: str
    exam: str
    year: int | None = None
    session: int | None = None
    shift: int | None = None
    paper: int | None = None
    exam_date: date | None = None
    language: str = "en"
    subject: str | None = None
    class_level: int | None = None
    book_title: str | None = None
    book_code: str | None = None
    part: int | None = None
    chapter_number: int | None = None
    chapter_title: str | None = None
    source_url: str
    s3_key: str
    sha256: str
    size_bytes: int
    page_count: int | None = None
    license: str
    status: DocumentStatus
    error: str | None = None
    ingested_sha256: str | None = None
    updated_at: datetime | None = None


class PageText(BaseModel):
    page_number: int = Field(ge=1, description="1-based page index in the PDF")
    page_label: str | None = Field(default=None, description="Printed page number, if detected")
    text: str
    image_s3_key: str | None = None


class ChunkKind(StrEnum):
    TEXT = "text"
    WORKED_EXAMPLE = "worked_example"
    EXERCISE = "exercise"
    SUMMARY = "summary"


class ChunkDraft(BaseModel):
    ordinal: int
    kind: ChunkKind
    section_path: list[str]
    heading: str | None
    page_start: int
    page_end: int
    page_label_start: str | None = None
    page_label_end: str | None = None
    content: str


class QuestionType(StrEnum):
    SINGLE = "single_correct"
    MULTI = "multi_correct"
    NUMERICAL = "numerical"
    INTEGER = "integer"
    MATRIX_MATCH = "matrix_match"


class QuestionRecord(BaseModel):
    number: int
    subject: str
    section: str | None = None
    qtype: QuestionType
    marks_correct: float
    marks_wrong: float
    partial_marking: bool = False
    text: str = ""
    options: list[dict[str, str]] = Field(default_factory=list)
    answer: Any | None = None
    answer_source: str | None = None
    external_id: str | None = None
    page_numbers: list[int] = Field(default_factory=list)
    image_s3_keys: list[str] = Field(default_factory=list)
    needs_vision: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class Question(QuestionRecord):
    id: UUID
    document_id: UUID
    exam: str
    year: int
    paper: int | None = None
    session: int | None = None
    shift: int | None = None
    exam_date: date | None = None


class Citation(BaseModel):
    doc_id: str
    book_title: str | None
    class_level: int | None
    subject: str | None
    chapter_number: int | None
    chapter_title: str | None
    section: str | None
    page_start: int
    page_end: int
    page_label_start: str | None
    page_label_end: str | None
    source_url: str

    def label(self) -> str:
        book = f"NCERT Class {self.class_level} {self.book_title}" if self.class_level else self.doc_id
        page = self.page_label_start or str(self.page_start)
        chapter = f", Ch {self.chapter_number} {self.chapter_title or ''}".rstrip()
        return f"{book}{chapter}, p. {page}"


class SearchFilters(BaseModel):
    subject: str | None = None
    class_level: int | None = Field(default=None, ge=11, le=12)
    chapter_number: int | None = None
    exam: str | None = None
    kind: ChunkKind | None = None


class ScoredChunk(BaseModel):
    chunk_id: int
    content: str
    kind: ChunkKind
    heading: str | None
    citation: Citation
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    took_ms: float
    reranked: bool
    results: list[ScoredChunk]
