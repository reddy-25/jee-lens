"""Corpus manifest schema: one entry per stored document (a chapter PDF, a paper, an answer key)."""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Exam(StrEnum):
    NCERT = "ncert"
    JEE_MAIN = "jee_main"
    JEE_ADVANCED = "jee_advanced"
    JEEBENCH = "jeebench"


class Subject(StrEnum):
    PHYSICS = "physics"
    CHEMISTRY = "chemistry"
    MATHS = "maths"
    MIXED = "mixed"


class DocKind(StrEnum):
    TEXTBOOK_CHAPTER = "textbook_chapter"
    TEXTBOOK_FRONTMATTER = "textbook_frontmatter"
    TEXTBOOK_APPENDIX = "textbook_appendix"
    TEXTBOOK_ANSWERS = "textbook_answers"
    QUESTION_PAPER = "question_paper"
    ANSWER_KEY = "answer_key"
    DATASET = "dataset"


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_KEY = re.compile(r"^[a-z0-9][a-z0-9/_.-]*$")


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    doc_id: str = Field(description="Stable id, e.g. ncert-11-physics-p1-ch04")
    kind: DocKind
    exam: Exam
    year: int | None = Field(default=None, ge=1990, le=2100)
    session: int | None = Field(default=None, ge=1, le=2)
    shift: int | None = Field(default=None, ge=1, le=3)
    paper: int | None = Field(default=None, ge=1, le=2)
    exam_date: date | None = None
    language: str = "en"
    subject: Subject | None = None
    class_level: int | None = Field(default=None, ge=11, le=12)
    book_title: str | None = None
    book_code: str | None = None
    part: int | None = Field(default=None, ge=1, le=2)
    chapter_number: int | None = Field(default=None, ge=1, le=40)
    chapter_title: str | None = None
    source_url: str
    source_member: str | None = Field(default=None, description="Path inside a source archive")
    s3_key: str
    sha256: str
    size_bytes: int = Field(gt=0)
    page_count: int | None = Field(default=None, ge=1)
    content_type: str = "application/pdf"
    license: str
    retrieved_at: date

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not _SHA256.match(self.sha256):
            raise ValueError("sha256 must be 64 lowercase hex chars")
        if not _KEY.match(self.s3_key) or ".." in self.s3_key:
            raise ValueError(f"bad s3_key {self.s3_key!r}")
        if self.exam is Exam.NCERT:
            if self.class_level is None or self.subject is None or self.book_title is None:
                raise ValueError("ncert entries need class_level, subject and book_title")
            if self.kind is DocKind.TEXTBOOK_CHAPTER and self.chapter_number is None:
                raise ValueError("textbook chapters need chapter_number")
        if self.exam in (Exam.JEE_MAIN, Exam.JEE_ADVANCED) and self.year is None:
            raise ValueError("exam entries need a year")
        if self.exam is Exam.JEE_ADVANCED and self.kind is DocKind.QUESTION_PAPER and self.paper is None:
            raise ValueError("jee_advanced papers need paper 1 or 2")
        if (
            self.exam is Exam.JEE_MAIN
            and self.kind is DocKind.QUESTION_PAPER
            and (self.session is None or self.shift is None or self.exam_date is None)
        ):
            raise ValueError("jee_main papers need session, shift and exam_date")
        return self


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    generated_at: date
    documents: list[ManifestEntry]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        ids = [d.doc_id for d in self.documents]
        keys = [d.s3_key for d in self.documents]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate doc_id in manifest")
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate s3_key in manifest")
        return self
