from __future__ import annotations

import asyncio
import logging
import time
from functools import cached_property
from typing import Any
from uuid import UUID

from app.core.errors import JeeLensError, NotFoundError
from app.core.telemetry import tracer
from app.models.domain import Document, DocumentStatus, PageText, QuestionRecord
from app.models.manifest import DocKind, Manifest
from app.pipeline.ingestion.chunker import NcertChunker
from app.pipeline.ingestion.pdf_extract import ExtractedPage, extract_pages
from app.pipeline.papers.jee_advanced import PaperPage, parse_jee_advanced, subject_order
from app.pipeline.papers.jee_main import attach_answers, parse_answer_key, parse_jee_main
from app.pipeline.papers.jeebench import GoldItem, attach_jeebench, load_jeebench
from app.repositories.interfaces import (
    ContentRepository,
    DocumentRepository,
    JobRepository,
    QuestionRepository,
)
from app.services.embeddings import Embedder
from app.services.storage import ObjectStore

log = logging.getLogger(__name__)
_tracer = tracer(__name__)

INDEXED_KINDS = {DocKind.TEXTBOOK_CHAPTER.value}
PAPER_KINDS = {DocKind.QUESTION_PAPER.value}


class IngestionService:
    """Turns one stored document into pages, chunks + embeddings, or per-question records."""

    def __init__(
        self,
        documents: DocumentRepository,
        content: ContentRepository,
        questions: QuestionRepository,
        jobs: JobRepository,
        store: ObjectStore,
        embedder: Embedder,
        chunker: NcertChunker,
        render_dpi: int | None,
    ) -> None:
        self._documents = documents
        self._content = content
        self._questions = questions
        self._jobs = jobs
        self._store = store
        self._embedder = embedder
        self._chunker = chunker
        self._render_dpi = render_dpi

    async def register_manifest(self, manifest: Manifest) -> int:
        for entry in manifest.documents:
            await self._documents.upsert_from_manifest(entry)
        return len(manifest.documents)

    @cached_property
    def _jeebench(self) -> dict[tuple[int, int, str], list[GoldItem]]:
        try:
            return load_jeebench(self._store.get_bytes("jeebench/data.zip"))
        except NotFoundError:
            log.warning("jeebench dataset not in object store; JEE Advanced answers left empty")
            return {}

    async def ingest(self, document_id: UUID, job_id: UUID | None = None) -> dict[str, Any]:
        doc = await self._documents.get(document_id)
        if doc is None:
            raise NotFoundError(f"document {document_id} not found")
        if job_id:
            await self._jobs.start(job_id)
        await self._documents.set_status(doc.id, DocumentStatus.PROCESSING)
        started = time.perf_counter()
        try:
            with _tracer.start_as_current_span("ingest") as span:
                span.set_attribute("doc.id", doc.doc_id)
                stats = await self._ingest(doc)
        except Exception as exc:
            await self._documents.set_status(doc.id, DocumentStatus.FAILED, error=str(exc)[:2000])
            if job_id:
                await self._jobs.fail(job_id, repr(exc))
            raise
        stats["seconds"] = round(time.perf_counter() - started, 2)
        await self._documents.set_status(doc.id, DocumentStatus.INGESTED, sha256=doc.sha256)
        if job_id:
            await self._jobs.finish(job_id, stats)
        log.info("ingested", extra={"doc_id": doc.doc_id, **stats})
        return stats

    async def _ingest(self, doc: Document) -> dict[str, Any]:
        if doc.kind not in INDEXED_KINDS | PAPER_KINDS:
            return {"skipped": f"kind {doc.kind} is stored but not indexed"}
        data = await asyncio.to_thread(self._store.get_bytes, doc.s3_key)
        is_paper = doc.kind in PAPER_KINDS
        extracted = await asyncio.to_thread(
            lambda: list(extract_pages(data, render_dpi=self._render_dpi, sort=is_paper))
        )
        pages = await asyncio.to_thread(self._store_page_images, doc, extracted)
        await self._content.replace_pages(doc.id, pages)
        stats: dict[str, Any] = {
            "pages": len(pages),
            "unreadable_pages": sum(1 for p in extracted if p.error),
        }
        if is_paper:
            stats |= await self._ingest_paper(doc, extracted, pages)
        else:
            stats |= await self._ingest_chapter(doc, pages)
        return stats

    def _store_page_images(self, doc: Document, extracted: list[ExtractedPage]) -> list[PageText]:
        pages = []
        for p in extracted:
            key = None
            if p.jpeg:
                key = f"pages/{doc.doc_id}/p-{p.page_number:04d}.jpg"
                self._store.put_bytes(key, p.jpeg, "image/jpeg")
            pages.append(
                PageText(page_number=p.page_number, page_label=p.label, text=p.text, image_s3_key=key)
            )
        return pages

    async def _ingest_chapter(self, doc: Document, pages: list[PageText]) -> dict[str, Any]:
        drop = {h for h in (doc.subject, doc.chapter_title, "Physics", "Chemistry", "Mathematics") if h}
        chunks = self._chunker.chunk(pages, chapter_number=doc.chapter_number, drop_headers=drop)
        started = time.perf_counter()
        vectors = await self._embedder.embed_documents(
            [f"{c.heading or doc.chapter_title or ''}\n{c.content}" for c in chunks]
        )
        embed_s = time.perf_counter() - started
        await self._content.replace_chunks(doc.id, chunks, vectors)
        kinds: dict[str, int] = {}
        for c in chunks:
            kinds[c.kind.value] = kinds.get(c.kind.value, 0) + 1
        return {"chunks": len(chunks), "chunk_kinds": kinds, "embed_seconds": round(embed_s, 2)}

    async def _ingest_paper(
        self, doc: Document, extracted: list[ExtractedPage], pages: list[PageText]
    ) -> dict[str, Any]:
        image_keys = {p.page_number: p.image_s3_key for p in pages if p.image_s3_key}
        records: list[QuestionRecord]
        if doc.exam == "jee_advanced":
            records = parse_jee_advanced(
                [PaperPage(p.page_number, p.text, p.raw_text) for p in extracted if not p.error],
                subject_order(doc.year or 2022),
            )
            answered = 0
            if doc.year and doc.paper:
                answered = attach_jeebench(records, self._jeebench, doc.year, doc.paper)
        elif doc.exam == "jee_main":
            records = parse_jee_main([(p.page_number, p.raw_text) for p in extracted if not p.error])
            answered = await self._attach_main_key(doc, records)
        else:
            raise JeeLensError(f"no paper parser for exam {doc.exam}")
        for r in records:
            r.image_s3_keys = [image_keys[n] for n in r.page_numbers if n in image_keys]
        count = await self._questions.replace_for_document(doc, records)
        return {"questions": count, "answered": answered}

    async def _attach_main_key(self, doc: Document, records: list[QuestionRecord]) -> int:
        keys = await self._documents.list(exam="jee_main", kind=DocKind.ANSWER_KEY.value, year=doc.year)
        key_doc = next((k for k in keys if k.session == doc.session), None)
        if key_doc is None:
            return 0
        data = await asyncio.to_thread(self._store.get_bytes, key_doc.s3_key)
        text = "\n".join(p.raw_text for p in extract_pages(data))
        return attach_answers(records, parse_answer_key(text), source="nta_final_key")
