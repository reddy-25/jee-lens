"""VLM reading of JEE (Advanced) papers whose PDF has no usable text layer (scanned) or an old layout."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from typing import Any

import pymupdf

from app.agents import prompts
from app.core.errors import NotFoundError
from app.models.domain import Document
from app.pipeline.papers.jee_advanced import subject_order
from app.pipeline.papers.jeebench import GoldItem, attach_jeebench
from app.pipeline.papers.vision import PageRead, assemble
from app.pipeline.solve.jsontext import json_object
from app.repositories.interfaces import DocumentRepository, QuestionRepository
from app.services.llm import LLM, NO_THINK, Message
from app.services.storage import ObjectStore

log = logging.getLogger(__name__)


def _page_images(pdf: bytes, dpi: int) -> list[bytes]:
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    with doc:
        return [doc[i].get_pixmap(dpi=dpi).tobytes("jpeg", jpg_quality=80) for i in range(doc.page_count)]


class VisionPaperService:
    def __init__(
        self,
        llm: LLM,
        model: str,
        documents: DocumentRepository,
        questions: QuestionRepository,
        store: ObjectStore,
        jeebench: dict[tuple[int, int, str], list[GoldItem]],
        dpi: int = 130,
    ) -> None:
        self._llm = llm
        self._model = model
        self._documents = documents
        self._questions = questions
        self._store = store
        self._jeebench = jeebench
        self._dpi = dpi

    async def read_page(self, image: bytes, page: int) -> tuple[PageRead | None, float, int]:
        """Read one page; None when the VLM's JSON stays invalid after a retry with a larger budget."""
        started = time.perf_counter()
        prefix = '{"subject": "'
        data: dict[str, Any] | None = None
        tokens = 0
        for max_tokens in (3000, 6000):
            res = await self._llm.chat(
                self._model,
                [Message("user", prompts.VISION_PAGE, images=[image])],
                temperature=0.0,
                max_tokens=max_tokens,
                prefill=NO_THINK + prefix,
            )
            tokens += res.completion_tokens
            try:
                data = json.loads(json_object(prefix + res.content))
                break
            except json.JSONDecodeError:
                log.warning("page %s: invalid JSON from the VLM (max_tokens=%s)", page, max_tokens)
        if data is None:
            return None, time.perf_counter() - started, tokens
        read = PageRead(
            page=page,
            subject=str(data.get("subject", "")).lower().replace("mathematics", "maths"),
            sections=[s for s in data.get("sections") or [] if isinstance(s, dict)],
            questions=[q for q in data.get("questions") or [] if isinstance(q, dict)],
        )
        return read, time.perf_counter() - started, tokens

    def _cached(self, key: str) -> PageRead | None:
        try:
            return PageRead(**json.loads(self._store.get_bytes(key)))
        except NotFoundError:
            return None

    async def read_paper(
        self, doc_id: str, pages: range | None = None, store: bool = False
    ) -> dict[str, Any]:
        doc: Document | None = await self._documents.get_by_doc_id(doc_id)
        if doc is None or doc.year is None or doc.paper is None:
            raise NotFoundError(f"paper {doc_id} not found")
        pdf = await asyncio.to_thread(self._store.get_bytes, doc.s3_key)
        images = await asyncio.to_thread(_page_images, pdf, self._dpi)
        reads: list[PageRead] = []
        unreadable: list[int] = []
        seconds: list[float] = []
        tokens = 0
        for i, img in enumerate(images, 1):
            if pages is not None and i not in pages:
                continue
            # Page reads are cached in the object store, so a failure later in the run costs no VLM time.
            key = f"vlm-pages/{doc_id}/{self._model.replace(':', '_')}-{self._dpi}/p{i:03d}.json"
            cached = await asyncio.to_thread(self._cached, key)
            if cached is not None:
                reads.append(cached)
                continue
            read, s, t = await self.read_page(img, i)
            seconds.append(s)
            tokens += t
            if read is None:
                unreadable.append(i)
                continue
            await asyncio.to_thread(
                self._store.put_bytes, key, json.dumps(dataclasses.asdict(read)).encode(), "application/json"
            )
            reads.append(read)
            log.info(
                "vlm page",
                extra={"doc": doc_id, "page": i, "questions": len(read.questions), "s": round(s, 1)},
            )
        records = assemble(reads, subject_order(doc.year))
        matched = attach_jeebench(records, self._jeebench, doc.year, doc.paper)
        if store:
            await self._questions.replace_for_document(doc, records)
        by_subject: dict[str, int] = {}
        for r in records:
            by_subject[r.subject] = by_subject.get(r.subject, 0) + 1
        return {
            "doc_id": doc_id,
            "pages": len(reads) + len(unreadable),
            "pages_unreadable": unreadable,
            "pages_from_cache": len(reads) - (len(seconds) - len(unreadable)),
            "seconds_per_page": round(sum(seconds) / max(1, len(seconds)), 1),
            "completion_tokens": tokens,
            "questions": len(records),
            "by_subject": by_subject,
            "jeebench_matched": matched,
            "jeebench_items": sum(len(self._jeebench.get((doc.year, doc.paper, s), [])) for s in by_subject),
            "records": records,
        }
