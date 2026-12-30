from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.controllers.deps import ContainerDep
from app.core.errors import NotFoundError
from app.corpus.fetch import load_manifest
from app.services.ingestion_service import INDEXED_KINDS, PAPER_KINDS

router = APIRouter(prefix="/ingestion", tags=["ingestion"])


@router.post("/register")
async def register(c: ContainerDep) -> dict[str, int]:
    """Load corpus/manifest.json into the documents table (idempotent)."""
    manifest = load_manifest(c.settings.corpus_dir / "manifest.json")
    if manifest is None:
        raise NotFoundError("corpus/manifest.json not found; run the corpus fetcher first")
    return {"registered": await c.ingestion.register_manifest(manifest)}


@router.post("/documents/{doc_id}", status_code=202)
async def enqueue_document(c: ContainerDep, doc_id: str) -> dict[str, str]:
    doc, _ = await c.catalog.get_document(doc_id)
    job_id = await c.queue.enqueue(doc.id)
    return {"doc_id": doc_id, "job_id": str(job_id)}


@router.post("/pending", status_code=202)
async def enqueue_pending(
    c: ContainerDep,
    kinds: Annotated[list[str] | None, Query()] = None,
    force: bool = False,
) -> dict[str, Any]:
    wanted = set(kinds) if kinds else INDEXED_KINDS | PAPER_KINDS
    docs = await c.catalog.pending_documents(wanted, force)
    for d in docs:
        await c.queue.enqueue(d.id)
    return {"enqueued": len(docs), "queue_depth": c.queue.depth()}
