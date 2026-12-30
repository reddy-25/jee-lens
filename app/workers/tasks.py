"""RQ job entry points. Each job builds its own container so no state leaks between jobs."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

from app.core.config import get_settings
from app.core.container import Container


async def _ingest(document_id: UUID, job_id: UUID) -> dict[str, Any]:
    container = Container.build(get_settings())
    await container.start()
    try:
        return await container.ingestion.ingest(document_id, job_id)
    finally:
        await container.close()


def ingest_document(document_id: str, job_id: str) -> dict[str, Any]:
    return asyncio.run(_ingest(UUID(document_id), UUID(job_id)))
