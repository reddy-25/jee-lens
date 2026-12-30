from __future__ import annotations

from uuid import UUID

from redis import Redis
from rq import Queue, Retry

from app.models.domain import DocumentStatus
from app.repositories.interfaces import DocumentRepository, JobRepository


class IngestionQueue:
    """Enqueues ingestion jobs on Redis (RQ) and records them in Postgres."""

    def __init__(
        self,
        redis: Redis,  # type: ignore[type-arg]
        documents: DocumentRepository,
        jobs: JobRepository,
        name: str,
        timeout_s: int,
    ) -> None:
        self._queue = Queue(name, connection=redis, default_timeout=timeout_s)
        self._documents = documents
        self._jobs = jobs

    async def enqueue(self, document_id: UUID) -> UUID:
        job_id = await self._jobs.create(document_id, None)
        self._queue.enqueue(
            "app.workers.tasks.ingest_document",
            str(document_id),
            str(job_id),
            job_id=str(job_id),
            retry=Retry(max=2, interval=[30, 120]),
            failure_ttl=7 * 24 * 3600,
        )
        await self._documents.set_status(document_id, DocumentStatus.QUEUED)
        return job_id

    def depth(self) -> int:
        return self._queue.count

    def ping(self) -> bool:
        try:
            return bool(self._queue.connection.ping())
        except Exception:
            return False
