from __future__ import annotations

from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from app.repositories.postgres.db import Pool


class PgJobRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def create(self, document_id: UUID, queue_job_id: str | None) -> UUID:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    "INSERT INTO ingestion_jobs (document_id, queue_job_id) VALUES (%s, %s) RETURNING id",
                    (document_id, queue_job_id),
                )
            ).fetchone()
        assert row is not None
        return UUID(str(row["id"]))

    async def start(self, job_id: UUID) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE ingestion_jobs SET status = 'running', started_at = now() WHERE id = %s", (job_id,)
            )

    async def finish(self, job_id: UUID, stats: dict[str, Any]) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                """UPDATE ingestion_jobs SET status = 'succeeded', stats = %s, finished_at = now()
                   WHERE id = %s""",
                (Jsonb(stats), job_id),
            )

    async def fail(self, job_id: UUID, error: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                """UPDATE ingestion_jobs SET status = 'failed', error = %s, finished_at = now()
                   WHERE id = %s""",
                (error[:4000], job_id),
            )

    async def latest_for(self, document_id: UUID) -> dict[str, Any] | None:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    """SELECT id, status, stats, error, created_at, started_at, finished_at
                       FROM ingestion_jobs WHERE document_id = %s ORDER BY created_at DESC LIMIT 1""",
                    (document_id,),
                )
            ).fetchone()
        return dict(row) if row else None
