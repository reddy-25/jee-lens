from __future__ import annotations

from enum import Enum
from typing import Any
from uuid import UUID

from app.models.domain import Document, DocumentStatus
from app.models.manifest import ManifestEntry
from app.repositories.postgres.db import Pool

_COLUMNS = [
    "doc_id",
    "kind",
    "exam",
    "year",
    "session",
    "shift",
    "paper",
    "exam_date",
    "language",
    "subject",
    "class_level",
    "book_title",
    "book_code",
    "part",
    "chapter_number",
    "chapter_title",
    "source_url",
    "s3_key",
    "sha256",
    "size_bytes",
    "page_count",
    "license",
]


class PgDocumentRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def upsert_from_manifest(self, entry: ManifestEntry) -> Document:
        values = entry.model_dump(mode="python")
        params: dict[str, Any] = {}
        for col in _COLUMNS:
            v = values.get(col)
            params[col] = v.value if isinstance(v, Enum) else v
        cols = ", ".join(_COLUMNS)
        placeholders = ", ".join(f"%({c})s" for c in _COLUMNS)
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in _COLUMNS if c != "doc_id")
        sql = f"""
            INSERT INTO documents ({cols}) VALUES ({placeholders})
            ON CONFLICT (doc_id) DO UPDATE SET {updates}, updated_at = now()
            RETURNING *
        """
        async with self._pool.connection() as conn:
            row = await (await conn.execute(sql, params)).fetchone()
        assert row is not None
        return Document.model_validate(row)

    async def get(self, document_id: UUID) -> Document | None:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute("SELECT * FROM documents WHERE id = %s", (document_id,))
            ).fetchone()
        return Document.model_validate(row) if row else None

    async def get_by_doc_id(self, doc_id: str) -> Document | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM documents WHERE doc_id = %s", (doc_id,))
            row = await cur.fetchone()
        return Document.model_validate(row) if row else None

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
    ) -> list[Document]:
        where, params = _filters(
            {
                "exam": exam,
                "subject": subject,
                "class_level": class_level,
                "year": year,
                "kind": kind,
                "status": status.value if status else None,
            }
        )
        sql = f"""
            SELECT * FROM documents {where}
            ORDER BY exam, class_level NULLS LAST, subject, year NULLS LAST, s3_key
            LIMIT %(limit)s OFFSET %(offset)s
        """
        params |= {"limit": limit, "offset": offset}
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return [Document.model_validate(r) for r in rows]

    async def set_status(
        self, document_id: UUID, status: DocumentStatus, error: str | None = None, sha256: str | None = None
    ) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                UPDATE documents
                SET status = %s, error = %s, ingested_sha256 = COALESCE(%s, ingested_sha256),
                    updated_at = now()
                WHERE id = %s
                """,
                (status.value, error, sha256, document_id),
            )


def _filters(values: dict[str, Any], alias: str = "") -> tuple[str, dict[str, Any]]:
    prefix = f"{alias}." if alias else ""
    clauses = [f"{prefix}{k} = %({k})s" for k, v in values.items() if v is not None]
    params = {k: v for k, v in values.items() if v is not None}
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params
