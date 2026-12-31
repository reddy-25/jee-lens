from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

import numpy as np

from app.models.domain import ChunkDraft, ChunkKind, Citation, PageText, ScoredChunk, SearchFilters
from app.repositories.postgres.db import Pool


class PgContentRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def replace_pages(self, document_id: UUID, pages: Sequence[PageText]) -> None:
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute("DELETE FROM pages WHERE document_id = %s", (document_id,))
            async with conn.cursor() as cur:
                await cur.executemany(
                    """
                    INSERT INTO pages (document_id, page_number, page_label, text, char_count, image_s3_key)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (document_id, p.page_number, p.page_label, p.text, len(p.text), p.image_s3_key)
                        for p in pages
                    ],
                )

    async def replace_chunks(
        self, document_id: UUID, chunks: Sequence[ChunkDraft], embeddings: Sequence[list[float]]
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings differ in length")
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            async with conn.cursor() as cur:
                await cur.executemany(
                    """
                    INSERT INTO chunks (document_id, ordinal, kind, section_path, heading, page_start,
                        page_end, page_label_start, page_label_end, content, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            document_id,
                            c.ordinal,
                            c.kind.value,
                            c.section_path,
                            c.heading,
                            c.page_start,
                            c.page_end,
                            c.page_label_start,
                            c.page_label_end,
                            c.content,
                            np.asarray(e, dtype=np.float32),
                        )
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )
        return len(chunks)

    async def page_texts(self, doc_id: str, first: int, last: int) -> dict[int, str]:
        sql = """
            SELECT p.page_number, p.text FROM pages p JOIN documents d ON d.id = p.document_id
            WHERE d.doc_id = %s AND p.page_number BETWEEN %s AND %s ORDER BY p.page_number
        """
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, (doc_id, first, last))).fetchall()
        return {int(r["page_number"]): r["text"] for r in rows}

    async def page_image_key(self, doc_id: str, page_number: int) -> str | None:
        sql = """
            SELECT p.image_s3_key FROM pages p JOIN documents d ON d.id = p.document_id
            WHERE d.doc_id = %s AND p.page_number = %s
        """
        async with self._pool.connection() as conn:
            row = await (await conn.execute(sql, (doc_id, page_number))).fetchone()
        return row["image_s3_key"] if row else None

    async def count_chunks(self) -> int:
        async with self._pool.connection() as conn:
            row = await (await conn.execute("SELECT count(*) AS n FROM chunks")).fetchone()
        return int(row["n"]) if row else 0


def _where(filters: SearchFilters) -> tuple[str, dict[str, Any]]:
    clauses: list[str] = []
    params: dict[str, Any] = {}
    for col, value in (
        ("d.subject", filters.subject),
        ("d.class_level", filters.class_level),
        ("d.chapter_number", filters.chapter_number),
        ("d.exam", filters.exam),
        ("c.kind", filters.kind.value if filters.kind else None),
    ):
        if value is not None:
            key = col.split(".")[1]
            clauses.append(f"{col} = %({key})s")
            params[key] = value
    return (" AND " + " AND ".join(clauses)) if clauses else "", params


class PgChunkSearchRepository:
    def __init__(self, pool: Pool, ef_search: int = 100) -> None:
        self._pool = pool
        self._ef_search = ef_search

    async def dense(self, embedding: list[float], filters: SearchFilters, limit: int) -> list[int]:
        where, params = _where(filters)
        params |= {"q": np.asarray(embedding, dtype=np.float32), "limit": limit}
        sql = f"""
            SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.embedding IS NOT NULL {where}
            ORDER BY c.embedding <=> %(q)s LIMIT %(limit)s
        """
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(f"SET LOCAL hnsw.ef_search = {int(self._ef_search)}")
            # Filtered HNSW scans can stop short of `limit`; iterative scans (pgvector >= 0.8) keep going.
            await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = await (await conn.execute(sql, params)).fetchall()
        return [int(r["id"]) for r in rows]

    async def sparse(self, query: str, filters: SearchFilters, limit: int) -> list[int]:
        where, params = _where(filters)
        params |= {"q": query, "limit": limit}
        # plainto_tsquery ANDs every term, which is too strict for question-style queries; OR them instead
        # and let ts_rank_cd reward chunks that match more terms close together.
        sql = f"""
            WITH q AS (
                SELECT NULLIF(replace(plainto_tsquery('english', %(q)s)::text, '&', '|'), '')::tsquery AS tq
            )
            SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id, q
            WHERE q.tq IS NOT NULL AND c.tsv @@ q.tq {where}
            ORDER BY ts_rank_cd(c.tsv, q.tq, 32) DESC, c.id LIMIT %(limit)s
        """
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return [int(r["id"]) for r in rows]

    async def hydrate(self, chunk_ids: Sequence[int]) -> dict[int, ScoredChunk]:
        if not chunk_ids:
            return {}
        sql = """
            SELECT c.id, c.content, c.kind, c.heading, c.section_path, c.page_start, c.page_end,
                   c.page_label_start, c.page_label_end, d.doc_id, d.book_title, d.class_level, d.subject,
                   d.chapter_number, d.chapter_title, d.source_url
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.id = ANY(%s)
        """
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, (list(chunk_ids),))).fetchall()
        out: dict[int, ScoredChunk] = {}
        for r in rows:
            section = r["section_path"][-1] if r["section_path"] else r["heading"]
            citation = Citation(
                doc_id=r["doc_id"],
                book_title=r["book_title"],
                class_level=r["class_level"],
                subject=r["subject"],
                chapter_number=r["chapter_number"],
                chapter_title=r["chapter_title"],
                section=section,
                page_start=r["page_start"],
                page_end=r["page_end"],
                page_label_start=r["page_label_start"],
                page_label_end=r["page_label_end"],
                source_url=r["source_url"],
            )
            out[int(r["id"])] = ScoredChunk(
                chunk_id=int(r["id"]),
                content=r["content"],
                kind=ChunkKind(r["kind"]),
                heading=r["heading"],
                citation=citation,
            )
        return out
