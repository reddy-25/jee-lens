from __future__ import annotations

import builtins
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from app.models.domain import Document, Question, QuestionRecord
from app.repositories.postgres.db import Pool


class PgQuestionRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def replace_for_document(self, document: Document, records: Sequence[QuestionRecord]) -> int:
        if document.year is None:
            raise ValueError("question papers need a year")
        rows = [
            (
                document.id,
                document.exam,
                document.year,
                document.paper,
                document.session,
                document.shift,
                document.exam_date,
                r.number,
                r.external_id,
                r.subject,
                r.section,
                r.qtype.value,
                r.marks_correct,
                r.marks_wrong,
                r.partial_marking,
                r.text,
                Jsonb(r.options),
                Jsonb(r.answer) if r.answer is not None else None,
                r.answer_source,
                r.page_numbers,
                r.image_s3_keys,
                r.needs_vision,
                Jsonb(r.metadata),
            )
            for r in records
        ]
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute("DELETE FROM questions WHERE document_id = %s", (document.id,))
            async with conn.cursor() as cur:
                await cur.executemany(
                    """
                    INSERT INTO questions (document_id, exam, year, paper, session, shift, exam_date, number,
                        external_id, subject, section, qtype, marks_correct, marks_wrong, partial_marking,
                        text, options, answer, answer_source, page_numbers, image_s3_keys, needs_vision,
                        metadata)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s)
                    """,
                    rows,
                )
        return len(rows)

    async def list(
        self,
        *,
        exam: str | None = None,
        year: int | None = None,
        paper: int | None = None,
        session: int | None = None,
        subject: str | None = None,
        qtype: str | None = None,
        has_answer: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Question]:
        clauses: list[str] = []
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        for col, value in (
            ("exam", exam),
            ("year", year),
            ("paper", paper),
            ("session", session),
            ("subject", subject),
            ("qtype", qtype),
        ):
            if value is not None:
                clauses.append(f"{col} = %({col})s")
                params[col] = value
        if has_answer is not None:
            clauses.append("answer IS NOT NULL" if has_answer else "answer IS NULL")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT * FROM questions {where}
            ORDER BY exam, year, exam_date NULLS FIRST, paper, shift, subject, number
            LIMIT %(limit)s OFFSET %(offset)s
        """
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return [_to_question(r) for r in rows]

    async def get(self, question_id: UUID) -> Question | None:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute("SELECT * FROM questions WHERE id = %s", (question_id,))
            ).fetchone()
        return _to_question(row) if row else None

    async def search_text(
        self, query: str, limit: int = 5, subject: str | None = None
    ) -> builtins.list[Question]:
        """Full-text search over parsed question text (OR of terms, ranked by ts_rank_cd)."""
        sql = """
            WITH q AS (
                SELECT NULLIF(replace(plainto_tsquery('english', %(q)s)::text, '&', '|'), '')::tsquery AS tq
            )
            SELECT questions.* FROM questions, q
            WHERE q.tq IS NOT NULL AND length(text) > 40
              AND to_tsvector('english', text) @@ q.tq
              AND (%(subject)s::text IS NULL OR subject = %(subject)s)
            ORDER BY ts_rank_cd(to_tsvector('english', text), q.tq, 32) DESC LIMIT %(limit)s
        """
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(sql, {"q": query, "limit": limit, "subject": subject})
            ).fetchall()
        return [_to_question(r) for r in rows]

    async def merge_metadata(self, question_id: UUID, patch: dict[str, Any]) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE questions SET metadata = metadata || %s WHERE id = %s", (Jsonb(patch), question_id)
            )

    async def stats(self) -> builtins.list[dict[str, Any]]:
        sql = """
            SELECT exam, year, count(*) AS questions, count(answer) AS with_answer,
                   count(*) FILTER (WHERE needs_vision) AS needs_vision
            FROM questions GROUP BY exam, year ORDER BY exam, year
        """
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql)).fetchall()
        return [dict(r) for r in rows]


def _to_question(row: dict[str, Any]) -> Question:
    data = dict(row)
    data["marks_correct"] = float(data["marks_correct"])
    data["marks_wrong"] = float(data["marks_wrong"])
    return Question.model_validate(data)
