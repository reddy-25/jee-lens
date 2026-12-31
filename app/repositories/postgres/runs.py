from __future__ import annotations

from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from app.models.solve import SolveRequest, SolveResult
from app.repositories.postgres.db import Pool


def _dump(items: list[Any]) -> Jsonb:
    return Jsonb([i.model_dump(mode="json") for i in items])


class PgSolveRunRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def save(self, request: SolveRequest, result: SolveResult) -> UUID:
        sql = """
            INSERT INTO solve_runs (question_id, config, input_kind, problem, answer, verified, stop_reason,
                attempts, verdicts, evidence, explanation, steps, prompt_tokens, completion_tokens, seconds,
                trace_id, error)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """
        params = (
            request.question_id,
            Jsonb(request.config.model_dump(mode="json")),
            "image" if request.images_b64 else "text",
            Jsonb(result.problem.model_dump(mode="json")) if result.problem else None,
            result.answer,
            result.verified,
            result.stop_reason,
            _dump(result.attempts),
            _dump(result.verdicts),
            _dump(result.evidence),
            Jsonb(result.explanation.model_dump(mode="json")) if result.explanation else None,
            _dump(result.steps),
            result.prompt_tokens,
            result.completion_tokens,
            result.seconds,
            result.trace_id,
            result.error,
        )
        async with self._pool.connection() as conn:
            row = await (await conn.execute(sql, params)).fetchone()
        assert row is not None
        return UUID(str(row["id"]))

    async def get(self, run_id: UUID) -> dict[str, Any] | None:
        async with self._pool.connection() as conn:
            row = await (await conn.execute("SELECT * FROM solve_runs WHERE id = %s", (run_id,))).fetchone()
        return dict(row) if row else None


class PgEvalRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def ensure_run(self, name: str, config: dict[str, Any]) -> UUID:
        sql = """
            INSERT INTO eval_runs (name, config) VALUES (%s, %s)
            ON CONFLICT (name) DO UPDATE SET config = eval_runs.config || EXCLUDED.config RETURNING id
        """
        async with self._pool.connection() as conn:
            row = await (await conn.execute(sql, (name, Jsonb(config)))).fetchone()
        assert row is not None
        return UUID(str(row["id"]))

    async def done_items(self, run_id: UUID) -> set[str]:
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute("SELECT item_id FROM eval_results WHERE run_id = %s", (run_id,))
            ).fetchall()
        return {r["item_id"] for r in rows}

    async def add_result(self, run_id: UUID, row: dict[str, Any]) -> None:
        sql = """
            INSERT INTO eval_results (run_id, item_id, question_id, solve_run_id, subject, qtype, predicted,
                gold, verified, marks, max_marks, seconds, tokens, detail)
            VALUES (%(run_id)s, %(item_id)s, %(question_id)s, %(solve_run_id)s, %(subject)s, %(qtype)s,
                %(predicted)s, %(gold)s, %(verified)s, %(marks)s, %(max_marks)s, %(seconds)s, %(tokens)s,
                %(detail)s)
            ON CONFLICT (run_id, item_id) DO NOTHING
        """
        async with self._pool.connection() as conn:
            await conn.execute(sql, {**row, "run_id": run_id, "detail": Jsonb(row.get("detail", {}))})

    async def results(self, run_id: UUID) -> list[dict[str, Any]]:
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute("SELECT * FROM eval_results WHERE run_id = %s ORDER BY item_id", (run_id,))
            ).fetchall()
        return [dict(r) for r in rows]

    async def run_config(self, run_id: UUID) -> dict[str, Any]:
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT config FROM eval_runs WHERE id = %s", (run_id,))
            row = await cur.fetchone()
        return dict(row["config"]) if row and row["config"] else {}

    async def set_summary(self, run_id: UUID, summary: dict[str, Any]) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("UPDATE eval_runs SET summary = %s WHERE id = %s", (Jsonb(summary), run_id))
