"""Citation validity: re-run the explainer + cite_check on stored solve runs (no re-solving).

A citation is valid when its quoted phrase is found (rapidfuzz partial ratio >= threshold) on the page
range of the excerpt it cites. Reported: validity rate, citations per explanation, explanations with at
least one valid citation.
"""

from __future__ import annotations

import statistics
import time
from typing import Any

from psycopg.types.json import Jsonb

from app.agents.explainer import ExplainerAgent
from app.models.solve import (
    Attempt,
    Evidence,
    Explanation,
    ReadProblem,
    SolveConfig,
    SolveRequest,
    SolveState,
)
from app.repositories.postgres.db import Pool


async def stored_runs(pool: Pool, limit: int) -> list[dict[str, Any]]:
    sql = """
        SELECT id, problem, answer, attempts, evidence FROM solve_runs
        WHERE problem IS NOT NULL AND answer IS NOT NULL AND jsonb_array_length(evidence) > 0
        ORDER BY created_at DESC LIMIT %s
    """
    async with pool.connection() as conn:
        rows = await (await conn.execute(sql, (limit,))).fetchall()
    return [dict(r) for r in rows]


async def save_explanation(pool: Pool, run_id: Any, explanation: Explanation) -> None:
    """Fill in the explanation of a run that was solved with the explainer off (evals)."""
    sql = "UPDATE solve_runs SET explanation = %s WHERE id = %s AND explanation IS NULL"
    async with pool.connection() as conn:
        await conn.execute(sql, (Jsonb(explanation.model_dump(mode="json")), run_id))


async def run(
    explainer: ExplainerAgent, rows: list[dict[str, Any]], pool: Pool | None = None
) -> dict[str, Any]:
    """Explain each stored run and check its citations; with a pool, store explanations runs lack."""
    per_run: list[dict[str, Any]] = []
    for row in rows:
        problem = ReadProblem.model_validate(row["problem"])
        state = SolveState(
            request=SolveRequest(text=problem.text, config=SolveConfig(explain=True)),
            deadline=time.time() + 600,
            token_budget=10**9,
            max_resolves=0,
            problem=problem,
            evidence=[Evidence.model_validate(e) for e in row["evidence"]],
            attempts=[Attempt.model_validate(a) for a in row["attempts"]],
            final_answer=row["answer"],
        )
        started = time.perf_counter()
        update = await explainer.run(state)
        exp = update["explanation"]
        if pool is not None:
            await save_explanation(pool, row["id"], exp)
        per_run.append(
            {
                "run_id": str(row["id"]),
                "citations": len(exp.citations),
                "valid": sum(c.valid for c in exp.citations),
                "bad_ref": sum(c.citation is None for c in exp.citations),
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
    total = sum(r["citations"] for r in per_run)
    valid = sum(r["valid"] for r in per_run)
    return {
        "explanations": len(per_run),
        "citations": total,
        "valid": valid,
        "validity_rate": round(valid / total, 3) if total else None,
        "citations_per_explanation": round(total / len(per_run), 2) if per_run else None,
        "explanations_with_a_valid_citation": sum(r["valid"] > 0 for r in per_run),
        "citations_to_missing_excerpt": sum(r["bad_ref"] for r in per_run),
        "seconds_p50": round(statistics.median(r["seconds"] for r in per_run), 1) if per_run else None,
        "runs": per_run,
    }
