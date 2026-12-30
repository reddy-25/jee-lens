"""Self-supervised retrieval check: NCERT end-of-chapter exercises as queries.

Each exercise question should retrieve explanatory text from its own chapter. Exercise chunks themselves
are excluded from the results so the query cannot simply find itself. Reports chapter recall@k and MRR
for dense, sparse and hybrid search, plus latency.
"""

from __future__ import annotations

import random
import re
import statistics
import time
from dataclasses import dataclass

from app.models.domain import ChunkKind, SearchFilters
from app.repositories.postgres.db import Pool
from app.services.search_service import SearchService

_ITEM = re.compile(r"(?:^|\s)(\d{1,2})\.(\d{1,2})\s+(?=[A-Z(])")


@dataclass(frozen=True)
class Query:
    doc_id: str
    subject: str
    text: str


async def load_queries(pool: Pool, per_chapter: int, seed: int = 7) -> list[Query]:
    sql = """
        SELECT d.doc_id, d.subject, d.chapter_number, c.content
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE c.kind = 'exercise' ORDER BY d.doc_id, c.ordinal
    """
    async with pool.connection() as conn:
        rows = await (await conn.execute(sql)).fetchall()
    by_doc: dict[str, list[Query]] = {}
    for r in rows:
        text = r["content"]
        marks = list(_ITEM.finditer(text))
        for i, m in enumerate(marks):
            if int(m.group(1)) != r["chapter_number"]:
                continue
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            item = " ".join(text[m.end() : end].split())
            if 60 <= len(item) <= 600:
                by_doc.setdefault(r["doc_id"], []).append(Query(r["doc_id"], r["subject"], item))
    rng = random.Random(seed)
    out: list[Query] = []
    for items in by_doc.values():
        out.extend(rng.sample(items, min(per_chapter, len(items))))
    return out


async def run(
    search: SearchService, queries: list[Query], ks: tuple[int, ...] = (1, 5, 10)
) -> dict[str, object]:
    report: dict[str, object] = {"queries": len(queries), "chapters": len({q.doc_id for q in queries})}
    for mode in ("sparse", "dense", "hybrid"):
        hits = {k: 0 for k in ks}
        rr: list[float] = []
        latencies: list[float] = []
        for q in queries:
            started = time.perf_counter()
            res = await search.search(
                q.text, SearchFilters(subject=q.subject), top_k=50, mode=mode, rerank=False
            )
            latencies.append((time.perf_counter() - started) * 1000)
            ranked = [r.citation.doc_id for r in res.results if r.kind is not ChunkKind.EXERCISE]
            rank = next((i + 1 for i, d in enumerate(ranked) if d == q.doc_id), None)
            rr.append(1 / rank if rank else 0.0)
            for k in ks:
                hits[k] += int(rank is not None and rank <= k)
        report[mode] = {
            **{f"recall@{k}": round(hits[k] / len(queries), 3) for k in ks},
            "mrr": round(statistics.mean(rr), 3),
            "p50_ms": round(statistics.median(latencies), 1),
            "p95_ms": round(statistics.quantiles(latencies, n=20)[18], 1),
        }
    return report
