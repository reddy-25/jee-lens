from __future__ import annotations

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

type Pool = AsyncConnectionPool[AsyncConnection[DictRow]]


async def _configure(conn: AsyncConnection[DictRow]) -> None:
    await register_vector_async(conn)


def make_pool(dsn: str, min_size: int = 1, max_size: int = 10) -> Pool:
    return AsyncConnectionPool(
        dsn,
        min_size=min_size,
        max_size=max_size,
        connection_class=AsyncConnection[DictRow],
        kwargs={"row_factory": dict_row},
        configure=_configure,
        open=False,
        timeout=10,
    )


async def ping(pool: Pool) -> bool:
    try:
        async with pool.connection() as conn:
            await conn.execute("SELECT 1")
        return True
    except Exception:
        return False
