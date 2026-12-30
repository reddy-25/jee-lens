from __future__ import annotations

import asyncio

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.controllers.deps import ContainerDep
from app.repositories.postgres.db import ping as db_ping

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(c: ContainerDep) -> JSONResponse:
    db, redis, s3, ollama = await asyncio.gather(
        db_ping(c.pool),
        asyncio.to_thread(c.queue.ping),
        asyncio.to_thread(c.store.ping),
        c.embedder.ping(),
    )
    checks = {"postgres": db, "redis": redis, "s3": s3, "ollama": ollama}
    # Ollama only matters for embedding queries; report it but don't fail readiness on it.
    ok = db and redis and s3
    return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)
