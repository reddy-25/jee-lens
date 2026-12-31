from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.controllers import catalog, health, ingestion, search, solve
from app.core.config import Settings, get_settings
from app.core.container import Container
from app.core.errors import DependencyError, JeeLensError, NotFoundError, ValidationError
from app.core.logging import configure_logging
from app.core.telemetry import configure_tracing, instrument_app

log = logging.getLogger(__name__)
UI_DIR = Path(__file__).resolve().parent / "ui"


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    configure_tracing(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        c = container or Container.build(settings)
        await c.start()
        app.state.container = c
        try:
            yield
        finally:
            await c.close()

    app = FastAPI(title="JEE Lens", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(JeeLensError)
    async def domain_error(_: Request, exc: JeeLensError) -> JSONResponse:
        status = 500
        if isinstance(exc, NotFoundError):
            status = 404
        elif isinstance(exc, ValidationError):
            status = 422
        elif isinstance(exc, DependencyError):
            status = 503
        if status >= 500:
            log.error("request failed", extra={"error": str(exc), "type": type(exc).__name__})
        return JSONResponse({"error": type(exc).__name__, "detail": str(exc)}, status_code=status)

    for router in (health.router, search.router, catalog.router, ingestion.router, solve.router):
        app.include_router(router)
    # The demo UI: a single static page (Preact + htm + KaTeX from a CDN, no build step).
    app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/ui/")

    instrument_app(app)
    return app
