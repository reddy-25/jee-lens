from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import Response, StreamingResponse

from app.controllers.deps import ContainerDep
from app.core.errors import NotFoundError, ValidationError
from app.models.solve import SolveConfig, SolveRequest, SolveResult

router = APIRouter(tags=["solve"])
MAX_IMAGE_BYTES = 8 * 1024 * 1024


@router.post("/solve", response_model=SolveResult)
async def solve(c: ContainerDep, body: SolveRequest) -> SolveResult:
    _validate(body)
    return await c.solver.solve(body)


@router.post("/solve/upload", response_model=SolveResult)
async def solve_upload(
    c: ContainerDep,
    image: Annotated[UploadFile, File()],
    text: Annotated[str | None, Form()] = None,
    explain: Annotated[bool, Form()] = True,
) -> SolveResult:
    data = await image.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValidationError("image larger than 8 MB")
    req = SolveRequest(
        text=text, images_b64=[base64.b64encode(data).decode()], config=SolveConfig(explain=explain)
    )
    return await c.solver.solve(req)


@router.post("/solve/stream")
async def solve_stream(c: ContainerDep, body: SolveRequest) -> StreamingResponse:
    """Server-sent events: one `step` event per finished agent, then a `result` event."""
    _validate(body)

    async def events() -> AsyncIterator[str]:
        async for event in c.solver.stream(body):
            if "result" in event:
                yield _sse("result", event["result"].model_dump(mode="json"))
            else:
                yield _sse("step", {"node": event["node"], **_jsonable(event["update"])})

    return StreamingResponse(events(), media_type="text/event-stream")


@router.get("/solve/runs/{run_id}")
async def get_run(c: ContainerDep, run_id: UUID) -> dict[str, Any]:
    run = await c.solver_runs.get(run_id)
    if run is None:
        raise NotFoundError(f"solve run {run_id} not found")
    return {k: (str(v) if isinstance(v, UUID) else v) for k, v in run.items()}


@router.get("/pages/{doc_id}/{page_number}/image")
async def page_image(c: ContainerDep, doc_id: str, page_number: int) -> Response:
    key = await c.content.page_image_key(doc_id, page_number)
    if not key:
        raise NotFoundError(f"no image for {doc_id} page {page_number}")
    return Response(
        c.store.get_bytes(key), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"}
    )


def _validate(body: SolveRequest) -> None:
    if not (body.text and body.text.strip()) and not body.images_b64:
        raise ValidationError("give the question as text or as an image")


def _jsonable(update: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in update.items():
        if hasattr(value, "model_dump"):
            out[key] = value.model_dump(mode="json")
        elif isinstance(value, list):
            out[key] = [v.model_dump(mode="json") if hasattr(v, "model_dump") else v for v in value]
        else:
            out[key] = value
    return out


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"
