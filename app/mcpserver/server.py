"""JEE Lens MCP server (stdio or streamable HTTP).

Exposes the solver tools (SymPy, pint, CODATA, RDKit), corpus tools (NCERT search, past papers) and the
whole solve pipeline as `solve_question`, plus `select_tools`, which ranks this server's tools for a task
by embedding similarity so a client can send only the relevant schemas to its model.

    jee-lens mcp                     # stdio, e.g. for Claude Desktop / any MCP client
    jee-lens mcp --http --port 8402  # streamable HTTP
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import mcp_types as types
from mcp.server.lowlevel.server import Server

from app.core.config import Settings
from app.core.container import Container
from app.models.domain import QuestionType
from app.models.solve import SolveConfig, SolveRequest
from app.tools.base import Tool, ToolRegistry

log = logging.getLogger(__name__)


def solve_tool(container: Container) -> Tool:
    async def run(
        question: str,
        subject: str | None = None,
        qtype: str | None = None,
        image_b64: str | None = None,
        explain: bool = True,
    ) -> dict[str, Any]:
        req = SolveRequest(
            text=question or None,
            images_b64=[image_b64] if image_b64 else [],
            subject=subject,
            qtype=QuestionType(qtype) if qtype else None,
            config=SolveConfig(explain=explain),
        )
        res = await container.solver.solve(req)
        return {
            "answer": res.answer,
            "verified": res.verified,
            "stop_reason": res.stop_reason,
            "explanation": res.explanation.text if res.explanation else None,
            "citations": [
                {"label": c.citation.label(), "quote": c.quote}
                for c in (res.explanation.citations if res.explanation else [])
                if c.valid and c.citation
            ],
            "run_id": str(res.run_id) if res.run_id else None,
            "seconds": res.seconds,
        }

    return Tool(
        name="solve_question",
        description=(
            "Solve a JEE / class 11-12 physics, chemistry or maths question end to end: read it (text or a photo "
            "as base64), retrieve NCERT material, solve with a subject specialist and tools, verify independently "
            "and explain with citations checked against the NCERT page. Slow (one to several minutes)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "question text with options, if any"},
                "subject": {"type": "string", "enum": ["maths", "physics", "chemistry"]},
                "qtype": {"type": "string", "enum": [q.value for q in QuestionType]},
                "image_b64": {
                    "type": "string",
                    "description": "optional photo of the question, base64 JPEG/PNG",
                },
                "explain": {"type": "boolean"},
            },
            "required": ["question"],
        },
        handler=run,
        tags=("solve",),
    )


def select_tools_tool(registry: ToolRegistry) -> Tool:
    async def run(task: str, k: int = 3) -> dict[str, Any]:
        ranked = await registry.rank(task)
        return {
            "tools": [{"name": t.name, "score": round(s, 4)} for t, s in ranked[: max(1, min(int(k), 10))]]
        }

    return Tool(
        name="select_tools",
        description=(
            "Rank this server's tools for a task description by embedding similarity and return the top k names, "
            "so a client can load only those tool schemas into its model's context."
        ),
        parameters={
            "type": "object",
            "properties": {"task": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 10}},
            "required": ["task"],
        },
        handler=run,
        tags=("meta",),
    )


def build_registry(container: Container) -> ToolRegistry:
    """Every server tool; selection ranks them all (select_tools itself is excluded from ranking)."""
    tools = [*container.tools.tools, solve_tool(container)]
    ranked = ToolRegistry(tools, container.embedder)
    return ToolRegistry([*tools, select_tools_tool(ranked)], container.embedder)


def build_server(settings: Settings) -> Server[dict[str, Any]]:
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_: Server[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        container = Container.build(settings)
        await container.start()
        state["registry"] = build_registry(container)
        try:
            yield state
        finally:
            await container.close()

    async def list_tools(ctx: Any, params: types.PaginatedRequestParams | None) -> types.ListToolsResult:
        registry: ToolRegistry = state["registry"]
        return types.ListToolsResult(
            tools=[
                types.Tool(name=t.name, description=t.description, input_schema=t.parameters)
                for t in registry.tools
            ]
        )

    async def call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        registry: ToolRegistry = state["registry"]
        result = await registry.call(params.name, dict(params.arguments or {}))
        return types.CallToolResult(
            content=[
                types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False, default=str))
            ],
            structured_content=result,
            is_error="error" in result,
        )

    return Server(
        "jee-lens",
        version="0.2.0",
        instructions=(
            "Tools for JEE physics, chemistry and maths: exact maths (sympy), units and constants, chemistry "
            "(element_info, molecule_info), NCERT textbook search with page citations, past JEE papers, and the "
            "full solver (solve_question). Call select_tools first if you only want the relevant schemas."
        ),
        lifespan=lifespan,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def serve_stdio(settings: Settings) -> None:
    from mcp.server.stdio import stdio_server

    server = build_server(settings)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def serve_http(settings: Settings, port: int, host: str = "127.0.0.1") -> None:
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    server = build_server(settings)
    # Inside a container we bind 0.0.0.0 but still only accept localhost Host/Origin headers
    # (DNS-rebinding protection); compose publishes the port on 127.0.0.1 only.
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
    )
    app = server.streamable_http_app(host=host, transport_security=security)
    uvicorn.run(app, host=host, port=port)
