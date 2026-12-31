"""MCP client demo: connect to the JEE Lens server over stdio, let the server pick the relevant tools by
embedding (`select_tools`), give only those schemas to a local model, and execute its tool calls via MCP."""

from __future__ import annotations

import json
import sys

import mcp_types as types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from app.services.llm import LLM, Message


def _text(result: types.CallToolResult) -> str:
    return "\n".join(c.text for c in result.content if isinstance(c, types.TextContent))


async def run_demo(llm: LLM, model: str, request: str, k: int = 3, rounds: int = 4) -> list[str]:
    log: list[str] = []
    params = StdioServerParameters(command=sys.executable, args=["-m", "app.cli", "mcp"])
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        listed = await session.list_tools()
        log.append(f"server offers {len(listed.tools)} tools: {', '.join(t.name for t in listed.tools)}")
        picked = json.loads(_text(await session.call_tool("select_tools", {"task": request, "k": k})))
        names = [t["name"] for t in picked["tools"] if t["name"] not in ("solve_question", "select_tools")]
        log.append(f"select_tools(k={k}) -> {names}")
        schemas = [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
            }
            for t in listed.tools
            if t.name in names
        ]
        messages = [
            Message("system", "Answer the user's question. Use the tools for any lookup or calculation."),
            Message("user", request),
        ]
        for _ in range(rounds):
            res = await llm.chat(model, messages, tools=schemas, think=True, max_tokens=4096)
            if not res.tool_calls:
                log.append(f"model: {res.content.strip()[-800:]}")
                break
            messages.append(Message("assistant", res.content, tool_calls=res.tool_calls))
            for call in res.tool_calls:
                out = _text(await session.call_tool(call.name, call.arguments))
                log.append(f"tool {call.name}({json.dumps(call.arguments)}) -> {out[:300]}")
                messages.append(Message("tool", out[:4000], tool_name=call.name))
    return log
