from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from app.tools.base import Tool, ToolError


def sympy_tool(timeout_s: float = 10.0) -> Tool:
    async def run(expression: str) -> dict[str, Any]:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-m",
            "app.tools.sympy_worker",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=_package_root(),
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(expression.encode()), timeout_s)
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise ToolError(f"sympy timed out after {timeout_s:.0f}s; simplify the expression") from exc
        if proc.returncode != 0:
            raise ToolError(f"sympy worker failed: {err.decode()[-300:]}")
        result: dict[str, Any] = json.loads(out.decode() or "{}")
        if "error" in result:
            raise ToolError(str(result["error"]))
        return {"expression": expression, **result}

    return Tool(
        name="sympy",
        description=(
            "Exact symbolic or numeric maths with SymPy. Give one SymPy expression, e.g. "
            "solve(x**2-5*x+6, x), integrate(sin(x)**2, (x, 0, pi)), diff(x**3*exp(x), x), "
            "limit(sin(x)/x, x, 0), Matrix([[1,2],[3,4]]).det(), binomial(10, 3), summation(k**2, (k, 1, n)), "
            "N(sqrt(2)*pi). Symbols are created automatically. Use it to check algebra, calculus, equations, "
            "series, determinants, probability counts and arithmetic."
        ),
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "A single SymPy expression"}},
            "required": ["expression"],
        },
        handler=run,
        tags=("maths", "physics", "chemistry"),
    )


def _package_root() -> str:
    from pathlib import Path

    return str(Path(__file__).resolve().parents[2])
