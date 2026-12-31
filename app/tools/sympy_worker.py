"""Evaluates one SymPy expression read from stdin and prints a JSON result.

Run as a separate process (python -m app.tools.sympy_worker) so a runaway integral can be killed by a
timeout and model-written expressions never run inside the API process. Expressions are parsed with
SymPy's parser over a namespace of SymPy functions only; names that could reach Python internals are
rejected before parsing.
"""

from __future__ import annotations

import contextlib
import json
import re
import sys

_FORBIDDEN = re.compile(
    r"__|\b(import|exec|eval|open|lambda|getattr|setattr|globals|locals|compile|lambdify|sympify|"
    r"parse_expr|preview|plot|init_printing|dotprint|os|sys|subprocess|input|breakpoint|vars|dir|type)\b"
)


def evaluate(expression: str) -> dict[str, object]:
    import sympy
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    if len(expression) > 2000:
        return {"error": "expression too long"}
    if _FORBIDDEN.search(expression):
        return {"error": "expression uses a forbidden name"}
    namespace = {k: getattr(sympy, k) for k in dir(sympy) if not k.startswith("_")}
    for name in ("sympify", "lambdify", "preview", "init_printing", "plot", "parse_expr", "var"):
        namespace.pop(name, None)
    transformations = (*standard_transformations, implicit_multiplication_application, convert_xor)
    try:
        value = parse_expr(
            expression,
            local_dict={},
            global_dict={"__builtins__": {}, **namespace},
            transformations=transformations,
            evaluate=True,
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:500]}
    out: dict[str, object] = {"result": str(value)}
    try:
        if isinstance(value, sympy.Basic) and value.is_number:
            out["numeric"] = str(sympy.N(value, 10))
        elif isinstance(value, (list, tuple)):
            out["numeric"] = [str(sympy.N(v, 10)) if isinstance(v, sympy.Basic) else str(v) for v in value]
    except Exception:
        pass
    with contextlib.suppress(Exception):
        out["latex"] = sympy.latex(value)
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(sys.stdin.read())))
