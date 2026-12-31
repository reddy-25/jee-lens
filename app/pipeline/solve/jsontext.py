"""Repairs for JSON written by small models that embed LaTeX.

Models often write `\\frac` or `\\text` with a single backslash inside a JSON string. JSON then reads
`\\f` as a form feed and `\\t` as a tab ("\\frac" -> "rac"). Before parsing, a single backslash that starts
a known LaTeX command beginning with one of JSON's escape letters (b f n r t u) is doubled.
"""

from __future__ import annotations

import re

_COMMANDS = (
    "beta|bar|binom|begin|boldsymbol|bigg|big|bmod|bot|"
    "frac|forall|flat|"
    "nu|neq|ne|nabla|not|neg|nexists|ni|newline|"
    "right|rho|rangle|rm|rightarrow|Rightarrow|rfloor|rceil|"
    "text|theta|times|tan|tau|to|triangle|tfrac|tilde|top|textbf|textit|tanh|therefore|"
    "upsilon|underline|uparrow|underbrace|cup|cap"
)
_SINGLE = re.compile(rf"(?<!\\)\\(?=(?:{_COMMANDS})(?![a-zA-Z]))")


def fix_latex_escapes(text: str) -> str:
    return _SINGLE.sub(r"\\\\", text)


def json_object(text: str) -> str:
    """Trim to the outermost {...} (models sometimes add a sentence) and repair LaTeX escapes."""
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    return fix_latex_escapes(text)
