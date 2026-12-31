"""Answer extraction and comparison, per JEE question type. Pure functions, no I/O.

Canonical forms: single correct / matrix match -> "B"; multi correct -> sorted letters "ACD";
integer / numerical -> a decimal string ("2.5"). `None` means unanswered.
"""

from __future__ import annotations

import math
import re

from app.models.domain import QuestionType

LETTER_TYPES = (QuestionType.SINGLE, QuestionType.MATRIX_MATCH, QuestionType.MULTI)

_FINAL = re.compile(r"FINAL\s*(?:ANSWER)?\s*[:=]\s*(.+)", re.I)
_BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
_FRAC = re.compile(r"^\\[dt]?frac\s*\{\s*(-?[\d.]+)\s*\}\s*\{\s*(-?[\d.]+)\s*\}$")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?")


def _strip_markup(text: str) -> str:
    text = text.replace("$", "").replace("**", "").replace("\\text", "").replace("\\mathrm", "")
    return text.strip().strip(".").strip()


def raw_final(text: str) -> str | None:
    """The model's stated final answer: last `FINAL: ...` line, else last \\boxed{...}."""
    finals = _FINAL.findall(text or "")
    if finals:
        return _strip_markup(finals[-1].splitlines()[0])
    boxed = _BOXED.findall(text or "")
    if boxed:
        return _strip_markup(boxed[-1])
    return None


def _letters(text: str) -> str:
    text = text.upper()
    # "ACD", "A, C", "A and D", "(A)(C)": only option letters once separators are removed.
    compact = re.sub(r"[\s,;&/()+]|\bAND\b|\bOPTIONS?\b", "", text)
    if re.fullmatch(r"[A-D]{1,4}", compact):
        return "".join(sorted(set(compact)))
    # Prefer explicit (A)/(B) markers; fall back to standalone letters A-D.
    marked = re.findall(r"\(([A-D])\)", text)
    if not marked:
        marked = re.findall(r"(?<![A-Z])([A-D])(?![A-Z])", text)
    return "".join(sorted(set(marked)))


def _number(text: str) -> float | None:
    text = text.replace(",", "").replace("{", "{").strip()
    frac = _FRAC.match(text)
    if frac:
        den = float(frac.group(2))
        return float(frac.group(1)) / den if den else None
    m = _NUMBER.search(text)
    if not m:
        return None
    token = m.group(0).replace(" ", "")
    if "/" in token:
        num, denom = token.split("/")
        return float(num) / float(denom) if float(denom) else None
    return float(token)


def format_number(value: float) -> str:
    if math.isfinite(value) and abs(value - round(value)) < 1e-9:
        return str(round(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def normalize(answer: str | None, qtype: QuestionType) -> str | None:
    """Canonical form of an answer string, or None if it cannot be an answer of this type."""
    if answer is None:
        return None
    answer = _strip_markup(str(answer))
    if not answer or answer.lower() in ("none", "skip", "unanswered", "n/a"):
        return None
    if qtype in LETTER_TYPES:
        letters = _letters(answer)
        if not letters or (qtype is not QuestionType.MULTI and len(letters) != 1):
            return None
        return letters
    value = _number(answer)
    if value is None:
        return None
    if qtype is QuestionType.INTEGER and abs(value - round(value)) > 1e-6:
        return None
    return format_number(value)


def extract(text: str, qtype: QuestionType) -> str | None:
    return normalize(raw_final(text), qtype)


def numeric_match(predicted: str, gold: str, rel: float = 0.01, abs_tol: float = 0.01) -> bool:
    """JEE numerical answers are graded to two decimals (official keys give a range); we accept
    |p - g| <= abs_tol + rel * |g|."""
    p, g = _number(predicted), _number(gold)
    if p is None or g is None:
        return False
    return abs(p - g) <= abs_tol + rel * abs(g)


def same_answer(a: str | None, b: str | None, qtype: QuestionType) -> bool:
    if a is None or b is None:
        return False
    if qtype in LETTER_TYPES:
        return a == b
    if qtype is QuestionType.INTEGER:
        return _number(a) == _number(b)
    return numeric_match(a, b)
