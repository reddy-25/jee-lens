"""Citation checking: a quoted span must actually occur (fuzzily) on the cited page(s)."""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

_SPACE = re.compile(r"\s+")


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[$\\{}^_*`\"'“”‘’]", " ", text)
    return _SPACE.sub(" ", text).strip()


def match_score(quote: str, page_text: str) -> float:
    """0-100: best partial alignment of the quote inside the page text."""
    q, p = _clean(quote), _clean(page_text)
    if len(q) < 12 or not p:
        return 0.0
    return float(fuzz.partial_ratio(q, p))


def strip_refs(text: str, invalid: set[int]) -> str:
    """Remove [n] markers of citations that failed the check."""
    if not invalid:
        return text

    def repl(m: re.Match[str]) -> str:
        return "" if int(m.group(1)) in invalid else m.group(0)

    return re.sub(r"\s?\[(\d+)\]", repl, text)
