"""Text clean-up for NCERT/JEE PDF text layers."""

from __future__ import annotations

import re
import unicodedata

_WORD_NUMBERS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
}
_REPRINT = re.compile(r"^\s*(Reprint|Rationalised)\s+\d{4}(-\d{2,4})?\s*$", re.I)
_CHAPTER = re.compile(r"^\s*(?:CHAPTER|Chapter|UNIT|Unit)\s+([A-Za-z]+(?:[- ][A-Za-z]+)?|\d{1,2})\s*$")


def fix_symbol_font(text: str) -> str:
    """Map Private Use Area glyphs U+F020-U+F0FF back to ASCII.

    Some NCERT chapters embed a symbol-encoded font whose code points are ASCII + 0xF000, so the text
    layer reads as PUA garbage; the offset is constant, so it is reversible.
    """
    if not any("" <= ch <= "" for ch in text):
        return text
    return "".join(chr(ord(ch) - 0xF000) if "" <= ch <= "" else ch for ch in text)


def normalize(text: str) -> str:
    text = fix_symbol_font(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")
    lines = [ln.rstrip() for ln in text.splitlines() if not _REPRINT.match(ln)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def word_to_int(word: str) -> int | None:
    w = word.strip().lower().replace("-", " ")
    if w.isdigit():
        return int(w)
    if w in _WORD_NUMBERS:
        return _WORD_NUMBERS[w]
    parts = w.split()
    if len(parts) == 2 and parts[0] == "twenty" and parts[1] in _WORD_NUMBERS:
        return 20 + _WORD_NUMBERS[parts[1]]
    return None


def parse_chapter_heading(first_page_text: str) -> tuple[int | None, str | None]:
    """Return (chapter_number, title) from a chapter's first page, e.g. 'CHAPTER ONE\\nUNITS AND ...'."""
    lines = [ln.strip() for ln in normalize(first_page_text).splitlines() if ln.strip()]
    for i, ln in enumerate(lines[:12]):
        m = _CHAPTER.match(ln)
        if not m:
            continue
        number = word_to_int(m.group(1))
        title_lines: list[str] = []
        for nxt in lines[i + 1 : i + 4]:
            if re.match(r"^\d+(\.\d+)*(\s|$)", nxt) or nxt.isdigit() or len(nxt) > 70:
                break
            title_lines.append(nxt)
            if not nxt.isupper():
                break
        title = " ".join(title_lines).strip() or None
        return number, title.title() if title and title.isupper() else title
    return None, None


def printed_page_label(page_text: str) -> str | None:
    """NCERT prints the book page number as a bare number in the running header or footer."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    for ln in lines[:3] + lines[-3:]:
        if re.fullmatch(r"\d{1,3}", ln):
            return ln
    return None
