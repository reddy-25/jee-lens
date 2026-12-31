"""Crop one question out of an exam paper PDF as image(s) for the VLM reader.

Whole pages carry 3-4 questions plus section instructions; cropping to the question cuts VLM tokens
several-fold and removes the chance of transcribing a neighbour. A question runs from its label to the
next label or section header in document order and may continue onto the next page.

JEE (Advanced): labels are 'Q.<n>' (numbering restarts per subject, so the caller passes the page).
JEE (Main, NTA): labels are 'Question Number : <n>'; papers are bilingual and the English copy comes
first, so the first occurrence on or after the given page is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf

_ADV_LABEL = re.compile(r"^Q\.(\d{1,2})$")
_STOP_WORDS = ("SECTION", "END")


@dataclass(frozen=True)
class Anchor:
    page: int  # 1-based
    y: float
    number: int | None  # None = section header / end marker


def _anchors_advanced(page: pymupdf.Page, page_no: int) -> list[Anchor]:
    words = page.get_text("words")
    out: list[Anchor] = []
    for i, w in enumerate(words):
        token = w[4]
        m = _ADV_LABEL.match(token)
        if m:
            out.append(Anchor(page_no, w[1], int(m.group(1))))
        elif token == "Q." and i + 1 < len(words) and words[i + 1][4].isdigit():
            out.append(Anchor(page_no, w[1], int(words[i + 1][4])))
        elif token in _STOP_WORDS and w[4].isupper():
            nxt = words[i + 1][4] if i + 1 < len(words) else ""
            if (token == "SECTION" and nxt[:1].isdigit()) or (token == "END" and nxt == "OF"):
                out.append(Anchor(page_no, w[1], None))
    return out


def _anchors_main(page: pymupdf.Page, page_no: int) -> list[Anchor]:
    out: list[Anchor] = []
    for block in page.get_text("blocks"):
        m = re.search(r"Question Number\s*:\s*(\d+)", block[4])
        if m:
            out.append(Anchor(page_no, block[1], int(m.group(1))))
    return out


def crop_question(
    pdf: bytes,
    exam: str,
    number: int,
    first_page: int,
    dpi: int = 150,
    max_pages: int = 2,
) -> list[bytes]:
    """Return JPEG crops (one per page the question spans). Empty if the label is not found."""
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    with doc:
        finder = _anchors_main if exam == "jee_main" else _anchors_advanced
        anchors: list[Anchor] = []
        for index in range(doc.page_count):
            anchors.extend(sorted(finder(doc[index], index + 1), key=lambda a: a.y))
        start_idx = next(
            (i for i, a in enumerate(anchors) if a.number == number and a.page >= first_page), None
        )
        if start_idx is None:
            return []
        start = anchors[start_idx]
        end = anchors[start_idx + 1] if start_idx + 1 < len(anchors) else None
        crops: list[bytes] = []
        for page_no in range(start.page, min(start.page + max_pages, doc.page_count + 1)):
            page = doc[page_no - 1]
            rect = page.rect
            top = start.y - 6 if page_no == start.page else rect.height * 0.05
            bottom = rect.height * 0.95
            if end is not None and end.page == page_no:
                bottom = end.y - 4
            if bottom - top > 20:
                clip = pymupdf.Rect(0, top, rect.width, bottom)
                crops.append(page.get_pixmap(dpi=dpi, clip=clip).tobytes("jpeg", jpg_quality=85))
            if end is not None and end.page <= page_no:
                break
        return crops
