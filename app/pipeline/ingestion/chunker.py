"""Structure-aware chunking for NCERT chapters: chapter -> section -> worked example / exercise.

Every chunk carries the PDF page range (and printed page labels) of the lines it was built from, so a
citation can always point at a real page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.models.domain import ChunkDraft, ChunkKind, PageText

_SECTION = re.compile(r"^(\d{1,2})\.(\d{1,2})(?:\.(\d{1,2}))?\.?\s+([A-Za-z][^\n]{2,90})$")
_EXAMPLE = re.compile(r"^(?:Example|EXAMPLE|Problem|PROBLEM|Illustration)\s+(\d{1,2}(?:\.\d{1,2})?)\b")
_EXERCISE = re.compile(r"^(?:EXERCISES?|Exercises?|EXERCISE\s+\d+\.\d+|Exercise\s+\d+\.\d+)\s*$")
_SUMMARY = re.compile(r"^(?:SUMMARY|Summary|POINTS TO PONDER|Points to Ponder)\s*$")
_EXAMPLE_END = ("⊳", "◂", "■", "►")


@dataclass
class _Line:
    page: int
    label: str | None
    text: str


@dataclass
class _Block:
    kind: ChunkKind
    section_path: list[str]
    heading: str | None
    lines: list[_Line] = field(default_factory=list)


def _is_heading_text(title: str, in_exercises: bool) -> bool:
    """Tell '3.9 PROJECTILE MOTION' / '3.7.1 Position Vector and Displacement' from body lines that also
    start with a number, such as '3.0 m. The length ...' or an exercise '3.12 The ceiling of a hall ...'."""
    title = title.strip()
    if not title[:1].isupper() or title.endswith((".", ",", "=", ":", ";")):
        return False
    letters = sum(c.isalpha() for c in title)
    if letters < 0.6 * len(title.replace(" ", "")):
        return False
    words = [w for w in re.findall(r"[A-Za-z]+", title) if len(w) > 3]
    capitalised = sum(w[0].isupper() for w in words) / len(words) if words else 1.0
    if title.isupper() or capitalised >= 0.5:
        return True
    return not in_exercises and len(title.split()) <= 6


def _follows(last: tuple[int, int], section: int, sub: int | None) -> bool:
    """Headings advance monotonically in small steps; this rejects contents-sidebar entries and stray
    numbered lines that jump around (e.g. '3.10 ...' listed on the first page right after 3.2)."""
    if sub is None:
        return last[0] < section <= last[0] + 3
    return section == last[0] and last[1] < sub <= last[1] + 3


def _strip_running_header(page: PageText, drop: set[str]) -> list[str]:
    lines = [ln.strip() for ln in page.text.splitlines()]
    lines = [ln for ln in lines if ln]
    head, tail = lines[:3], lines[3:]
    head = [ln for ln in head if ln.upper() not in drop and ln != (page.page_label or "")]
    if tail and page.page_label and tail[-1] == page.page_label:
        tail = tail[:-1]
    return head + tail


class NcertChunker:
    def __init__(self, target_chars: int = 1800, max_chars: int = 3000) -> None:
        if target_chars > max_chars:
            raise ValueError("target_chars must be <= max_chars")
        self._target = target_chars
        self._max = max_chars

    def _blocks(self, pages: list[PageText], chapter_number: int | None, drop: set[str]) -> list[_Block]:
        section: list[str] = []
        last = (0, 0)  # (section, subsection) of the last accepted heading
        block = _Block(ChunkKind.TEXT, [], None)
        blocks = [block]

        def start(kind: ChunkKind, heading: str | None) -> _Block:
            nb = _Block(kind, list(section), heading)
            blocks.append(nb)
            return nb

        for page in pages:
            for text in _strip_running_header(page, drop):
                line = _Line(page.page_number, page.page_label, text)
                m = _SECTION.match(text)
                if (
                    m
                    and int(m.group(2)) >= 1
                    and (chapter_number is None or int(m.group(1)) == chapter_number)
                    and _is_heading_text(m.group(4), block.kind is ChunkKind.EXERCISE)
                    and _follows(last, int(m.group(2)), int(m.group(3)) if m.group(3) else None)
                ):
                    last = (int(m.group(2)), int(m.group(3) or 0))
                    title = f"{m.group(1)}.{m.group(2)}" + (f".{m.group(3)}" if m.group(3) else "")
                    title += " " + m.group(4).strip()
                    section = [*section[:1], title] if m.group(3) else [title]
                    block = start(ChunkKind.TEXT, title)
                    block.lines.append(line)
                    continue
                # The chapter's first page carries a contents sidebar that lists "Summary", "Exercises" etc.
                first_page = page.page_number == pages[0].page_number
                if _EXERCISE.match(text) and not first_page:
                    section = [text.title()]
                    block = start(ChunkKind.EXERCISE, text.title())
                    block.lines.append(line)
                    continue
                if _SUMMARY.match(text) and not first_page:
                    section = [text.title()]
                    block = start(ChunkKind.SUMMARY, text.title())
                    block.lines.append(line)
                    continue
                ex = _EXAMPLE.match(text)
                if ex and block.kind is not ChunkKind.EXERCISE:
                    block = start(ChunkKind.WORKED_EXAMPLE, f"Example {ex.group(1)}")
                    block.lines.append(line)
                    continue
                block.lines.append(line)
                if block.kind is ChunkKind.WORKED_EXAMPLE and text.endswith(_EXAMPLE_END):
                    block = start(ChunkKind.TEXT, section[-1] if section else None)
        return [b for b in blocks if b.lines]

    def _split(self, block: _Block) -> list[list[_Line]]:
        """Greedy pack lines up to the target size; an oversized worked example is split at max size."""
        limit = self._max if block.kind is ChunkKind.WORKED_EXAMPLE else self._target
        pieces: list[list[_Line]] = []
        cur: list[_Line] = []
        size = 0
        for ln in block.lines:
            if cur and size + len(ln.text) > limit:
                pieces.append(cur)
                cur, size = [], 0
            cur.append(ln)
            size += len(ln.text) + 1
        if cur:
            if pieces and size < self._target // 4:
                pieces[-1].extend(cur)
            else:
                pieces.append(cur)
        return pieces

    def chunk(
        self, pages: list[PageText], chapter_number: int | None = None, drop_headers: set[str] | None = None
    ) -> list[ChunkDraft]:
        drop = {h.upper() for h in (drop_headers or set())}
        drafts: list[ChunkDraft] = []
        for block in self._blocks(pages, chapter_number, drop):
            for piece in self._split(block):
                content = _join(piece)
                if len(content) < 40 and block.kind is ChunkKind.TEXT:
                    continue
                drafts.append(
                    ChunkDraft(
                        ordinal=len(drafts),
                        kind=block.kind,
                        section_path=block.section_path,
                        heading=block.heading,
                        page_start=piece[0].page,
                        page_end=piece[-1].page,
                        page_label_start=piece[0].label,
                        page_label_end=piece[-1].label,
                        content=content,
                    )
                )
        return drafts


_MARKERS = re.compile("[" + "".join(_EXAMPLE_END) + "]")


def _join(lines: list[_Line]) -> str:
    """Re-flow hard-wrapped PDF lines into paragraphs, keeping short lines (equations) on their own."""
    out: list[str] = []
    for ln in lines:
        t = _MARKERS.sub("", ln.text).strip()
        if not t:
            continue
        if out and out[-1] and not out[-1].endswith((".", ":", "?", "!")) and len(out[-1]) > 45:
            if out[-1].endswith("-") and t[:1].islower():
                out[-1] = out[-1][:-1] + t
            else:
                out[-1] = f"{out[-1]} {t}"
        else:
            out.append(t)
    return "\n".join(out).strip()
