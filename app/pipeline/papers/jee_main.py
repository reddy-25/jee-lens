"""Parse NTA JEE (Main) B.E./B.Tech papers and NTA final answer keys.

NTA papers are exports of the CBT question bank: every question is an image, and the text layer carries
only metadata (question id, type, marks, option ids). Final keys map question id -> correct option id
(MCQ) or the numeric answer (SA). Joining the two gives an official, per-question answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.models.domain import QuestionRecord, QuestionType

_SECTION = re.compile(r"\b(Mathematics|Physics|Chemistry)\s+Section\s+([AB])\b", re.I)
_QUESTION = re.compile(
    r"Question Number\s*:\s*(\d+)\s+Question Id\s*:\s*(\d+)\s+Question Type\s*:\s*(MCQ|SA|MSQ)", re.I
)
_MARKS = re.compile(r"Correct Marks\s*:\s*(\d+(?:\.\d+)?)\s+Wrong Marks\s*:\s*(\d+(?:\.\d+)?)", re.I)
_OPTION_IDS = re.compile(r"(?<![\d.])(\d{8,14})\.(?!\d)")
_SUBJECTS = {"mathematics": "maths", "physics": "physics", "chemistry": "chemistry"}

_KEY_LINE = re.compile(r"^\s*(\d{8,14})(?:\s+(\S.*))?\s*$")
_KEY_VALUE = re.compile(r"^\s*(-?\d+(?:\.\d+)?|Drop\w*|Bonus\w*)\s*$", re.I)


@dataclass
class _Q:
    number: int
    qid: str
    qtype: str
    subject: str
    section: str
    marks_correct: float = 4.0
    marks_wrong: float = 1.0
    option_ids: list[str] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)


def parse_jee_main(pages: list[tuple[int, str]]) -> list[QuestionRecord]:
    """Parse the whole paper as one stream: option ids often continue on the next page."""
    flat_parts: list[str] = []
    offsets: list[tuple[int, int]] = []  # (start offset, page number)
    pos = 0
    for page_number, text in pages:
        flat = " ".join(text.split()) + " "
        offsets.append((pos, page_number))
        flat_parts.append(flat)
        pos += len(flat)
    doc = "".join(flat_parts)

    def page_at(i: int) -> int:
        page = offsets[0][1] if offsets else 1
        for start, number in offsets:
            if start > i:
                break
            page = number
        return page

    subject, section = "maths", "A"
    sections = [(m.start(), m) for m in _SECTION.finditer(doc)]
    by_id: dict[str, _Q] = {}
    matches = list(_QUESTION.finditer(doc))
    for i, m in enumerate(matches):
        for spos, sec in sections:
            if spos < m.start():
                subject, section = _SUBJECTS[sec.group(1).lower()], sec.group(2).upper()
        sections = [(spos, sec) for spos, sec in sections if spos >= m.start()]
        qid = m.group(2)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(doc)
        segment = doc[m.end() : end]
        q = by_id.get(qid)
        if q is None:
            q = _Q(int(m.group(1)), qid, m.group(3).upper(), subject, section)
            if mk := _MARKS.search(segment[:300]):
                q.marks_correct, q.marks_wrong = float(mk.group(1)), float(mk.group(2))
            by_id[qid] = q
        if not q.option_ids and "Options" in segment:
            q.option_ids = _OPTION_IDS.findall(segment.split("Options", 1)[1])[:4]
        for page in sorted({page_at(m.start()), page_at(max(m.start(), end - 1))}):
            if page not in q.pages:
                q.pages.append(page)
    # Since 2024 every B.E./B.Tech paper has 75 questions, 25 per subject in this order. Section headers
    # are sometimes rendered as images, so the number decides the subject when the paper has that shape.
    if len(by_id) == 75 or (by_id and max(q.number for q in by_id.values()) == 75):
        for q in by_id.values():
            block = (q.number - 1) // 25
            q.subject = ("maths", "physics", "chemistry")[min(block, 2)]
            q.section = "A" if (q.number - 1) % 25 < 20 else "B"
    records = []
    for q in sorted(by_id.values(), key=lambda q: q.number):
        mcq = q.qtype in ("MCQ", "MSQ")
        records.append(
            QuestionRecord(
                number=q.number,
                subject=q.subject,
                section=f"Section {q.section}",
                qtype=QuestionType.SINGLE if mcq else QuestionType.NUMERICAL,
                marks_correct=q.marks_correct,
                # The paper states the scheme per question; since 2025 numericals also lose a mark.
                marks_wrong=-q.marks_wrong,
                external_id=q.qid,
                options=[{"label": "ABCD"[i], "option_id": oid} for i, oid in enumerate(q.option_ids[:4])],
                page_numbers=q.pages,
                needs_vision=True,
            )
        )
    return records


def parse_answer_key(text: str) -> dict[str, str]:
    """Return {question_id: correct_option_id | numeric answer | 'dropped'} from an NTA final key."""
    tokens: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or not re.fullmatch(r"[\w .\-]+", line) or re.search(r"[:]|\bof\b", line):
            continue
        tokens.extend(line.split())
    key: dict[str, str] = {}
    i = 0
    while i < len(tokens) - 1:
        tok = tokens[i]
        if re.fullmatch(r"\d{8,14}", tok):
            nxt = tokens[i + 1]
            if re.fullmatch(r"\d{8,14}", nxt) or _KEY_VALUE.match(nxt):
                value = "dropped" if re.match(r"(?i)drop|bonus", nxt) else nxt
                key.setdefault(tok, value)
                i += 2
                continue
        i += 1
    return key


def attach_answers(records: list[QuestionRecord], key: dict[str, str], source: str) -> int:
    """Fill answers in place; returns how many questions got an answer."""
    found = 0
    for r in records:
        value = key.get(r.external_id or "")
        if value is None:
            continue
        if value == "dropped":
            r.answer, r.metadata = None, {**r.metadata, "dropped": True}
        elif r.qtype is QuestionType.SINGLE:
            labels = {o.get("option_id"): o["label"] for o in r.options}
            if value not in labels:
                continue
            r.answer = labels[value]
        else:
            r.answer = value
        r.answer_source = source
        found += 1
    return found
