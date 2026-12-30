"""Parse JEE (Advanced) question papers (2019+ English layout) into per-question records.

Layout: each subject starts on a page whose header carries the subject name and a page counter reset to
1/N; each SECTION opens with instructions that define the question type and marking scheme; questions
start with 'Q.<n>'. Math in the text layer is often linearised badly, so questions keep page references
and a needs_vision flag rather than pretending the text is exact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.models.domain import QuestionRecord, QuestionType

_SUBJECTS = {"mathematics": "maths", "physics": "physics", "chemistry": "chemistry"}
_SUBJECT_LINE = re.compile(r"^\s*(?:PART\s+[IVX]+\s*[:\-]?\s*)?(Mathematics|Physics|Chemistry)\s*$", re.I)
# Upper-case only: instruction text says "This section contains ...". Older papers omit the marks part.
_SECTION = re.compile(r"\bSECTION\s+(\d)\b(?:\s*\(\s*Maximum\s+Marks\s*:\s*(\d+)\s*\))?")
_QUESTION = re.compile(r"^\s*Q\.\s*(\d{1,2})\b(.*)$")
_FULL = re.compile(r"Full\s+Marks\s*:?\s*\+?\s*(\d+)", re.I)
_NEG = re.compile(r"Negative\s+Marks\s*:?\s*[−–\-]\s*(\d+)", re.I)
_END = re.compile(r"END OF THE QUESTION PAPER", re.I)

# The 2023 papers encode '+' and '−' with Malayalam code points in the marking-scheme text.
_SIGN_FIXES = str.maketrans({"൅": "+", "െ": "−"})


@dataclass
class SectionScheme:
    name: str
    qtype: QuestionType
    marks_correct: float
    marks_wrong: float
    partial: bool


@dataclass
class _Q:
    number: int
    subject: str
    scheme: SectionScheme
    pages: list[int] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


def classify_section(instructions: str, name: str) -> SectionScheme:
    text = " ".join(instructions.translate(_SIGN_FIXES).split())
    upper = text.upper()
    if "ONE OR MORE THAN ONE" in upper:
        qtype = QuestionType.MULTI
    elif "NON-NEGATIVE INTEGER" in upper or ("INTEGER" in upper and "NUMERICAL" not in upper):
        qtype = QuestionType.INTEGER
    elif "NUMERICAL VALUE" in upper:
        qtype = QuestionType.NUMERICAL
    elif "LIST-I" in upper or "MATCH" in upper:
        qtype = QuestionType.MATRIX_MATCH
    else:
        qtype = QuestionType.SINGLE
    full = _FULL.search(text)
    neg = _NEG.search(text)
    return SectionScheme(
        name=name,
        qtype=qtype,
        marks_correct=float(full.group(1)) if full else 0.0,
        marks_wrong=-float(neg.group(1)) if neg else 0.0,
        partial="PARTIAL MARKS" in upper,
    )


def _looks_garbled(text: str) -> bool:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return True
    tiny = sum(1 for ln in lines if len(ln.strip()) <= 3)
    return tiny / len(lines) > 0.3


def _split_options(lines: list[str]) -> tuple[str, list[dict[str, str]]]:
    """Split '(A) .. (B) .. (C) .. (D) ..' (one per line or inline) off the question stem."""
    text = "\n".join(re.sub(r"[ \t]{2,}", " ", ln) for ln in lines)
    cursor, marks = 0, []
    for label in "ABCD":
        m = re.compile(rf"(?:^|(?<=\s))\({label}\)").search(text, cursor)
        if not m:
            break
        marks.append((label, m.start(), m.end()))
        cursor = m.end()
    if len(marks) < 4:
        return text.strip(), []
    options = []
    for i, (label, _, end) in enumerate(marks):
        stop = marks[i + 1][1] if i + 1 < len(marks) else len(text)
        options.append({"label": label, "text": " ".join(text[end:stop].split())})
    return text[: marks[0][1]].strip(), options


@dataclass(frozen=True)
class PaperPage:
    number: int
    text: str
    """Text in reading order (PyMuPDF sort=True); section headers can be drawn after the questions."""
    raw_text: str = ""
    """Text in content-stream order; the subject label survives intact here."""


def detect_subject(text: str) -> str | None:
    for raw in text.splitlines():
        m = _SUBJECT_LINE.match(raw)
        if m:
            return _SUBJECTS[m.group(1).lower()]
    return None


DEFAULT_ORDER = ("physics", "chemistry", "maths")
ORDER_SINCE_2022 = ("maths", "physics", "chemistry")


def subject_order(year: int) -> tuple[str, str, str]:
    return ORDER_SINCE_2022 if year >= 2022 else DEFAULT_ORDER


def parse_jee_advanced(
    pages: list[PaperPage], order: tuple[str, ...] = ORDER_SINCE_2022
) -> list[QuestionRecord]:
    """order: subject order of the paper, used only when a subject block carries no subject label."""
    subject: str | None = None
    block = -1
    labelled_page = False
    scheme: SectionScheme | None = None
    collecting_instructions: list[str] | None = None
    section_name = ""
    questions: list[_Q] = []
    current: _Q | None = None

    for page in pages:
        page_number = page.number
        lines = page.text.translate(_SIGN_FIXES).splitlines()
        page_subject = detect_subject(page.raw_text or page.text)
        labelled_page = page_subject is not None
        if page_subject is not None and page_subject != subject:
            subject = page_subject
            block = order.index(page_subject) if page_subject in order else block
            current = None
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("JEE (Advanced)") or re.fullmatch(r"Paper\s+\d|\d+/\d+", line):
                continue
            if _SUBJECT_LINE.match(line):
                continue
            if _END.search(line):
                current = None
                continue
            sec = _SECTION.search(line)
            if sec:
                if sec.group(1) == "1" and section_name != "Section 1":
                    block += 1
                    if not labelled_page and block < len(order):
                        subject = order[block]
                section_name = f"Section {sec.group(1)}"
                collecting_instructions = [line]
                current = None
                continue
            q = _QUESTION.match(line)
            if q and subject is not None:
                if collecting_instructions is not None:
                    scheme = classify_section("\n".join(collecting_instructions), section_name)
                    collecting_instructions = None
                if scheme is None:
                    continue
                current = _Q(int(q.group(1)), subject, scheme, [page_number], [])
                if q.group(2).strip():
                    current.lines.append(q.group(2).strip())
                questions.append(current)
                continue
            if collecting_instructions is not None:
                collecting_instructions.append(line)
            elif current is not None:
                if page_number not in current.pages:
                    current.pages.append(page_number)
                current.lines.append(line)

    records: list[QuestionRecord] = []
    seen: set[tuple[str, int]] = set()
    for item in questions:
        if (item.subject, item.number) in seen:
            continue
        seen.add((item.subject, item.number))
        body = "\n".join(re.sub(r"[ \t]{2,}", " ", ln) for ln in item.lines)
        stem, options = _split_options(item.lines)
        records.append(
            QuestionRecord(
                number=item.number,
                subject=item.subject,
                section=item.scheme.name,
                qtype=item.scheme.qtype,
                marks_correct=item.scheme.marks_correct,
                marks_wrong=item.scheme.marks_wrong,
                partial_marking=item.scheme.partial,
                text=stem if options else body,
                options=options,
                page_numbers=item.pages,
                needs_vision=_looks_garbled(body) or "figure" in body.lower() or "List-I" in body,
            )
        )
    return records
