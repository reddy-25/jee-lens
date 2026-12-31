"""Assemble question records from per-page VLM reads of scanned or old-layout JEE (Advanced) papers.

The VLM returns, per page, the subject header (if printed), any section instructions it saw (type and
marks) and the questions on the page. Subject and section carry over from earlier pages; a question
number dropping back (e.g. 18 -> 1) means the next subject in the paper's order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.models.domain import QuestionRecord, QuestionType

_TYPES = {q.value for q in QuestionType}


@dataclass
class PageRead:
    page: int
    subject: str = ""
    sections: list[dict[str, Any]] = field(default_factory=list)
    questions: list[dict[str, Any]] = field(default_factory=list)


def _scheme(section: dict[str, Any]) -> tuple[QuestionType, float, float, bool]:
    qtype = section.get("qtype", "")
    qt = QuestionType(qtype) if qtype in _TYPES else QuestionType.SINGLE
    full = float(section.get("full_marks") or 3)
    neg = -abs(float(section.get("negative_marks") or 0))
    return qt, full, neg, bool(section.get("partial"))


def _option(o: Any, index: int) -> dict[str, str]:
    """The VLM returns options as {"label", "text"} objects or as plain strings like "(A) 2 m/s"."""
    if isinstance(o, dict):
        label = str(o.get("label", "")).strip("() .").upper()[:1] or "ABCD"[index % 4]
        return {"label": label, "text": str(o.get("text", ""))}
    text = str(o).strip()
    m = re.match(r"^\(?([A-Da-d])[).:]\s*", text)
    if m:
        return {"label": m.group(1).upper(), "text": text[m.end() :]}
    return {"label": "ABCD"[index % 4] if index < 4 else "", "text": text}


def assemble(reads: list[PageRead], order: tuple[str, ...]) -> list[QuestionRecord]:
    subject = order[0]
    block = 0
    scheme: tuple[QuestionType, float, float, bool] | None = None
    last_number = 0
    records: dict[tuple[str, int], QuestionRecord] = {}
    for read in sorted(reads, key=lambda r: r.page):
        if read.subject in order and read.subject != subject:
            subject, block, last_number = read.subject, order.index(read.subject), 0
        if read.sections:
            scheme = _scheme(read.sections[-1])
        for q in read.questions:
            try:
                number = int(q.get("number"))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            # Numbering restarts per subject: a small number after a larger one starts the next subject.
            if number < last_number and number <= 3 and not read.subject and block + 1 < len(order):
                block += 1
                subject = order[block]
            last_number = number
            qtype, full, neg, partial = scheme or (QuestionType.SINGLE, 3.0, -1.0, False)
            options = [_option(o, i) for i, o in enumerate(q.get("options") or [])]
            options = [o for o in options if o["label"] in ("A", "B", "C", "D")]
            if not options and qtype in (QuestionType.SINGLE, QuestionType.MULTI):
                qtype = QuestionType.NUMERICAL
            key = (subject, number)
            if key in records:  # question continued from the previous page
                records[key].text += "\n" + str(q.get("text", ""))
                records[key].page_numbers.append(read.page)
                continue
            records[key] = QuestionRecord(
                number=number,
                subject=subject,
                section=None,
                qtype=qtype,
                marks_correct=full,
                marks_wrong=neg,
                partial_marking=partial,
                text=str(q.get("text", "")),
                options=options,
                page_numbers=[read.page],
                needs_vision=False,
                metadata={"read_by": "vlm"},
            )
    return list(records.values())
