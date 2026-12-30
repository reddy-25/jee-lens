"""Attach JEEBench gold answers to parsed JEE (Advanced) questions.

jeeadv.ac.in currently hosts past question papers but not their answer keys, so for 2016-2023 we fall back
on JEEBench (MIT), whose gold answers were taken from the official keys. JEEBench has no question numbers,
so questions are matched by word overlap within the same year, paper and subject (one-to-one, greedy).
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from app.models.domain import QuestionRecord, QuestionType

_SUBJECTS = {"phy": "physics", "chem": "chemistry", "math": "maths"}
_DESC = re.compile(r"JEE Adv (\d{4}) Paper (\d)")
_WORD = re.compile(r"[a-z]{3,}")
_STOP = frozenset(
    [
        "the",
        "and",
        "that",
        "which",
        "with",
        "from",
        "this",
        "are",
        "for",
        "following",
        "given",
        "then",
        "statement",
        "statements",
        "correct",
        "option",
        "options",
        "value",
        "let",
        "its",
        "has",
        "have",
        "into",
        "each",
    ]
)


@dataclass(frozen=True)
class GoldItem:
    index: int
    qtype: str
    gold: str
    words: frozenset[str]


def _words(text: str) -> frozenset[str]:
    text = re.sub(r"\\[a-zA-Z]+", " ", text.lower())
    return frozenset(w for w in _WORD.findall(text) if w not in _STOP)


def load_jeebench(zip_bytes: bytes) -> dict[tuple[int, int, str], list[GoldItem]]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        name = next(n for n in zf.namelist() if n.endswith("dataset.json"))
        rows: list[dict[str, Any]] = json.loads(zf.read(name))
    index: dict[tuple[int, int, str], list[GoldItem]] = defaultdict(list)
    for row in rows:
        m = _DESC.match(row.get("description", ""))
        subject = _SUBJECTS.get(row.get("subject", ""))
        if not m or not subject:
            continue
        index[(int(m.group(1)), int(m.group(2)), subject)].append(
            GoldItem(int(row["index"]), row["type"], str(row["gold"]), _words(row["question"]))
        )
    return dict(index)


def answer_fits(qtype: QuestionType, answer: str) -> bool:
    """Reject matches whose gold answer cannot be an answer to this question type."""
    if qtype in (QuestionType.SINGLE, QuestionType.MATRIX_MATCH):
        return re.fullmatch(r"[A-D]", answer) is not None
    if qtype is QuestionType.MULTI:
        return re.fullmatch(r"[A-D]{1,4}", answer) is not None
    return re.fullmatch(r"-?\d+(\.\d+)?", answer) is not None


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def attach_jeebench(
    records: list[QuestionRecord],
    gold: dict[tuple[int, int, str], list[GoldItem]],
    year: int,
    paper: int,
    min_score: float = 0.35,
) -> int:
    matched = 0
    for subject in {r.subject for r in records}:
        items = gold.get((year, paper, subject), [])
        candidates = []
        subject_records = [r for r in records if r.subject == subject]
        for r in subject_records:
            words = _words(r.text + " " + " ".join(o.get("text", "") for o in r.options))
            for item in items:
                score = _jaccard(words, item.words)
                if score >= min_score and answer_fits(r.qtype, item.gold):
                    candidates.append((score, r.number, item))
        used_q: set[int] = set()
        used_g: set[int] = set()
        by_number = {r.number: r for r in subject_records}
        for score, number, item in sorted(candidates, key=lambda c: -c[0]):
            if number in used_q or item.index in used_g:
                continue
            used_q.add(number)
            used_g.add(item.index)
            r = by_number[number]
            r.answer = item.gold
            r.answer_source = "jeebench"
            r.metadata = {**r.metadata, "jeebench_index": item.index, "match_score": round(score, 3)}
            matched += 1
    return matched
