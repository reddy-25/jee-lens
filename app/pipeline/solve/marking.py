"""JEE marking schemes. Marks per question come from the paper's own section instructions.

JEE (Advanced) multi-correct partial marking (2016 onwards, same wording every year):
  +full  only if all correct options are chosen and nothing else
  +3     all four options correct, three of them chosen
  +2     three or more options correct, two chosen, both correct
  +1     two or more options correct, one chosen, it is correct
   0     unanswered
  -neg   any other combination (i.e. any wrong option chosen)
"""

from __future__ import annotations

from dataclasses import dataclass

from app.models.domain import QuestionType
from app.pipeline.solve.answers import same_answer


@dataclass(frozen=True)
class Scheme:
    qtype: QuestionType
    marks_correct: float
    marks_wrong: float  # <= 0
    partial: bool = False


def multi_partial(chosen: str, correct: str, full: float, wrong: float) -> float:
    picked, key = set(chosen), set(correct)
    if not picked:
        return 0.0
    if picked - key:
        return wrong
    if picked == key:
        return full
    n_key, n_picked = len(key), len(picked)
    if n_key == 4 and n_picked == 3:
        return 3.0
    if n_key >= 3 and n_picked == 2:
        return 2.0
    if n_key >= 2 and n_picked == 1:
        return 1.0
    return 0.0


def score(predicted: str | None, gold: str | None, scheme: Scheme) -> float:
    """Marks awarded. A question without a gold answer (dropped / bonus) is not scored by callers."""
    if predicted is None or gold is None:
        return 0.0
    if scheme.qtype is QuestionType.MULTI and scheme.partial:
        return multi_partial(predicted, gold, scheme.marks_correct, scheme.marks_wrong)
    return scheme.marks_correct if same_answer(predicted, gold, scheme.qtype) else scheme.marks_wrong
