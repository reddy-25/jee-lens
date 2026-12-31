import pytest

from app.models.domain import QuestionType as Q
from app.pipeline.solve.answers import extract, normalize, same_answer
from app.pipeline.solve.citations import match_score, strip_refs
from app.pipeline.solve.marking import Scheme, multi_partial, score


@pytest.mark.parametrize(
    ("text", "qtype", "expected"),
    [
        ("so the answer is\nFINAL: (B)", Q.SINGLE, "B"),
        ("FINAL: A, C and D", Q.MULTI, "ACD"),
        ("FINAL: BCD", Q.MULTI, "BCD"),
        ("FINAL: (A)(D)", Q.MULTI, "AD"),
        ("FINAL: Options B and D", Q.MULTI, "BD"),
        ("FINAL: The answer is C", Q.SINGLE, "C"),
        ("FINAL: $\\frac{3}{2}$", Q.NUMERICAL, "1.5"),
        ("... \\boxed{12}", Q.INTEGER, "12"),
        ("FINAL: 2.50 m/s", Q.NUMERICAL, "2.5"),
        ("FINAL: 2.5", Q.INTEGER, None),  # not an integer
        ("FINAL: AB", Q.SINGLE, None),  # two letters for a single-correct question
        ("no final line", Q.SINGLE, None),
    ],
)
def test_extract(text, qtype, expected):
    assert extract(text, qtype) == expected


def test_numeric_tolerance_matches_two_decimal_grading():
    assert same_answer("0.33", normalize("1/3", Q.NUMERICAL), Q.NUMERICAL)
    assert not same_answer("0.30", "0.33", Q.NUMERICAL)


@pytest.mark.parametrize(
    ("chosen", "key", "marks"),
    [
        ("ABD", "ABD", 4),
        ("ABC", "ABCD", 3),
        ("AB", "ABD", 2),
        ("A", "AB", 1),
        ("A", "A", 4),
        ("AC", "AB", -2),
        ("", "AB", 0),
    ],
)
def test_jee_advanced_multi_partial_marks(chosen, key, marks):
    assert multi_partial(chosen, key, 4, -2) == marks


def test_score_uses_the_question_scheme():
    single = Scheme(Q.SINGLE, 3, -1)
    assert score("B", "B", single) == 3
    assert score("C", "B", single) == -1
    assert score(None, "B", single) == 0
    assert score("7", "7", Scheme(Q.INTEGER, 4, 0)) == 4


def test_citation_check_and_ref_stripping():
    page = "When a body moves in a circle with constant speed, the motion is called uniform circular motion."
    assert match_score("the motion is called uniform circular motion", page) > 95
    assert match_score("the entropy of an isolated system never decreases", page) < 70
    assert strip_refs("Uses Newton's law [1]. Also [2].", {2}) == "Uses Newton's law [1]. Also."


def test_single_backslash_latex_in_model_json_survives_parsing():
    import json

    from app.pipeline.solve.jsontext import json_object

    raw = 'Sure: {"explanation": "Use $\\frac{1}{2}$ and $\\theta$, $\\nu$.\\nDone", "citations": []}'
    parsed = json.loads(json_object(raw))
    assert parsed["explanation"] == "Use $\\frac{1}{2}$ and $\\theta$, $\\nu$.\nDone"
