from pathlib import Path

from app.models.domain import QuestionType
from app.pipeline.papers.jee_advanced import PaperPage, parse_jee_advanced
from app.pipeline.papers.jee_main import attach_answers, parse_answer_key, parse_jee_main

FIXTURE = Path(__file__).parent / "fixtures" / "jee_adv_sample.txt"


def _pages() -> list[PaperPage]:
    chunks = FIXTURE.read_text().split("=== page ")[1:]
    pages = []
    for chunk in chunks:
        number, _, text = chunk.partition("\n")
        pages.append(PaperPage(int(number), text))
    return pages


def test_jee_advanced_parser_on_fixture():
    records = parse_jee_advanced(_pages())
    by_key = {(r.subject, r.number): r for r in records}
    assert set(by_key) == {("maths", 1), ("maths", 2), ("maths", 3), ("physics", 1)}

    q1 = by_key[("maths", 1)]
    assert q1.qtype is QuestionType.MULTI
    assert (q1.marks_correct, q1.marks_wrong, q1.partial_marking) == (4.0, -2.0, True)
    assert [o["label"] for o in q1.options] == ["A", "B", "C", "D"]
    assert q1.options[2]["text"] == "5"
    assert q1.text == "Which of the following numbers are prime?"

    assert by_key[("maths", 2)].options[0]["text"] == "cos x"

    q3 = by_key[("maths", 3)]
    assert q3.qtype is QuestionType.INTEGER
    assert (q3.marks_correct, q3.marks_wrong) == (4.0, 0.0)
    assert q3.page_numbers == [2]

    p1 = by_key[("physics", 1)]
    assert p1.qtype is QuestionType.SINGLE
    assert (p1.marks_correct, p1.marks_wrong) == (3.0, -1.0)
    assert p1.needs_vision  # refers to a figure
    assert p1.options[1]["text"] == "9.8 N"


NTA_PAGE = """Question Paper Name : B Tech 1st Jan 2099 Shift 1
Mathematics Section A
Question Number : 1 Question Id : 1111111101 Question Type : MCQ Option Shuffling : Yes Display Question
Number : Yes Is Question Mandatory : No
Correct Marks : 4 Wrong Marks : 1
Options :
1111115101.
1111115102.
1111115103.
1111115104.
Physics Section B
Question Number : 2 Question Id : 1111111102 Question Type : SA Display Question Number : Yes
Correct Marks : 4 Wrong Marks : 1
Response Type : Numeric
"""

NTA_KEY = """NATIONAL TESTING AGENCY
Exam Date : 01.01.2099
QUESTION ID  CORRECT OPTION ID
1 of 1
( Mathematics          )
1111111101
1111115103
1111111102 42
1111111199 Drop
"""


def test_jee_main_paper_and_key_join():
    records = parse_jee_main([(1, NTA_PAGE)])
    assert [(r.number, r.subject, r.qtype) for r in records] == [
        (1, "maths", QuestionType.SINGLE),
        (2, "physics", QuestionType.NUMERICAL),
    ]
    assert records[0].marks_wrong == -1.0 and records[1].marks_wrong == -1.0  # as printed per question
    key = parse_answer_key(NTA_KEY)
    assert key == {"1111111101": "1111115103", "1111111102": "42", "1111111199": "dropped"}
    assert attach_answers(records, key, "nta_final_key") == 2
    assert records[0].answer == "C"
    assert records[1].answer == "42"
