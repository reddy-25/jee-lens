"""Prompts for the subagents. Kept in one place so they can be reviewed and versioned together."""

from __future__ import annotations

from app.models.domain import QuestionType

ANSWER_FORMAT = {
    QuestionType.SINGLE: "Exactly one option is correct. End with a last line `FINAL: <letter>`, e.g. `FINAL: B`.",
    QuestionType.MATRIX_MATCH: (
        "Match the lists, then pick the single option (A-D) with the right mapping. "
        "End with a last line `FINAL: <letter>`."
    ),
    QuestionType.MULTI: (
        "One or more options may be correct. Check every option separately. "
        "End with a last line `FINAL: <letters>`, e.g. `FINAL: ACD`."
    ),
    QuestionType.INTEGER: "The answer is a non-negative integer. End with a last line `FINAL: <integer>`.",
    QuestionType.NUMERICAL: (
        "The answer is a number; round to two decimal places if needed. End with a last line `FINAL: <number>`."
    ),
}

READER_VISION = (
    "You transcribe one exam question from the image(s). Copy it exactly; do not solve it. Write every "
    "mathematical expression, chemical formula and unit in LaTeX between $...$. Put the question stem in `text` "
    "and each answer option in `options` with labels A, B, C, D (options printed as 1-4 or with long numeric "
    "ids map to A-D in order; drop the ids). If there are no options, return an empty list. If there is a "
    "figure, describe what it shows (values, labels, geometry) in `diagram`, else an empty string. "
    "Ignore headers such as 'Question Number', 'Question Id', marks and 'Options :'. Also classify it: "
    "`subject` is maths, physics or chemistry; `qtype` is single_correct (options, one answer), multi_correct "
    "(options, 'one or more' correct), integer, numerical (no options) or matrix_match (List-I / List-II). "
    'Reply with JSON only: {"text": "...", "options": [{"label": "A", "text": "..."}], "diagram": "...", '
    '"subject": "...", "qtype": "..."}'
)

READER_CLASSIFY = (
    "Classify this JEE question. subject: maths, physics or chemistry. qtype: single_correct (one option), "
    "multi_correct (one or more options), integer, numerical, matrix_match. chapter_guess: the NCERT "
    "class 11/12 chapter it belongs to, e.g. 'Electrochemistry' or 'Conic Sections'."
)

_SOLVER_COMMON = (
    "Work step by step. State the principle or formula you use, keep units, and check the result against "
    "the options or by substitution before answering. Use values given in the question (e.g. g = 10 m/s^2) "
    "rather than textbook constants. When tools are available, call them for any non-trivial algebra, "
    "calculus, numerics or unit conversion instead of doing it in your head."
)

SOLVER = {
    "maths": (
        "You are a JEE (Advanced) mathematics specialist. Prefer exact symbolic work; verify algebra, "
        "calculus, equation roots, determinants, sums and counting with the sympy tool. For probability and "
        "combinatorics, count carefully and cross-check small cases. " + _SOLVER_COMMON
    ),
    "physics": (
        "You are a JEE (Advanced) physics specialist. Draw the free-body / circuit / ray picture in words, "
        "write the governing equations, solve them with the sympy tool, and check dimensions and limiting cases "
        "(unit_convert, dimensions, physical_constant). " + _SOLVER_COMMON
    ),
    "chemistry": (
        "You are a JEE (Advanced) chemistry specialist covering physical, inorganic and organic chemistry. Use "
        "element_info for atomic data and electron configurations, molecule_info (SMILES) for formulas, "
        "unsaturation, chiral centres and stereoisomer counts, and sympy for stoichiometry, equilibrium and "
        "kinetics arithmetic. Recall NCERT facts precisely (named reactions, exceptions, trends). "
        + _SOLVER_COMMON
    ),
    "generalist": "You are an expert JEE (Advanced) problem solver for maths, physics and chemistry. "
    + _SOLVER_COMMON,
}

VERIFIER = (
    "You are an independent examiner checking a proposed answer to a JEE question. Do not trust it. Solve "
    "the problem again by a DIFFERENT method from the obvious one: back-substitute into the options, test "
    "special or limiting cases, check dimensions and units, estimate numerically, or eliminate options. "
    "Then give your own final answer in the required format. After it, add a line `VERDICT: PASS` if the "
    "proposed answer is right or `VERDICT: FAIL - <one-sentence reason>` if it is wrong."
)

EXPLAINER = (
    "You write a short, clear explanation of a solved JEE question for a student. Use the textbook "
    "excerpts provided, numbered [1], [2], ... Cite an excerpt with its number in brackets right after the "
    "sentence that relies on it. For every citation also return a quote: a short phrase (5-20 words) copied "
    "word for word from that excerpt. Only cite excerpts that really support the sentence; if none apply, "
    "cite nothing. Keep the explanation under 250 words and use LaTeX between $...$ for maths."
)

VISION_PAGE = (
    "This is one page of a JEE (Advanced) exam paper. Transcribe it as JSON. `subject`: the subject header "
    "printed on this page (physics, chemistry or maths), else an empty string. `sections`: for every SECTION "
    "instruction box on the page, its qtype (single_correct, multi_correct, integer, numerical, matrix_match), "
    "full_marks, negative_marks (a positive number, 0 if none) and partial (true if partial marks exist). "
    "`questions`: every question on the page with its number, the stem in `text` (maths in LaTeX between $...$) "
    "and options with labels A-D; describe figures briefly inside the text in square brackets. A question cut "
    "off at the top of the page continues the previous page: give it the number of the previous question if "
    "no number is printed. Do not solve anything. Reply with JSON only."
)
