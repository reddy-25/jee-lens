"""Whole-paper and sample evals under the real JEE marking scheme, with ablations (design §2.8).

Items come from stored past-paper questions (official / JEEBench gold answers and the paper's own
marking scheme) or from JEEBench directly. Every result row is written as soon as it is scored, so a
run can be stopped and resumed (`--limit` processes a chunk of new items per invocation), which lets
long runs share the machine.

Scoring policies:
  answer_all       every produced answer is marked
  skip_unverified  unverified answers to questions with negative marking are left blank
"""

from __future__ import annotations

import io
import json
import logging
import random
import re
import statistics
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from app.agents.reader import ReaderAgent
from app.core.container import Container
from app.core.errors import ProviderUnavailableError
from app.models.domain import Question, QuestionType
from app.models.solve import Option, SolveConfig, SolveRequest, SolveState
from app.pipeline.solve.answers import normalize
from app.pipeline.solve.marking import Scheme, score

log = logging.getLogger(__name__)

ABLATIONS: dict[str, SolveConfig] = {
    # A ladder from one bare model call to the full orchestrator.
    "single": SolveConfig(use_rag=False, use_tools=False, specialists=False, verify=False, explain=False),
    "rag": SolveConfig(use_rag=True, use_tools=False, specialists=False, verify=False, explain=False),
    "rag_tools": SolveConfig(use_rag=True, use_tools=True, specialists=False, verify=False, explain=False),
    "specialists": SolveConfig(use_rag=True, use_tools=True, specialists=True, verify=False, explain=False),
    "full": SolveConfig(max_resolves=1, explain=False),
    "full_explain": SolveConfig(max_resolves=1, explain=True),
}

# JEEBench items have no per-question scheme; use the JEE (Advanced) 2023 Paper 1 scheme by type.
JEEBENCH_TYPES: dict[str, Scheme] = {
    "MCQ": Scheme(QuestionType.SINGLE, 3, -1),
    "MCQ(multiple)": Scheme(QuestionType.MULTI, 4, -2, partial=True),
    "Integer": Scheme(QuestionType.INTEGER, 4, 0),
    "Numeric": Scheme(QuestionType.NUMERICAL, 3, 0),
}
_JB_SUBJECT = {"math": "maths", "phy": "physics", "chem": "chemistry"}


@dataclass
class EvalItem:
    item_id: str
    subject: str
    scheme: Scheme
    gold: str
    text: str | None = None
    options: list[Option] = field(default_factory=list)
    images_b64: list[str] = field(default_factory=list)
    question_id: UUID | None = None
    input_source: str = "text"


def load_jeebench(c: Container) -> list[dict[str, Any]]:
    data = c.store.get_bytes("jeebench/data.zip")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = next(n for n in zf.namelist() if n.endswith("dataset.json"))
        rows: list[dict[str, Any]] = json.loads(zf.read(name))
    return rows


def jeebench_id(row: dict[str, Any]) -> str:
    """`index` is per paper, so the id carries it: ('JEE Adv 2019 Paper 1', 51) -> jeebench-2019-p1-51."""
    m = re.search(r"(\d{4}) Paper (\d)", row["description"])
    paper = f"{m.group(1)}-p{m.group(2)}" if m else re.sub(r"\W+", "-", row["description"]).strip("-").lower()
    return f"jeebench-{paper}-{row['index']}"


def jeebench_items(
    c: Container, per_subject: int, seed: int = 11, years: tuple[int, ...] = ()
) -> list[EvalItem]:
    """Stratified sample: per subject, question types in proportion, fixed seed."""
    rows = [r for r in load_jeebench(c) if not years or any(str(y) in r["description"] for y in years)]
    rng = random.Random(seed)
    items: list[EvalItem] = []
    for code, subject in _JB_SUBJECT.items():
        pool = [r for r in rows if r["subject"] == code]
        rng.shuffle(pool)
        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            by_type[r["type"]].append(r)
        picked: list[dict[str, Any]] = []
        while len(picked) < per_subject and any(by_type.values()):
            for t in sorted(by_type):
                if by_type[t] and len(picked) < per_subject:
                    picked.append(by_type[t].pop())
        for r in picked:
            scheme = JEEBENCH_TYPES[r["type"]]
            items.append(
                EvalItem(
                    item_id=jeebench_id(r),
                    subject=subject,
                    scheme=scheme,
                    gold=normalize(str(r["gold"]), scheme.qtype) or str(r["gold"]),
                    text=r["question"],
                    input_source="jeebench_text",
                )
            )
    return items


async def transcribe(c: Container, q: Question) -> dict[str, Any]:
    """VLM transcription of a stored question's crop, cached in questions.metadata['vlm']."""
    cached = q.metadata.get("vlm")
    if cached:
        return dict(cached)
    import base64

    crops = await c.question_images.crops(q)
    if not crops:
        return {"error": "question label not found in the PDF"}
    reader = ReaderAgent(c.llm, c.settings.reader_model, c.settings.classifier_model)
    req = SolveRequest(
        images_b64=[base64.b64encode(b).decode() for b in crops], subject=q.subject, qtype=q.qtype
    )
    state = SolveState(request=req, deadline=time.time() + 600, token_budget=10**9, max_resolves=0)
    started = time.perf_counter()
    update = await reader.run(state)
    problem = update.get("problem")
    out: dict[str, Any] = {
        "model": c.settings.reader_model,
        "seconds": round(time.perf_counter() - started, 1),
        "crops": len(crops),
    }
    if problem is None:
        out["error"] = update.get("error", "unreadable")
    else:
        out |= {
            "text": problem.text,
            "options": [o.model_dump() for o in problem.options],
            "diagram": problem.diagram,
        }
    await c.questions.merge_metadata(q.id, {"vlm": out})
    return out


async def paper_items(
    c: Container,
    exam: str,
    year: int,
    paper: int | None = None,
    exam_date: str | None = None,
    shift: int | None = None,
    source: str = "auto",
) -> list[EvalItem]:
    """Questions of one paper that have a gold answer. source: auto | vlm | pdf_text | jeebench."""
    questions = await c.questions.list(exam=exam, year=year, paper=paper, has_answer=True, limit=1000)
    if exam_date:
        questions = [q for q in questions if str(q.exam_date) == exam_date]
    if shift:
        questions = [q for q in questions if q.shift == shift]
    # JEEBench numbers questions per paper: only this paper's rows may be looked up by index.
    jb = (
        {int(r["index"]): r for r in load_jeebench(c) if r["description"] == f"JEE Adv {year} Paper {paper}"}
        if source in ("auto", "jeebench") and exam == "jee_advanced"
        else {}
    )
    items: list[EvalItem] = []
    for q in questions:
        if q.metadata.get("dropped"):
            continue
        scheme = Scheme(q.qtype, q.marks_correct, q.marks_wrong, q.partial_marking)
        gold = normalize(str(q.answer), q.qtype)
        if gold is None:
            continue
        item = EvalItem(
            item_id=f"{q.exam}-{q.year}-{q.exam_date or ''}-p{q.paper}-s{q.shift}-{q.subject}-{q.number:02d}",
            subject=q.subject,
            scheme=scheme,
            gold=gold,
            question_id=q.id,
        )
        jb_index = q.metadata.get("jeebench_index")
        if source in ("auto", "jeebench") and jb_index in jb:
            item.text, item.input_source = jb[jb_index]["question"], "jeebench_text"
        elif source == "pdf_text" or (source == "auto" and not q.needs_vision and q.text):
            item.text = q.text
            item.options = [Option(label=o["label"], text=o.get("text", "")) for o in q.options]
            item.input_source = "pdf_text"
        else:
            vlm = await transcribe(c, q)
            if "error" in vlm:
                log.warning("unreadable question", extra={"item": item.item_id, "error": vlm["error"]})
                item.text, item.input_source = "", "unreadable"
            else:
                item.text = vlm["text"] + (f"\nFigure: {vlm['diagram']}" if vlm.get("diagram") else "")
                item.options = [Option(**o) for o in vlm.get("options", [])]
                item.input_source = "vlm"
        items.append(item)
    return items


async def run(c: Container, name: str, items: list[EvalItem], config: SolveConfig, limit: int | None) -> int:
    dupes = [key for key, n in Counter(i.item_id for i in items).items() if n > 1]
    if dupes:  # results are keyed by (run, item_id): a duplicate would be silently dropped
        raise ValueError(f"duplicate eval item ids: {dupes}")
    st = c.settings
    llm = {
        "backend": st.llm_backend,
        "models": {
            "reader": st.reader_model,
            "classifier": st.classifier_model,
            "solver": st.solver_model,
            "maths": st.maths_model or st.solver_model,
            "physics": st.physics_model or st.solver_model,
            "chemistry": st.chemistry_model or st.solver_model,
            "verifier": st.verifier_model,
            "explainer": st.explainer_model,
        },
    }
    run_id = await c.evals.ensure_run(name, {"solve": config.model_dump(), "items": len(items), "llm": llm})
    done = await c.evals.done_items(run_id)
    todo = [i for i in items if i.item_id not in done][: limit or None]
    for n, item in enumerate(todo, 1):
        started = time.perf_counter()
        detail: dict[str, Any] = {"input": item.input_source}
        predicted, verified, solve_run_id, tokens = None, False, None, 0
        if item.text:
            req = SolveRequest(
                text=item.text,
                options=item.options,
                images_b64=item.images_b64,
                subject=item.subject,
                qtype=item.scheme.qtype,
                config=config,
                question_id=item.question_id,
            )
            try:
                res = await c.solver.solve(req)
            except ProviderUnavailableError:
                # Out of free quota or provider down: leave the item unscored so the run resumes it.
                log.warning("provider unavailable; stopping run", extra={"run": name, "done": n - 1})
                raise
            except Exception as exc:  # keep the run going; the item scores 0 and is visible in detail
                log.exception("solve failed", extra={"item": item.item_id})
                detail["error"] = repr(exc)[:500]
            else:
                predicted, verified, solve_run_id = res.answer, res.verified, res.run_id
                tokens = res.prompt_tokens + res.completion_tokens
                detail |= {
                    "attempts": [a.answer for a in res.attempts],
                    "independent": [v.independent_answer for v in res.verdicts],
                    "tool_calls": sum(len(a.tool_calls) for a in res.attempts),
                    "stop_reason": res.stop_reason,
                    "truncated": any(a.truncated for a in res.attempts),
                    "served": sorted({x for s in res.steps if s.served for x in s.served.split(",")}),
                }
                if res.explanation:
                    detail["citations"] = len(res.explanation.citations)
                    detail["citations_valid"] = sum(x.valid for x in res.explanation.citations)
        marks = score(predicted, item.gold, item.scheme)
        await c.evals.add_result(
            run_id,
            {
                "item_id": item.item_id,
                "question_id": item.question_id,
                "solve_run_id": solve_run_id,
                "subject": item.subject,
                "qtype": item.scheme.qtype.value,
                "predicted": predicted,
                "gold": item.gold,
                "verified": verified,
                "marks": marks,
                "max_marks": item.scheme.marks_correct,
                "seconds": round(time.perf_counter() - started, 1),
                "tokens": tokens,
                "detail": detail | {"marks_wrong": item.scheme.marks_wrong, "partial": item.scheme.partial},
            },
        )
        log.info(
            "eval item",
            extra={
                "run": name,
                "n": f"{n}/{len(todo)}",
                "item": item.item_id,
                "pred": predicted,
                "gold": item.gold,
                "marks": marks,
            },
        )
    return len(todo)


def _policy_marks(row: dict[str, Any], policy: str) -> float:
    if policy == "skip_unverified" and not row["verified"] and row["detail"].get("marks_wrong", 0) < 0:
        return 0.0
    return float(row["marks"])


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"items": 0}

    def block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        max_marks = sum(r["max_marks"] for r in subset)
        correct = sum(r["marks"] >= r["max_marks"] for r in subset)
        return {
            "items": len(subset),
            "score": round(sum(_policy_marks(r, "answer_all") for r in subset), 1),
            "score_skip_unverified": round(sum(_policy_marks(r, "skip_unverified") for r in subset), 1),
            "max": round(max_marks, 1),
            "accuracy": round(correct / len(subset), 3),
        }

    out: dict[str, Any] = {"overall": block(rows)}
    out["by_subject"] = {
        s: block([r for r in rows if r["subject"] == s]) for s in sorted({r["subject"] for r in rows})
    }
    out["by_qtype"] = {
        t: block([r for r in rows if r["qtype"] == t]) for t in sorted({r["qtype"] for r in rows})
    }
    verified = [r for r in rows if r["verified"]]
    unverified = [r for r in rows if not r["verified"]]
    out["verified_share"] = round(len(verified) / len(rows), 3)
    out["accuracy_when_verified"] = block(verified)["accuracy"] if verified else None
    out["accuracy_when_unverified"] = block(unverified)["accuracy"] if unverified else None
    out["seconds_p50"] = round(statistics.median(r["seconds"] for r in rows), 1)
    out["seconds_mean"] = round(statistics.mean(r["seconds"] for r in rows), 1)
    out["tokens_mean"] = round(statistics.mean(r["tokens"] for r in rows))
    out["inputs"] = dict(sorted(_count(r["detail"].get("input", "?") for r in rows).items()))
    served = [m for r in rows for m in r["detail"].get("served", [])]
    if served:  # questions each provider:model took part in
        out["served"] = dict(sorted(_count(served).items()))
    cites = [r["detail"] for r in rows if r["detail"].get("citations")]
    if cites:
        total = sum(d["citations"] for d in cites)
        out["citation_validity"] = round(sum(d["citations_valid"] for d in cites) / total, 3)
        out["citations"] = total
    return out


def _count(values: Any) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for v in values:
        counts[v] += 1
    return counts
