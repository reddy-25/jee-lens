"""Reader: photo or text in, a structured problem out (design §2.7).

Images go to the VLM with a strict JSON schema; invalid output gets one repair retry, then the solve
fails with "couldn't read". Text with subject and type hints (eval inputs) needs no model call; text
without hints is classified by a small fast model.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import time
from typing import Any

from pydantic import BaseModel, ValidationError

from app.agents import prompts
from app.agents.base import step, tokens
from app.models.domain import QuestionType
from app.models.solve import Option, ReadProblem, SolveState
from app.pipeline.solve.jsontext import json_object
from app.services.llm import LLM, NO_THINK, ChatResult, Message


class _VisionOut(BaseModel):
    text: str
    options: list[Option] = []
    diagram: str = ""
    subject: str = ""
    qtype: str = ""


class _ClassifyOut(BaseModel):
    subject: str
    qtype: str
    chapter_guess: str = ""


_CLASSIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subject": {"type": "string", "enum": ["maths", "physics", "chemistry"]},
        "qtype": {"type": "string", "enum": [q.value for q in QuestionType]},
        "chapter_guess": {"type": "string"},
    },
    "required": ["subject", "qtype", "chapter_guess"],
}

_INLINE_OPTION = re.compile(r"(?:^|\s)\(([A-D])\)\s*")


class ReaderError(Exception):
    pass


def split_inline_options(text: str) -> tuple[str, list[Option]]:
    marks = list(_INLINE_OPTION.finditer(text))
    labels = [m.group(1) for m in marks]
    if labels[:4] != ["A", "B", "C", "D"]:
        return text, []
    marks = marks[:4]
    options = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        options.append(Option(label=m.group(1), text=" ".join(text[m.end() : end].split())))
    return text[: marks[0].start()].strip(), options


class ReaderAgent:
    name = "reader"

    def __init__(self, llm: LLM, vision_model: str, classifier_model: str) -> None:
        self._llm = llm
        self._vision_model = vision_model
        self._classifier_model = classifier_model

    async def run(self, state: SolveState) -> dict[str, Any]:
        started = time.perf_counter()
        req = state.request
        results: list[ChatResult] = []
        try:
            seen = None
            if req.images_b64:
                seen = await self._read_images(req.images_b64, results)
                text, options, diagram = seen.text, seen.options, seen.diagram
                source = "vision"
            elif req.text:
                text, options = (req.text, req.options) if req.options else split_inline_options(req.text)
                diagram, source = "", "text"
            else:
                raise ReaderError("request has neither text nor image")
            subject, qtype, chapter = req.subject, req.qtype, None
            if seen is not None:
                subject = subject or (_subject(seen.subject) if seen.subject else None)
                qtype = qtype or (_qtype(seen.qtype, options) if seen.qtype else None)
            if subject is None or qtype is None:
                c = await self._classify(text, options, results)
                subject = subject or _subject(c.subject)
                qtype = qtype or _qtype(c.qtype, options)
                chapter = c.chapter_guess or None
        except ReaderError as exc:
            return {
                "error": f"couldn't read the question: {exc}",
                "stop_reason": "unreadable",
                "steps": [step(self.name, results, str(exc), started)],
                "tokens_used": tokens(results),
            }
        problem = ReadProblem(
            text=text,
            options=options,
            qtype=qtype,
            subject=subject,
            chapter_guess=chapter,
            diagram=diagram or None,
            source=source,
        )
        summary = f"{source}: {subject}/{qtype.value}, {len(options)} options, {len(text)} chars"
        return {
            "problem": problem,
            "steps": [step(self.name, results, summary, started)],
            "tokens_used": tokens(results),
        }

    async def _read_images(self, images_b64: list[str], results: list[ChatResult]) -> _VisionOut:
        try:
            images = [base64.b64decode(i, validate=True) for i in images_b64]
        except (binascii.Error, ValueError) as exc:
            raise ReaderError("image is not valid base64") from exc
        messages = [Message("user", prompts.READER_VISION, images=images)]
        # qwen3-vl thinks for ~3k tokens before transcribing, and Ollama's JSON-schema mode breaks when
        # it does. Prefilling an empty think block plus the start of the JSON object skips the thinking
        # (~6x faster, same transcription quality on our sample) and keeps the output on the schema.
        prefix = '{"text": "'
        for _ in range(2):  # one repair retry on invalid JSON
            res = await self._llm.chat(
                self._vision_model, messages, temperature=0.0, max_tokens=2048, prefill=NO_THINK + prefix
            )
            results.append(res)
            try:
                # Hosted APIs ignore the prefill and return the whole object.
                raw = res.content if '"text"' in res.content[:60] else prefix + res.content
                out = _VisionOut.model_validate(json.loads(json_object(raw)))
            except (json.JSONDecodeError, ValidationError) as exc:
                messages = [
                    *messages,
                    Message("assistant", res.content[:4000]),
                    Message(
                        "user",
                        f"That was not valid JSON for the schema ({exc!s:.200}). Return only the JSON.",
                    ),
                ]
                continue
            if not out.text.strip():
                raise ReaderError("no question text found in the image")
            options = [Option(label=o.label.strip("() .").upper()[:1], text=o.text) for o in out.options]
            out.options = [o for o in options if o.label in "ABCD"]
            out.text, out.diagram = out.text.strip(), out.diagram.strip()
            return out
        raise ReaderError("vision model returned invalid JSON twice")

    async def _classify(self, text: str, options: list[Option], results: list[ChatResult]) -> _ClassifyOut:
        body = text + ("\n" + "\n".join(f"({o.label}) {o.text}" for o in options) if options else "")
        res = await self._llm.chat(
            self._classifier_model,
            [Message("system", prompts.READER_CLASSIFY), Message("user", body[:6000])],
            json_schema=_CLASSIFY_SCHEMA,
            temperature=0.0,
            max_tokens=200,
            prefill=NO_THINK,
        )
        results.append(res)
        try:
            return _ClassifyOut.model_validate(json.loads(res.content))
        except (json.JSONDecodeError, ValidationError):
            return _ClassifyOut(subject="physics", qtype="single_correct" if options else "numerical")


def _subject(value: str) -> Any:
    return value if value in ("maths", "physics", "chemistry") else "physics"


def _qtype(value: str, options: list[Option]) -> QuestionType:
    try:
        qtype = QuestionType(value)
    except ValueError:
        return QuestionType.SINGLE if options else QuestionType.NUMERICAL
    # A question with four options cannot be integer/numerical, and one without options cannot be MCQ.
    if options and qtype in (QuestionType.INTEGER, QuestionType.NUMERICAL):
        return QuestionType.SINGLE
    if not options and qtype in (QuestionType.SINGLE, QuestionType.MULTI, QuestionType.MATRIX_MATCH):
        return QuestionType.NUMERICAL
    return qtype
