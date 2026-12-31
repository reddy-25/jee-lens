"""Models for the solve path: request, per-agent outputs, the LangGraph state and the result."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.models.domain import Citation, QuestionType

Subject = Literal["maths", "physics", "chemistry"]


class SolveConfig(BaseModel):
    """Switches used by the ablations in evals; the defaults are the full system."""

    use_rag: bool = True
    use_tools: bool = True
    specialists: bool = True
    verify: bool = True
    explain: bool = True
    think: bool = True
    tool_selection: Literal["embedding", "subject", "all"] = "embedding"
    max_resolves: int | None = Field(default=None, ge=0, le=3)


class Option(BaseModel):
    label: str
    text: str = ""


class SolveRequest(BaseModel):
    text: str | None = Field(default=None, max_length=20000)
    images_b64: list[str] = Field(default_factory=list, max_length=4)
    subject: Subject | None = None
    qtype: QuestionType | None = None
    options: list[Option] = Field(default_factory=list)
    config: SolveConfig = Field(default_factory=SolveConfig)
    question_id: UUID | None = None  # set by evals; links the run to a stored question


class ReadProblem(BaseModel):
    text: str
    options: list[Option] = Field(default_factory=list)
    qtype: QuestionType = QuestionType.SINGLE
    subject: Subject = "physics"
    chapter_guess: str | None = None
    diagram: str | None = None
    source: Literal["text", "vision"] = "text"


class Evidence(BaseModel):
    ref: int
    chunk_id: int
    heading: str | None
    content: str
    citation: Citation


class ToolTrace(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: str
    seconds: float


class Attempt(BaseModel):
    solver: str
    model: str
    answer: str | None
    raw_answer: str | None
    working: str
    tools_offered: list[str] = Field(default_factory=list)
    tool_calls: list[ToolTrace] = Field(default_factory=list)
    feedback: str | None = None
    truncated: bool = False


class Verdict(BaseModel):
    passed: bool
    reason: str
    independent_answer: str | None = None
    format_ok: bool = True


class CheckedCitation(BaseModel):
    ref: int
    quote: str
    valid: bool
    score: float
    citation: Citation | None = None
    page_number: int | None = None


class Explanation(BaseModel):
    text: str
    citations: list[CheckedCitation] = Field(default_factory=list)

    @property
    def valid_rate(self) -> float | None:
        if not self.citations:
            return None
        return sum(c.valid for c in self.citations) / len(self.citations)


class AgentStep(BaseModel):
    agent: str
    model: str | None = None
    served: str | None = None  # provider:model that answered (differs from model after a gateway fallback)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    summary: str = ""


class SolveState(BaseModel):
    """LangGraph state. List fields with operator.add accumulate across nodes."""

    request: SolveRequest
    deadline: float
    token_budget: int
    max_resolves: int
    problem: ReadProblem | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    attempts: Annotated[list[Attempt], operator.add] = Field(default_factory=list)
    verdicts: Annotated[list[Verdict], operator.add] = Field(default_factory=list)
    steps: Annotated[list[AgentStep], operator.add] = Field(default_factory=list)
    tokens_used: Annotated[int, operator.add] = 0
    explanation: Explanation | None = None
    final_answer: str | None = None
    verified: bool = False
    stop_reason: str | None = None
    error: str | None = None


class SolveResult(BaseModel):
    run_id: UUID | None = None
    problem: ReadProblem | None
    answer: str | None
    verified: bool
    stop_reason: str | None
    attempts: list[Attempt]
    verdicts: list[Verdict]
    evidence: list[Evidence]
    explanation: Explanation | None
    steps: list[AgentStep]
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    trace_id: str | None = None
    error: str | None = None
