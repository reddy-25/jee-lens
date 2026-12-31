"""Orchestrator control flow with scripted models: retry on a failed verification, budgets, fallback."""

from app.agents.explainer import ExplainerAgent
from app.agents.reader import ReaderAgent, split_inline_options
from app.agents.researcher import ResearcherAgent
from app.agents.solver import SolverAgent, SolverProfile
from app.agents.verifier import VerifierAgent
from app.models.domain import QuestionType
from app.models.solve import SolveConfig, SolveRequest
from app.services.llm import ChatResult
from app.services.orchestrator import SolveService
from app.tools.base import ToolRegistry


class ScriptedLLM:
    """Returns the next scripted reply for the solver or the verifier, depending on the system prompt."""

    def __init__(self, solver: list[str], verifier: list[str]) -> None:
        self.replies = {"solver": list(solver), "verifier": list(verifier)}

    async def chat(self, model, messages, **kwargs):
        role = "verifier" if "independent examiner" in messages[0].content else "solver"
        reply = self.replies[role].pop(0)
        return ChatResult(model=model, content=reply, prompt_tokens=100, completion_tokens=50)


def _service(llm, max_resolves=2, token_budget=100_000):
    profile = SolverProfile("generalist", "m", "solve", ())
    return SolveService(
        ReaderAgent(llm, "vlm", "clf"),
        ResearcherAgent(search=None),  # type: ignore[arg-type]
        SolverAgent(llm, ToolRegistry([]), {}, profile, max_tokens=100, tool_rounds=0, tool_top_k=0),
        VerifierAgent(llm, "m", 100),
        ExplainerAgent(llm, "m", content=None),  # type: ignore[arg-type]
        runs=None,
        max_resolves=max_resolves,
        token_budget=token_budget,
        timeout_s=60,
    )


def _request():
    return SolveRequest(
        text="Pick one. (A) one (B) two (C) three (D) four",
        subject="maths",
        qtype=QuestionType.SINGLE,
        config=SolveConfig(use_rag=False, use_tools=False, explain=False),
    )


async def test_failed_verification_sends_the_solver_back_with_the_reason():
    llm = ScriptedLLM(solver=["FINAL: A", "FINAL: B"], verifier=["FINAL: B", "FINAL: B\nVERDICT: PASS"])
    result = await _service(llm).solve(_request())
    assert [a.answer for a in result.attempts] == ["A", "B"]
    assert result.attempts[1].feedback and "rejected" in result.attempts[1].feedback
    assert result.answer == "B" and result.verified and result.stop_reason == "verified"


async def test_exhausted_resolves_return_the_majority_answer_unverified():
    llm = ScriptedLLM(solver=["FINAL: A", "FINAL: C"], verifier=["FINAL: C", "FINAL: D"])
    result = await _service(llm, max_resolves=1).solve(_request())
    assert len(result.attempts) == 2
    assert result.answer == "C" and not result.verified
    assert result.stop_reason == "resolves_exhausted"


async def test_token_budget_stops_the_loop():
    llm = ScriptedLLM(solver=["FINAL: A", "FINAL: A"], verifier=["FINAL: B", "FINAL: B"])
    result = await _service(llm, token_budget=200).solve(_request())
    assert len(result.attempts) == 1 and not result.verified
    assert result.stop_reason == "token_budget"


def test_inline_options_are_split_off_the_stem():
    stem, options = split_inline_options("Range is (A) 20 (B) 20√3 (C) 40 (D) 40√3")
    assert stem == "Range is" and [o.text for o in options] == ["20", "20√3", "40", "40√3"]


class _SubjectSearch:
    """Every chunk in the 'textbook' is physics; filtered searches honour the subject."""

    async def search(self, query, filters=None, top_k=10, mode="hybrid"):  # type: ignore[no-untyped-def]
        from app.models.domain import ChunkKind, Citation, ScoredChunk, SearchResponse

        subject = getattr(filters, "subject", None)
        if subject not in (None, "physics"):
            return SearchResponse(query=query, took_ms=0, reranked=False, results=[])
        cite = Citation(
            doc_id="ncert-11-physics-p1-ch03", book_title=None, class_level=11, subject="physics",
            chapter_number=3, chapter_title=None, section=None, page_start=1, page_end=1,
            page_label_start=None, page_label_end=None, source_url="",
        )  # fmt: skip
        hits = [
            ScoredChunk(chunk_id=i, content="projectile", kind=ChunkKind.TEXT, heading=None, citation=cite)
            for i in range(top_k)
        ]
        return SearchResponse(query=query, took_ms=0, reranked=False, results=hits)


async def test_researcher_overrules_a_misclassified_subject_only_without_a_hint():
    import time

    from app.models.solve import ReadProblem, SolveState

    agent = ResearcherAgent(search=_SubjectSearch())  # type: ignore[arg-type]
    problem = ReadProblem(text="A ball is thrown at 20 m/s ...", subject="maths", qtype=QuestionType.SINGLE)

    def state(subject: str | None) -> SolveState:
        req = SolveRequest(text=problem.text, subject=subject)
        return SolveState(
            request=req, deadline=time.time() + 60, token_budget=10**6, max_resolves=0, problem=problem
        )

    update = await agent.run(state(None))
    assert update["problem"].subject == "physics" and update["evidence"]
    hinted = await agent.run(state("maths"))  # the caller said maths: keep it
    assert "problem" not in hinted
