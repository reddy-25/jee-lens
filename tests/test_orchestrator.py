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
