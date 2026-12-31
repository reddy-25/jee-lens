import pytest

from app.pipeline.papers.vision import PageRead, assemble
from app.tools.base import Tool, ToolError, ToolRegistry
from app.tools.maths import sympy_tool


class KeywordEmbedder:
    """Deterministic stand-in for the embedding model: one dimension per keyword."""

    dim = 3
    KEYS = ("integral", "unit", "element")

    def _vec(self, text: str) -> list[float]:
        return [float(k in text.lower()) + 0.01 for k in self.KEYS]

    async def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    async def embed_query(self, text):
        return self._vec(text)


async def _ok(**_):
    return {"ok": True}


async def _fails(**_):
    raise ToolError("bad input")


def _tool(name: str, description: str, handler=_ok) -> Tool:
    return Tool(name, description, {"type": "object", "properties": {}}, handler)


async def test_selection_ranks_tools_by_embedding_similarity():
    registry = ToolRegistry(
        [
            _tool("sympy", "integral and algebra"),
            _tool("units", "unit conversion"),
            _tool("periodic", "element data"),
        ],
        KeywordEmbedder(),
    )
    assert [t.name for t in await registry.select("convert this unit please", 1)] == ["units"]
    assert [t.name for t in await registry.select("an element and a unit", 2)] == ["units", "periodic"] or [
        t.name for t in await registry.select("an element and a unit", 2)
    ] == ["periodic", "units"]


async def test_tool_errors_are_returned_to_the_model_not_raised():
    registry = ToolRegistry([_tool("broken", "x", _fails)])
    assert await registry.call("broken", {}) == {"error": "bad input"}
    assert "unknown tool" in (await registry.call("nope", {}))["error"]


async def test_sympy_tool_evaluates_and_blocks_python_escapes():
    tool = sympy_tool(timeout_s=20)
    out = await tool.handler(expression="integrate(x**3*exp(x), (x, 0, 1))")
    assert out["result"] == "6 - 2*E"
    with pytest.raises(ToolError, match="forbidden"):
        await tool.handler(expression="__import__('os').system('true')")


def test_vision_assembly_ignores_a_misread_page():
    # Page 2 holds only instructions, but the VLM "saw" a maths question 1 there.
    reads = [
        PageRead(
            1, subject="physics", questions=[{"number": "Q.1", "text": "Q1"}, {"number": "Q.2", "text": "Q2"}]
        ),
        PageRead(2, subject="maths", questions=[{"number": 1, "text": "invented"}]),
        PageRead(3, subject="physics", questions=[{"number": "Q3", "text": "Q3"}]),
    ]
    records = assemble(reads, ("physics", "chemistry", "maths"))
    assert [(r.subject, r.number, r.text) for r in records] == [
        ("physics", 1, "Q1"),
        ("physics", 2, "Q2"),
        ("physics", 3, "Q3"),
    ]


def test_vision_assembly_carries_subject_and_merges_continuations():
    scheme = [{"qtype": "single_correct", "full_marks": 3, "negative_marks": 1}]
    reads = [
        PageRead(
            1,
            subject="physics",
            sections=scheme,
            questions=[{"number": 1, "text": "Q1 starts", "options": []}],
        ),
        PageRead(
            2,
            questions=[
                {"number": 1, "text": "continues"},
                # the VLM sometimes returns options as plain strings
                {"number": 2, "text": "Q2", "options": ["(A) 1 m", "(B) 2 m", "C. 3 m", {"text": "4 m"}]},
            ],
        ),
        PageRead(3, questions=[{"number": 1, "text": "first chemistry question"}]),
    ]
    records = assemble(reads, ("physics", "chemistry", "maths"))
    assert [(r.subject, r.number) for r in records] == [("physics", 1), ("physics", 2), ("chemistry", 1)]
    assert records[0].text == "Q1 starts\ncontinues" and records[0].page_numbers == [1, 2]
    assert records[0].marks_wrong == -1.0
    assert [(o["label"], o["text"]) for o in records[1].options] == [
        ("A", "1 m"),
        ("B", "2 m"),
        ("C", "3 m"),
        ("D", "4 m"),
    ]
