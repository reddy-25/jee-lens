"""Repository tests against a real Postgres + pgvector. Set JEE_TEST_DATABASE_URL to run them."""

import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from app.models.domain import (
    ChunkDraft,
    ChunkKind,
    DocumentStatus,
    QuestionRecord,
    QuestionType,
    SearchFilters,
)
from app.models.manifest import ManifestEntry
from app.repositories.postgres.content import PgChunkSearchRepository, PgContentRepository
from app.repositories.postgres.db import make_pool
from app.repositories.postgres.documents import PgDocumentRepository
from app.repositories.postgres.questions import PgQuestionRepository

DSN = os.environ.get("JEE_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="JEE_TEST_DATABASE_URL not set")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def migrated():
    env = {**os.environ, "JEE_DATABASE_URL": DSN or ""}
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, env=env, check=True)


@pytest.fixture
async def pool():
    p = make_pool(DSN or "", 1, 4)
    await p.open()
    async with p.connection() as conn:
        await conn.execute("TRUNCATE documents CASCADE")
    yield p
    await p.close()


def _vec(i: int) -> list[float]:
    v = [0.0] * 768
    v[i] = 1.0
    return v


def _entry(doc_id: str, chapter: int, **kw) -> ManifestEntry:
    return ManifestEntry.model_validate(
        {
            "doc_id": doc_id,
            "kind": "textbook_chapter",
            "exam": "ncert",
            "subject": "physics",
            "class_level": 11,
            "book_title": "Physics Part I",
            "part": 1,
            "chapter_number": chapter,
            "chapter_title": "Motion In A Plane",
            "source_url": "https://ncert.nic.in/textbook/pdf/keph1dd.zip",
            "s3_key": f"ncert/class-11/physics/part-1/ch-{chapter:02d}.pdf",
            "sha256": "c" * 64,
            "size_bytes": 100,
            "license": "(c) NCERT",
            "retrieved_at": date(2026, 12, 30),
        }
        | kw
    )


async def test_documents_chunks_and_hybrid_search(pool):
    docs = PgDocumentRepository(pool)
    content = PgContentRepository(pool)
    search = PgChunkSearchRepository(pool)

    doc = await docs.upsert_from_manifest(_entry("ncert-11-physics-p1-ch03", 3))
    again = await docs.upsert_from_manifest(_entry("ncert-11-physics-p1-ch03", 3, size_bytes=200))
    assert again.id == doc.id and again.size_bytes == 200

    chunks = [
        ChunkDraft(
            ordinal=0,
            kind=ChunkKind.TEXT,
            section_path=["3.6 Projectile Motion"],
            heading="3.6 Projectile Motion",
            page_start=4,
            page_end=5,
            page_label_start="30",
            page_label_end="31",
            content="A projectile follows a parabolic trajectory under gravity.",
        ),
        ChunkDraft(
            ordinal=1,
            kind=ChunkKind.WORKED_EXAMPLE,
            section_path=["3.7 Uniform Circular Motion"],
            heading="Example 3.5",
            page_start=6,
            page_end=6,
            content="Centripetal acceleration of a stone.",
        ),
        ChunkDraft(
            ordinal=2,
            kind=ChunkKind.TEXT,
            section_path=[],
            heading=None,
            page_start=7,
            page_end=7,
            content="Relative velocity in two dimensions.",
        ),
    ]
    assert await content.replace_chunks(doc.id, chunks, [_vec(0), _vec(1), _vec(2)]) == 3
    # Re-ingestion replaces rather than duplicates.
    assert await content.replace_chunks(doc.id, chunks, [_vec(0), _vec(1), _vec(2)]) == 3
    assert await content.count_chunks() == 3

    dense = await search.dense(_vec(1), SearchFilters(), 3)
    sparse = await search.sparse("what is the trajectory of a projectile", SearchFilters(), 3)
    hydrated = await search.hydrate(dense + sparse)
    assert hydrated[dense[0]].heading == "Example 3.5"
    top_sparse = hydrated[sparse[0]]
    assert top_sparse.citation.page_start == 4 and top_sparse.citation.page_label_start == "30"
    assert top_sparse.citation.chapter_number == 3
    assert top_sparse.citation.section == "3.6 Projectile Motion"

    assert await search.dense(_vec(1), SearchFilters(subject="chemistry"), 3) == []
    only_examples = await search.dense(_vec(0), SearchFilters(kind=ChunkKind.WORKED_EXAMPLE), 3)
    assert [hydrated[i].kind for i in only_examples] == [ChunkKind.WORKED_EXAMPLE]

    await docs.set_status(doc.id, DocumentStatus.INGESTED, sha256="c" * 64)
    listed = await docs.list(exam="ncert", status=DocumentStatus.INGESTED)
    assert [d.doc_id for d in listed] == ["ncert-11-physics-p1-ch03"]


async def test_questions_roundtrip(pool):
    docs = PgDocumentRepository(pool)
    questions = PgQuestionRepository(pool)
    paper = await docs.upsert_from_manifest(
        ManifestEntry.model_validate(
            {
                "doc_id": "jee-advanced-2099-p1",
                "kind": "question_paper",
                "exam": "jee_advanced",
                "year": 2099,
                "paper": 1,
                "subject": "mixed",
                "source_url": "https://jeeadv.ac.in/x.pdf",
                "s3_key": "jee-advanced/2099/paper-1/questions.pdf",
                "sha256": "d" * 64,
                "size_bytes": 1,
                "license": "(c) IITs",
                "retrieved_at": "2026-12-30",
            }
        )
    )
    records = [
        QuestionRecord(
            number=1,
            subject="maths",
            qtype=QuestionType.MULTI,
            marks_correct=4,
            marks_wrong=-2,
            partial_marking=True,
            options=[{"label": "A", "text": "2"}],
            answer="AC",
            answer_source="jeebench",
            page_numbers=[1],
        ),
        QuestionRecord(
            number=1, subject="physics", qtype=QuestionType.INTEGER, marks_correct=4, marks_wrong=0
        ),
    ]
    assert await questions.replace_for_document(paper, records) == 2
    assert await questions.replace_for_document(paper, records) == 2
    answered = await questions.list(exam="jee_advanced", year=2099, has_answer=True)
    assert [(q.subject, q.answer, q.marks_wrong) for q in answered] == [("maths", "AC", -2.0)]
    assert len(await questions.list(subject="physics")) == 1
    stats = await questions.stats()
    assert stats == [
        {"exam": "jee_advanced", "year": 2099, "questions": 2, "with_answer": 1, "needs_vision": 0}
    ]
