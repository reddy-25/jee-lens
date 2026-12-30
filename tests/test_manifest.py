import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.models.manifest import DocKind, Manifest, ManifestEntry

MANIFEST = Path(__file__).resolve().parents[1] / "corpus" / "manifest.json"


def _chapter(**overrides):
    data = {
        "doc_id": "ncert-11-physics-p1-ch03",
        "kind": "textbook_chapter",
        "exam": "ncert",
        "subject": "physics",
        "class_level": 11,
        "book_title": "Physics Part I",
        "part": 1,
        "chapter_number": 3,
        "chapter_title": "Motion In A Plane",
        "source_url": "https://ncert.nic.in/textbook/pdf/keph1dd.zip",
        "s3_key": "ncert/class-11/physics/part-1/ch-03.pdf",
        "sha256": "a" * 64,
        "size_bytes": 10,
        "license": "(c) NCERT",
        "retrieved_at": "2026-12-30",
    }
    return data | overrides


def test_valid_chapter_entry():
    entry = ManifestEntry.model_validate(_chapter())
    assert entry.kind is DocKind.TEXTBOOK_CHAPTER


@pytest.mark.parametrize(
    "overrides",
    [
        {"sha256": "XYZ"},
        {"chapter_number": None},
        {"class_level": 10},
        {"s3_key": "../etc/passwd"},
        {"unknown_field": 1},
    ],
)
def test_invalid_entries_rejected(overrides):
    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(_chapter(**overrides))


def test_exam_papers_need_exam_metadata():
    paper = {
        "doc_id": "jee-main-2025-01-28-s1",
        "kind": "question_paper",
        "exam": "jee_main",
        "year": 2025,
        "session": 1,
        "source_url": "https://example.org/x.pdf",
        "s3_key": "jee-main/2025/session-1/2025-01-28-shift-1/questions.pdf",
        "sha256": "b" * 64,
        "size_bytes": 10,
        "license": "(c) NTA",
        "retrieved_at": "2026-12-30",
    }
    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(paper)
    ManifestEntry.model_validate(paper | {"shift": 1, "exam_date": "2025-01-28"})


def test_duplicate_ids_rejected():
    e = ManifestEntry.model_validate(_chapter())
    with pytest.raises(ValidationError):
        Manifest(generated_at=date(2026, 12, 30), documents=[e, e])


@pytest.mark.skipif(not MANIFEST.exists(), reason="corpus/manifest.json not generated")
def test_committed_manifest_is_valid():
    manifest = Manifest.model_validate(json.loads(MANIFEST.read_text()))
    assert manifest.documents
