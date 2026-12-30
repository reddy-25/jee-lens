"""Fetch the corpus from official sources, store it in S3 (MinIO) and write corpus/manifest.json.

Sequential, resumable, and idempotent: files already cached are not re-downloaded and objects whose
stored sha256 matches are not re-uploaded.
"""

from __future__ import annotations

import argparse
import json
import logging
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf
import yaml

from app.corpus.download import CachedOnly, Downloader, make_client, sha256_file
from app.models.manifest import DocKind, Exam, Manifest, ManifestEntry, Subject
from app.pipeline.ingestion.text import parse_chapter_heading
from app.services.storage import ObjectStore

log = logging.getLogger(__name__)

SOURCES = ("ncert", "jee_advanced", "jee_main", "jeebench")


@dataclass(frozen=True)
class LocalDoc:
    path: Path
    entry: dict[str, Any]


def _pdf_info(path: Path) -> tuple[int, str]:
    with pymupdf.open(path) as doc:
        first = doc[0].get_text() if doc.page_count else ""
        return doc.page_count, first


def _ncert_member_kind(code: str, member: str) -> tuple[DocKind, int | None]:
    stem = Path(member).stem
    suffix = stem[len(code) :]
    if suffix.isdigit():
        return DocKind.TEXTBOOK_CHAPTER, int(suffix)
    if suffix == "ps":
        return DocKind.TEXTBOOK_FRONTMATTER, None
    if suffix == "an":
        return DocKind.TEXTBOOK_ANSWERS, None
    return DocKind.TEXTBOOK_APPENDIX, None


class CorpusFetcher:
    def __init__(
        self,
        downloader: Downloader | CachedOnly,
        store: ObjectStore | None,
        cache_dir: Path,
        sources: dict[str, Any],
    ) -> None:
        self._dl = downloader
        self._store = store
        self._cache = cache_dir
        self._sources = sources
        self.missing: list[str] = []
        self.warnings: list[str] = []

    def _ncert(self) -> list[LocalDoc]:
        docs: list[LocalDoc] = []
        for book in self._sources["ncert_books"]:
            code: str = book["code"]
            try:
                archive = self._dl.fetch(book["url"], self._cache / "raw" / "ncert" / f"{code}dd.zip")
            except Exception as exc:
                self.missing.append(f"ncert {code}: {exc}")
                continue
            out_dir = self._cache / "extracted" / "ncert" / code
            out_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as zf:
                members = sorted(n for n in zf.namelist() if n.lower().endswith(".pdf"))
                for member in members:
                    target = out_dir / Path(member).name
                    if not target.exists():
                        target.write_bytes(zf.read(member))
                    docs.append(self._ncert_doc(book, member, target))
        return docs

    def _ncert_doc(self, book: dict[str, Any], member: str, path: Path) -> LocalDoc:
        code: str = book["code"]
        kind, index = _ncert_member_kind(code, member)
        pages, first = _pdf_info(path)
        cls, subject, part = book["class_level"], book["subject"], book["part"]
        prefix = f"ncert/class-{cls}/{subject}" + (f"/part-{part}" if part else "")
        id_prefix = f"ncert-{cls}-{subject}" + (f"-p{part}" if part else "")
        entry: dict[str, Any] = {
            "kind": kind,
            "exam": Exam.NCERT,
            "subject": subject,
            "class_level": cls,
            "book_title": book["title"],
            "book_code": code,
            "part": part,
            "source_url": book["url"],
            "source_member": member,
            "license": book["license"],
            "page_count": pages,
        }
        if kind is DocKind.TEXTBOOK_CHAPTER:
            assert index is not None
            chapters: list[str] = book["chapters"]
            if index > len(chapters):
                raise ValueError(f"{member}: chapter file {index} beyond the {len(chapters)} listed titles")
            number = book["first_chapter"] + index - 1
            title = chapters[index - 1]
            printed, _ = parse_chapter_heading(first)
            if printed is not None and printed != number:
                self.warnings.append(f"{member}: printed chapter {printed} != expected {number}")
            entry |= {"chapter_number": number, "chapter_title": title}
            entry |= {"doc_id": f"{id_prefix}-ch{number:02d}", "s3_key": f"{prefix}/ch-{number:02d}.pdf"}
        else:
            name = {
                DocKind.TEXTBOOK_FRONTMATTER: "frontmatter",
                DocKind.TEXTBOOK_ANSWERS: "answers",
            }.get(kind, Path(member).stem[len(code) :])
            entry |= {"doc_id": f"{id_prefix}-{name}", "s3_key": f"{prefix}/{name}.pdf"}
        return LocalDoc(path, entry)

    def _jee_advanced(self) -> list[LocalDoc]:
        docs = []
        for p in self._sources["jee_advanced_papers"]:
            year, paper = p["year"], p["paper"]
            dest = self._cache / "raw" / "jee-advanced" / f"{year}_{paper}.pdf"
            try:
                self._dl.fetch(p["url"], dest)
            except Exception as exc:
                self.missing.append(f"jee_advanced {year} paper {paper}: {exc}")
                continue
            pages, _ = _pdf_info(dest)
            entry = {
                "doc_id": f"jee-advanced-{year}-p{paper}",
                "kind": DocKind.QUESTION_PAPER,
                "exam": Exam.JEE_ADVANCED,
                "year": year,
                "paper": paper,
                "language": p["language"],
                "subject": Subject.MIXED,
                "source_url": p["url"],
                "s3_key": f"jee-advanced/{year}/paper-{paper}/questions.pdf",
                "license": p["license"],
                "page_count": pages,
            }
            docs.append(LocalDoc(dest, entry))
        return docs

    def _jee_main(self) -> list[LocalDoc]:
        docs = []
        for p in self._sources["jee_main_papers"]:
            d: date = p["exam_date"]
            session, shift = p["session"], p["shift"]
            dest = self._cache / "raw" / "jee-main" / f"{d.isoformat()}_s{shift}.pdf"
            try:
                self._dl.fetch(p["url"], dest)
            except Exception as exc:
                self.missing.append(f"jee_main {d} shift {shift}: {exc}")
                continue
            pages, _ = _pdf_info(dest)
            entry = {
                "doc_id": f"jee-main-{d.isoformat()}-s{shift}",
                "kind": DocKind.QUESTION_PAPER,
                "exam": Exam.JEE_MAIN,
                "year": d.year,
                "session": session,
                "shift": shift,
                "paper": 1,
                "exam_date": d,
                "language": p["language"],
                "subject": Subject.MIXED,
                "source_url": p["url"],
                "s3_key": f"jee-main/{d.year}/session-{session}/{d.isoformat()}-shift-{shift}/questions.pdf",
                "license": p["license"],
                "page_count": pages,
            }
            docs.append(LocalDoc(dest, entry))
        for k in self._sources["jee_main_keys"]:
            year, session = k["year"], k["session"]
            dest = self._cache / "raw" / "jee-main" / f"key_{year}_s{session}.pdf"
            try:
                self._dl.fetch(k["url"], dest)
            except Exception as exc:
                self.missing.append(f"jee_main key {year} session {session}: {exc}")
                continue
            pages, _ = _pdf_info(dest)
            entry = {
                "doc_id": f"jee-main-{year}-session-{session}-key",
                "kind": DocKind.ANSWER_KEY,
                "exam": Exam.JEE_MAIN,
                "year": year,
                "session": session,
                "paper": 1,
                "subject": Subject.MIXED,
                "source_url": k["url"],
                "s3_key": f"jee-main/{year}/session-{session}/final-answer-key.pdf",
                "license": k["license"],
                "page_count": pages,
            }
            docs.append(LocalDoc(dest, entry))
        return docs

    def _jeebench(self) -> list[LocalDoc]:
        src = self._sources["jeebench"]
        dest = self._cache / "raw" / "jeebench" / "data.zip"
        try:
            self._dl.fetch(src["url"], dest)
        except Exception as exc:
            self.missing.append(f"jeebench: {exc}")
            return []
        entry = {
            "doc_id": "jeebench-data",
            "kind": DocKind.DATASET,
            "exam": Exam.JEEBENCH,
            "subject": Subject.MIXED,
            "source_url": src["url"],
            "s3_key": "jeebench/data.zip",
            "content_type": "application/zip",
            "license": src["license"],
        }
        return [LocalDoc(dest, entry)]

    def run(self, only: tuple[str, ...], previous: Manifest | None) -> Manifest:
        handlers = {
            "ncert": self._ncert,
            "jee_advanced": self._jee_advanced,
            "jee_main": self._jee_main,
            "jeebench": self._jeebench,
        }
        prev = {d.doc_id: d for d in previous.documents} if previous else {}
        entries: dict[str, ManifestEntry] = {}
        # Keep entries for sources not fetched in this run so partial runs don't shrink the manifest.
        for d in prev.values():
            if d.exam.value not in only:
                entries[d.doc_id] = d
        if self._store:
            self._store.ensure_bucket()
        for name in only:
            for doc in handlers[name]():
                sha = sha256_file(doc.path)
                old = prev.get(doc.entry["doc_id"])
                retrieved = old.retrieved_at if old and old.sha256 == sha else date.today()
                entry = ManifestEntry(
                    **doc.entry, sha256=sha, size_bytes=doc.path.stat().st_size, retrieved_at=retrieved
                )
                if self._store and self._store.sha256_of(entry.s3_key) != sha:
                    self._store.put_file(entry.s3_key, doc.path, sha, entry.content_type)
                    log.info("uploaded", extra={"key": entry.s3_key})
                entries[entry.doc_id] = entry
        ordered = sorted(entries.values(), key=lambda e: (e.exam.value, e.s3_key))
        return Manifest(generated_at=date.today(), documents=ordered)


def load_manifest(path: Path) -> Manifest | None:
    if not path.exists():
        return None
    return Manifest.model_validate_json(path.read_text())


def write_manifest(manifest: Manifest, path: Path) -> None:
    data = manifest.model_dump(mode="json", exclude_none=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    from app.core.config import get_settings
    from app.core.logging import configure_logging
    from app.services.storage import MinioStore

    parser = argparse.ArgumentParser(description="Fetch the JEE Lens corpus from official sources")
    parser.add_argument("--only", default=",".join(SOURCES), help=f"comma list of {SOURCES}")
    parser.add_argument("--no-upload", action="store_true", help="download and hash only, skip S3")
    parser.add_argument("--offline", action="store_true", help="use only files already in the cache")
    args = parser.parse_args(argv)
    only = tuple(s for s in args.only.split(",") if s)
    if bad := [s for s in only if s not in SOURCES]:
        parser.error(f"unknown sources {bad}")

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=False)
    corpus = settings.corpus_dir
    sources = yaml.safe_load((corpus / "sources.yaml").read_text())
    client = make_client([corpus / "certs" / "isrg-root-ye.pem"])
    store = None if args.no_upload else MinioStore.from_settings(settings)
    downloader = CachedOnly() if args.offline else Downloader(client)
    fetcher = CorpusFetcher(downloader, store, settings.cache_dir, sources)
    manifest_path = corpus / "manifest.json"
    manifest = fetcher.run(only, load_manifest(manifest_path))
    write_manifest(manifest, manifest_path)
    report = {"sources": list(only), "missing": sorted(fetcher.missing), "warnings": fetcher.warnings}
    (settings.cache_dir / f"fetch-report-{'-'.join(only)}.json").write_text(json.dumps(report, indent=1))
    for w in fetcher.warnings:
        log.warning(w)
    log.info(
        "manifest written: %d documents, %d missing, %d warnings",
        len(manifest.documents),
        len(fetcher.missing),
        len(fetcher.warnings),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
