from app.models.domain import ChunkKind, PageText
from app.pipeline.ingestion.chunker import NcertChunker

FILLER = "The quantity is defined so that the comparison with a standard unit stays consistent. " * 6


def _pages() -> list[PageText]:
    return [
        PageText(
            page_number=1,
            page_label="27",
            text=f"CHAPTER THREE\nMOTION IN A PLANE\n3.1 INTRODUCTION\n{FILLER}",
        ),
        PageText(
            page_number=2,
            page_label="28",
            text=f"PHYSICS\n28\n{FILLER}\n3.2 SCALARS AND VECTORS\n{FILLER}\nExample 3.1 A ball is thrown.",
        ),
        PageText(
            page_number=3,
            page_label="29",
            text="MOTION IN A PLANE\n29\nAnswer The range is 20 m. ⊳\n"
            + FILLER
            + "\nEXERCISES\n3.1 State why.",
        ),
    ]


def test_chunks_keep_page_numbers_and_labels():
    chunks = NcertChunker(target_chars=600, max_chars=1200).chunk(
        _pages(), chapter_number=3, drop_headers={"PHYSICS", "MOTION IN A PLANE"}
    )
    assert chunks, "expected chunks"
    for c in chunks:
        assert 1 <= c.page_start <= c.page_end <= 3
        assert c.page_label_start == str(26 + c.page_start)
        assert c.page_label_end == str(26 + c.page_end)

    example = next(c for c in chunks if c.kind is ChunkKind.WORKED_EXAMPLE)
    # The worked example starts on page 2 and its answer is on page 3.
    assert (example.page_start, example.page_end) == (2, 3)
    assert "range is 20 m" in example.content
    assert example.section_path == ["3.2 SCALARS AND VECTORS"]

    exercise = next(c for c in chunks if c.kind is ChunkKind.EXERCISE)
    assert exercise.page_start == 3

    # Running headers ("PHYSICS", the chapter title, bare page numbers) never leak into content.
    assert not any(c.content.startswith(("PHYSICS", "28", "MOTION IN A PLANE\n29")) for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_section_numbers_from_other_chapters_are_not_headings():
    pages = [PageText(page_number=1, text=f"4.2 SOMETHING ELSE ENTIRELY\n{FILLER}")]
    chunks = NcertChunker(600, 1200).chunk(pages, chapter_number=3)
    assert all(c.heading != "4.2 SOMETHING ELSE ENTIRELY" for c in chunks)


def test_contents_sidebar_and_numbered_body_lines_are_not_headings():
    first = f"3.1 INTRODUCTION\n{FILLER}\nSummary\nExercises\n3.10 Uniform circular motion\n{FILLER}"
    second = f"3.0 m. The length of each side is a scalar\n{FILLER}\n3.2 SCALARS AND VECTORS\n{FILLER}"
    pages = [PageText(page_number=1, text=first), PageText(page_number=2, text=second)]
    chunks = NcertChunker(600, 1200).chunk(pages, chapter_number=3)
    assert {c.heading for c in chunks} == {"3.1 INTRODUCTION", "3.2 SCALARS AND VECTORS"}
    assert all(c.kind is ChunkKind.TEXT for c in chunks)
