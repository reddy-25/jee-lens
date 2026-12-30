"""PDF -> per-page text (+ optional page images) with PyMuPDF.

PyMuPDF over Docling/Marker for milestone 1: it is CPU-only, ~100x faster on a laptop and needs no model
downloads. Its weakness is math: equations come out as linearised Unicode rather than LaTeX. Equation-dense
pages are therefore also rendered as images so a VLM pass (milestone 2) can transcribe them, and so the
text-vs-page-image retrieval comparison has the images it needs.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pymupdf

from app.core.errors import ExtractionError
from app.pipeline.ingestion.text import normalize, printed_page_label


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    label: str | None
    text: str
    raw_text: str
    image_count: int
    jpeg: bytes | None
    error: str | None = None


def extract_pages(data: bytes, render_dpi: int | None = None, sort: bool = False) -> Iterator[ExtractedPage]:
    """sort=True returns reading order (needed for exam papers); raw_text keeps stream order."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ExtractionError(f"cannot open pdf: {exc}") from exc
    pymupdf.TOOLS.mupdf_display_errors(False)
    with doc:
        for index in range(doc.page_count):
            # Some published PDFs (e.g. NTA's browser-printed papers) have broken xrefs; keep going and
            # report unreadable pages instead of failing the whole document.
            try:
                page = doc.load_page(index)
                raw = page.get_text("text", sort=sort)
                text = normalize(raw)
                jpeg = None
                if render_dpi:
                    jpeg = page.get_pixmap(dpi=render_dpi).tobytes("jpeg", jpg_quality=70)
                yield ExtractedPage(
                    page_number=index + 1,
                    label=printed_page_label(text),
                    text=text,
                    raw_text=page.get_text("text") if sort else raw,
                    image_count=len(page.get_images(full=False)),
                    jpeg=jpeg,
                )
            except Exception as exc:
                yield ExtractedPage(index + 1, None, "", "", 0, None, error=str(exc)[:200])
