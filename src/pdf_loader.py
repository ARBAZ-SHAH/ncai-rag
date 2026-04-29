from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


def load_pdf_pages(file: BinaryIO) -> list[PageText]:
    """Extract text from a PDF file-like object page by page."""
    try:
        reader = PdfReader(file)
    except PdfReadError as exc:
        raise ValueError("The uploaded file is not a readable PDF.") from exc

    pages: list[PageText] = []
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        pages.append(PageText(page_number=page_index, text=text.strip()))

    if not pages:
        raise ValueError("The PDF does not contain any pages.")

    return pages
