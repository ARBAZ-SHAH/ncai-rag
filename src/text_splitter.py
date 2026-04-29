from __future__ import annotations

from dataclasses import dataclass
import re

from .pdf_loader import PageText


@dataclass(frozen=True)
class TextChunk:
    chunk_id: int
    page_number: int
    text: str
    start_char: int
    end_char: int


def _normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_pages_into_chunks(
    pages: list[PageText],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[TextChunk]:
    """Create overlapping text chunks while keeping page metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    chunks: list[TextChunk] = []
    chunk_id = 1

    for page in pages:
        text = _normalize_text(page.text)
        if not text:
            continue

        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + chunk_size, text_length)

            if end < text_length:
                search_start = start + int(chunk_size * 0.7)
                boundary = text.rfind(" ", search_start, end)
                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        page_number=page.page_number,
                        text=chunk_text,
                        start_char=start,
                        end_char=end,
                    )
                )
                chunk_id += 1

            if end >= text_length:
                break

            start = max(end - overlap, 0)

    return chunks
