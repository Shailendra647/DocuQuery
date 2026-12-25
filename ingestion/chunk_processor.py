"""Split extracted PDF pages into overlapping text chunks."""

from __future__ import annotations

from dataclasses import dataclass

from config import CHUNK_OVERLAP, CHUNK_SIZE
from ingestion.pdf_extractor import ExtractedDocument


@dataclass(frozen=True)
class TextChunk:
    """One overlapping text chunk with its source page numbers."""

    chunk_id: str
    text: str
    page_numbers: tuple[int, ...]
    start_char: int
    end_char: int
    document_id: str = ""
    file_name: str = ""


def _combine_pages(
    document: ExtractedDocument,
) -> tuple[str, list[tuple[int, int, int]]]:
    """Join page text and save the position of each page.

    Returns:
        combined_text: All page text joined with a blank line.
        page_spans: A list of (page_number, start, end) tuples.
    """
    parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    cursor = 0

    for page in document.pages:
        text = page.text.strip()
        if not text:
            continue

        if parts:
            separator = "\n\n"
            parts.append(separator)
            cursor += len(separator)

        start = cursor
        parts.append(text)
        cursor += len(text)
        page_spans.append((page.page_number, start, cursor))

    return "".join(parts), page_spans


def _get_page_numbers(
    start: int,
    end: int,
    page_spans: list[tuple[int, int, int]],
) -> tuple[int, ...]:
    """Return every page number whose span overlaps the range [start, end)."""
    numbers = [
        page_number
        for page_number, span_start, span_end in page_spans
        if span_start < end and span_end > start
    ]
    return tuple(numbers)


def chunk_document(
    document: ExtractedDocument,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    document_id: str = "",
    file_name: str = "",
) -> list[TextChunk]:
    """Split an extracted document into overlapping TextChunk objects."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    combined_text, page_spans = _combine_pages(document)
    if not combined_text.strip():
        return []

    chunks: list[TextChunk] = []
    step = chunk_size - overlap
    start = 0

    while start < len(combined_text):
        end = min(start + chunk_size, len(combined_text))
        chunk_text = combined_text[start:end].strip()

        if chunk_text:
            page_numbers = _get_page_numbers(start, end, page_spans)
            if page_numbers:
                chunk_number = len(chunks) + 1
                resolved_file_name = file_name or document.file_name
                chunks.append(
                    TextChunk(
                        chunk_id=f"chunk_{chunk_number:04d}",
                        text=chunk_text,
                        page_numbers=page_numbers,
                        start_char=start,
                        end_char=end,
                        document_id=document_id,
                        file_name=resolved_file_name,
                    )
                )

        if end == len(combined_text):
            break
        start += step

    return chunks
