"""Tests for ingestion.chunk_processor."""

from __future__ import annotations

import pytest

from ingestion.chunk_processor import TextChunk, chunk_document
from ingestion.pdf_extractor import ExtractedDocument, PageText


def _document(pages: list[tuple[int, str]]) -> ExtractedDocument:
    return ExtractedDocument(
        file_name="sample.pdf",
        page_count=len(pages),
        pages=[PageText(number, text) for number, text in pages],
    )


def test_normal_text_chunking():
    text = "word " * 200  # 1000 characters
    chunks = chunk_document(_document([(1, text)]), chunk_size=300, overlap=50)

    assert len(chunks) == 4
    assert chunks[0].chunk_id == "chunk_0001"
    assert chunks[1].chunk_id == "chunk_0002"
    assert chunks[0].text == text[:300].strip()
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == 300
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)


def test_empty_document():
    assert chunk_document(_document([])) == []
    assert chunk_document(_document([(1, "")])) == []
    assert chunk_document(_document([(1, "   "), (2, "\n\n")])) == []


def test_short_document():
    chunks = chunk_document(_document([(1, "Hello")]))

    assert len(chunks) == 1
    assert chunks[0].text == "Hello"
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == 5
    assert chunks[0].page_numbers == (1,)


def test_large_document():
    text = "A" * 5000
    chunks = chunk_document(_document([(1, text)]), chunk_size=800, overlap=150)

    # Step size is 800 - 150 = 650.
    assert len(chunks) == 8
    assert [chunk.start_char for chunk in chunks] == [
        0,
        650,
        1300,
        1950,
        2600,
        3250,
        3900,
        4550,
    ]
    assert all(len(chunk.text) == 800 for chunk in chunks[:-1])
    assert chunks[-1].end_char == 5000
    assert chunks[-1].text == text[4550:5000]


def test_chunk_overlap():
    text = "A" * 2000
    chunks = chunk_document(_document([(1, text)]), chunk_size=500, overlap=100)

    assert chunks[1].start_char == 400
    assert chunks[0].text[-100:] == chunks[1].text[:100]
    for left, right in zip(chunks, chunks[1:]):
        assert right.start_char == left.end_char - 100


def test_page_number_preservation():
    pages = [
        (1, "A" * 500),
        (2, "B" * 500),
        (3, "C" * 500),
    ]
    chunks = chunk_document(_document(pages), chunk_size=400, overlap=50)

    assert chunks[0].page_numbers == (1,)
    assert chunks[-1].page_numbers == (3,)
    for chunk in chunks:
        for number in chunk.page_numbers:
            assert number in (1, 2, 3)
        # No chunk carries a page number twice.
        assert len(chunk.page_numbers) == len(set(chunk.page_numbers))


def test_chunks_spanning_multiple_pages():
    pages = [(1, "A" * 600), (2, "B" * 600)]
    chunks = chunk_document(_document(pages), chunk_size=800, overlap=150)

    assert len(chunks) == 2
    # The pages are joined with a blank line (two characters).
    assert chunks[0].text == "A" * 600 + "\n\n" + "B" * 198
    assert len(chunks[0].text) == 800
    assert chunks[0].page_numbers == (1, 2)
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == 800

    assert chunks[1].text == "B" * 552
    assert chunks[1].page_numbers == (2,)
    assert chunks[1].start_char == 650
    assert chunks[1].end_char == 1202


def test_empty_middle_page_is_not_listed():
    pages = [(1, "A" * 600), (2, "   "), (3, "C" * 600)]
    chunks = chunk_document(_document(pages), chunk_size=900, overlap=100)

    assert chunks[0].page_numbers == (1, 3)
    assert all(2 not in chunk.page_numbers for chunk in chunks)


def test_invalid_chunk_parameters():
    document = _document([(1, "Some text")])

    with pytest.raises(ValueError, match="chunk_size"):
        chunk_document(document, chunk_size=0)
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_document(document, chunk_size=-10)
    with pytest.raises(ValueError, match="overlap cannot be negative"):
        chunk_document(document, chunk_size=100, overlap=-1)
    with pytest.raises(ValueError, match="overlap must be smaller"):
        chunk_document(document, chunk_size=100, overlap=100)
    with pytest.raises(ValueError, match="overlap must be smaller"):
        chunk_document(document, chunk_size=100, overlap=150)
