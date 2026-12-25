"""Tests for ingestion.pdf_extractor. No real PDF files are stored in the repo."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import pytest

from ingestion.pdf_extractor import (
    ExtractedDocument,
    PageText,
    PdfExtractionError,
    extract_pages,
)
from tests.helpers import build_pdf


def _write_pdf(tmp_path: Path, data: bytes, name: str = "sample.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_valid_pdf_extraction(tmp_path):
    path = _write_pdf(tmp_path, build_pdf(["Hello DocuQuery"]))

    document = extract_pages(path)

    assert document.file_name == "sample.pdf"
    assert document.page_count == 1
    assert document.pages[0].text == "Hello DocuQuery"
    assert document.skipped_pages == ()


def test_multiple_page_extraction(tmp_path):
    path = _write_pdf(
        tmp_path, build_pdf(["First page", "Second page", "Third page"])
    )

    document = extract_pages(path)

    assert document.page_count == 3
    assert [page.text for page in document.pages] == [
        "First page",
        "Second page",
        "Third page",
    ]


def test_empty_pdf(tmp_path):
    # A PDF with one blank page has no text to extract.
    path = _write_pdf(tmp_path, build_pdf([""]))

    with pytest.raises(PdfExtractionError) as error:
        extract_pages(path)

    message = str(error.value)
    assert "No text found in sample.pdf" in message
    assert "OCR" in message


def test_invalid_pdf(tmp_path):
    not_a_pdf = _write_pdf(tmp_path, b"this is plain text", "fake.pdf")
    with pytest.raises(PdfExtractionError) as error:
        extract_pages(not_a_pdf)
    assert "Cannot read PDF fake.pdf" in str(error.value)

    wrong_suffix = _write_pdf(tmp_path, b"hello", "notes.txt")
    with pytest.raises(PdfExtractionError, match="File is not a PDF"):
        extract_pages(wrong_suffix)

    missing = tmp_path / "missing.pdf"
    with pytest.raises(PdfExtractionError, match="File not found"):
        extract_pages(missing)


def test_corrupted_pdf(tmp_path):
    # Cut a valid PDF in half so the cross-reference data is broken.
    good = build_pdf(["Some text", "More text"])
    corrupted = _write_pdf(tmp_path, good[: len(good) // 2], "broken.pdf")

    with pytest.raises(PdfExtractionError) as error:
        extract_pages(corrupted)

    assert "broken.pdf" in str(error.value)


def test_page_numbering_preserved(tmp_path):
    path = _write_pdf(tmp_path, build_pdf(["Alpha", "Beta", "Gamma"]))

    document = extract_pages(path)

    assert [page.page_number for page in document.pages] == [1, 2, 3]
    assert [page.text for page in document.pages] == ["Alpha", "Beta", "Gamma"]


def test_failed_page_extraction_records_skipped_pages(tmp_path):
    class FakePage:
        def __init__(self, text: str | None = None, fail: bool = False) -> None:
            self._text = text
            self._fail = fail

        def extract_text(self) -> str | None:
            if self._fail:
                raise ValueError("broken page")
            return self._text

    class FakeReader:
        def __init__(self, path: str) -> None:
            self.is_encrypted = False
            self.pages = [
                FakePage("Alpha"),
                FakePage(fail=True),
                FakePage("Gamma"),
            ]

    path = _write_pdf(tmp_path, build_pdf(["placeholder"]))
    with patch("ingestion.pdf_extractor.PdfReader", FakeReader):
        document = extract_pages(path)

    assert document.page_count == 3
    assert [page.page_number for page in document.pages] == [1, 2, 3]
    assert [page.text for page in document.pages] == ["Alpha", "", "Gamma"]
    assert document.skipped_pages == (2,)

    class AllBrokenReader(FakeReader):
        def __init__(self, path: str) -> None:
            self.is_encrypted = False
            self.pages = [FakePage(fail=True), FakePage(fail=True)]

    with patch("ingestion.pdf_extractor.PdfReader", AllBrokenReader):
        with pytest.raises(PdfExtractionError, match="No text found"):
            extract_pages(path)


def test_extracted_document_structure(tmp_path):
    path = _write_pdf(tmp_path, build_pdf(["One", "Two"]))

    document = extract_pages(path)

    assert isinstance(document, ExtractedDocument)
    assert all(isinstance(page, PageText) for page in document.pages)
    assert document.full_text == "One\n\nTwo"

    # The structure must not carry hidden state or allow changes.
    with pytest.raises(FrozenInstanceError):
        document.file_name = "other.pdf"  # type: ignore[misc]

    # The default keeps old callers working.
    manual = ExtractedDocument(
        file_name="manual.pdf",
        page_count=2,
        pages=[PageText(1, "Hello"), PageText(2, "")],
    )
    assert manual.skipped_pages == ()
    assert manual.full_text == "Hello"
