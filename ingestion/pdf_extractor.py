"""Extract text from PDF files with pypdf."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PdfExtractionError(Exception):
    """Raise when a PDF cannot be read or gives no usable text."""


@dataclass(frozen=True)
class PageText:
    """Text of one PDF page. Page numbers start at 1."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """A PDF file after text extraction."""

    file_name: str
    page_count: int
    pages: list[PageText]
    skipped_pages: tuple[int, ...] = ()

    @property
    def full_text(self) -> str:
        """Join all page texts with a blank line between pages."""
        return "\n\n".join(page.text for page in self.pages if page.text)


_SPACES_RE = re.compile(r"[ \t\u00a0]+")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")


def _clean_text(raw_text: str) -> str:
    """Normalize line breaks and spaces in extracted text."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Join words that were split with a hyphen at a line end.
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MANY_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def _validate_path(file_path: str | Path) -> Path:
    """Check that the path is an existing PDF file."""
    path = Path(file_path).expanduser()
    if not path.exists():
        raise PdfExtractionError(f"File not found: {path}")
    if not path.is_file():
        raise PdfExtractionError(f"Path is not a file: {path}")
    if path.suffix.lower() != ".pdf":
        raise PdfExtractionError(f"File is not a PDF: {path.name}")
    return path


def extract_pages(file_path: str | Path) -> ExtractedDocument:
    """Read a PDF and return clean text for each page."""
    path = _validate_path(file_path)

    try:
        reader = PdfReader(str(path))

        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception:
                unlocked = 0
            if not unlocked:
                raise PdfExtractionError(
                    f"PDF is password protected: {path.name}"
                )

        pages: list[PageText] = []
        skipped_pages: list[int] = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                raw_text = page.extract_text() or ""
            except Exception:
                raw_text = ""
                skipped_pages.append(number)
            pages.append(
                PageText(page_number=number, text=_clean_text(raw_text))
            )

    except PdfExtractionError:
        raise
    except PdfReadError as exc:
        raise PdfExtractionError(
            f"Cannot read PDF {path.name}: {exc}"
        ) from exc
    except OSError as exc:
        raise PdfExtractionError(
            f"Cannot open file {path.name}: {exc}"
        ) from exc

    if not pages or not any(page.text for page in pages):
        raise PdfExtractionError(
            f"No text found in {path.name}. "
            "The PDF may be scanned and need OCR."
        )

    return ExtractedDocument(
        file_name=path.name,
        page_count=len(pages),
        pages=pages,
        skipped_pages=tuple(skipped_pages),
    )
