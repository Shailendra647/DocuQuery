"""Small helpers shared by the test modules."""

from __future__ import annotations

from ingestion.chunk_processor import TextChunk
from retrieval.semantic_search import SearchResult


def build_pdf(pages: list[str]) -> bytes:
    """Build a small, valid PDF with one line of text per page."""
    if not pages:
        pages = [""]

    def escape(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    count = len(pages)
    kids = " ".join(f"{4 + 2 * index} 0 R" for index in range(count))
    objects: list[tuple[int, bytes]] = [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode()),
        (3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
    ]

    for index, text in enumerate(pages):
        content = f"BT /F1 12 Tf 72 720 Td ({escape(text)}) Tj ET".encode("latin-1")
        page_number = 4 + 2 * index
        content_number = 5 + 2 * index
        objects.append(
            (
                page_number,
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> "
                    f"/Contents {content_number} 0 R >>"
                ).encode(),
            )
        )
        objects.append(
            (
                content_number,
                (
                    b"<< /Length "
                    + str(len(content)).encode()
                    + b" >>\nstream\n"
                    + content
                    + b"\nendstream"
                ),
            )
        )

    objects.sort()
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for number, body in objects:
        offsets[number] = len(output)
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_position = len(output)
    highest = max(offsets)
    output += f"xref\n0 {highest + 1}\n".encode()
    output += b"0000000000 65535 f \n"
    for number in range(1, highest + 1):
        output += f"{offsets[number]:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {highest + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    ).encode()
    return bytes(output)


def make_chunk(
    chunk_id: str = "chunk_0001",
    text: str = "Sample text.",
    page_numbers: tuple[int, ...] = (1,),
    start_char: int = 0,
    end_char: int | None = None,
) -> TextChunk:
    """Build a TextChunk for tests that do not need real chunking."""
    if end_char is None:
        end_char = start_char + len(text)
    return TextChunk(
        chunk_id=chunk_id,
        text=text,
        page_numbers=page_numbers,
        start_char=start_char,
        end_char=end_char,
    )


def make_result(
    chunk: TextChunk | None = None, score: float = 0.9
) -> SearchResult:
    """Build a SearchResult from a chunk or from a default chunk."""
    return SearchResult(chunk=chunk or make_chunk(), score=score)
