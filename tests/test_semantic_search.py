"""Tests for retrieval.semantic_search. Embeddings are fake, FAISS is real."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from config import TOP_K
from ingestion.chunk_processor import TextChunk
from retrieval.semantic_search import (
    SearchResult,
    SemanticIndex,
    build_index,
)
from retrieval.embedding_engine import DEFAULT_TASK_TYPE, QUERY_TASK_TYPE
from tests.helpers import make_chunk


def _one_hot(index: int, value: float = 1.0) -> np.ndarray:
    vector = np.zeros(768, dtype=np.float32)
    vector[index] = value
    return vector


def _chunks() -> list[TextChunk]:
    return [
        make_chunk("chunk_0001", "Cats sleep a lot.", (1,), 0, 16),
        make_chunk("chunk_0002", "Dogs play in the park.", (2,), 17, 39),
        make_chunk("chunk_0003", "Cats like warm places.", (3, 4), 40, 62),
        make_chunk("chunk_0004", "The sky is blue.", (4,), 63, 79),
    ]


def _document_vectors(count: int) -> np.ndarray:
    return np.vstack([_one_hot(index) for index in range(count)])


def _query_vector() -> np.ndarray:
    raw = np.zeros(768, dtype=np.float32)
    raw[:4] = [0.2, 0.3, 0.9, 0.4]
    return raw / np.linalg.norm(raw)


def test_successful_index_construction(monkeypatch):
    chunks = _chunks()
    calls = []

    def fake_embed_texts(texts, *, task_type=DEFAULT_TASK_TYPE, settings=None):
        calls.append((list(texts), task_type))
        return _document_vectors(len(texts))

    monkeypatch.setattr("retrieval.semantic_search.embed_texts", fake_embed_texts)

    index = build_index(chunks)

    assert isinstance(index, SemanticIndex)
    assert index.chunks == chunks
    assert index.chunks is not chunks  # a separate list copy
    assert index.faiss_index.ntotal == 4
    assert index.faiss_index.d == 768
    assert calls == [
        ([chunk.text for chunk in chunks], DEFAULT_TASK_TYPE)
    ]


def test_search_returns_relevant_chunks_best_first(monkeypatch):
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_texts",
        lambda texts, **kwargs: _document_vectors(len(texts)),
    )
    query_calls = []

    def fake_embed_text(text, *, task_type=DEFAULT_TASK_TYPE, settings=None):
        query_calls.append((text, task_type))
        return _query_vector()

    monkeypatch.setattr("retrieval.semantic_search.embed_text", fake_embed_text)
    index = build_index(_chunks())

    results = index.search("Which animals like warm places?")

    assert query_calls == [
        ("Which animals like warm places?", QUERY_TASK_TYPE)
    ]
    assert [result.chunk.chunk_id for result in results[:2]] == [
        "chunk_0003",
        "chunk_0004",
    ]
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    query = _query_vector()
    assert np.isclose(scores[0], float(np.dot(query, _one_hot(2))))


def test_top_k_result_limit(monkeypatch):
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_texts",
        lambda texts, **kwargs: _document_vectors(len(texts)),
    )
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_text",
        lambda text, **kwargs: _query_vector(),
    )
    index = build_index(_chunks())

    limited = index.search("question", top_k=2)
    assert len(limited) == 2

    # The configured default is 5, but there are only four chunks.
    assert TOP_K == 5
    assert len(index.search("question")) == 4

    larger = index.search("question", top_k=10)
    assert len(larger) == 4


def test_search_result_structure(monkeypatch):
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_texts",
        lambda texts, **kwargs: _document_vectors(len(texts)),
    )
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_text",
        lambda text, **kwargs: _query_vector(),
    )
    chunks = _chunks()
    index = build_index(chunks)

    results = index.search("question", top_k=1)
    result = results[0]

    assert isinstance(result, SearchResult)
    assert result.chunk is chunks[2]
    assert isinstance(result.score, float)
    with pytest.raises(FrozenInstanceError):
        result.score = 0.0  # type: ignore[misc]


def test_empty_index():
    with pytest.raises(ValueError, match="There are no chunks to index"):
        build_index([])
    with pytest.raises(ValueError, match="There are no chunks to index"):
        build_index(None)  # type: ignore[arg-type]


def test_invalid_query(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-placeholder")
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_texts",
        lambda texts, **kwargs: _document_vectors(len(texts)),
    )
    index = build_index(_chunks())

    # The real embed_text checks the question before any network call.
    with pytest.raises(ValueError, match="non-empty string"):
        index.search("   ")
    with pytest.raises(ValueError, match="non-empty string"):
        index.search(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty string"):
        index.search(123)  # type: ignore[arg-type]


def test_invalid_chunk_input(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-placeholder")

    with pytest.raises(ValueError, match="There are no chunks to index"):
        build_index([])

    # A blank chunk is rejected by the real embed_texts before any network call.
    blank = make_chunk("chunk_0001", "   ", (1,), 0, 3)
    with pytest.raises(ValueError, match=r"texts\[0\] must be a non-empty string"):
        build_index([blank])


def test_page_metadata_preservation(monkeypatch):
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_texts",
        lambda texts, **kwargs: _document_vectors(len(texts)),
    )
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_text",
        lambda text, **kwargs: _query_vector(),
    )
    chunks = _chunks()
    chunks.append(
        make_chunk("chunk_0005", "No page known.", (), 80, 93)
    )
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_texts",
        lambda texts, **kwargs: _document_vectors(len(texts)),
    )
    index = build_index(chunks)

    results = index.search("question", top_k=5)
    by_id = {result.chunk.chunk_id: result.chunk for result in results}

    assert by_id["chunk_0003"].page_numbers == (3, 4)
    assert by_id["chunk_0002"].page_numbers == (2,)
    assert by_id["chunk_0005"].page_numbers == ()
    # Text and position values are unchanged.
    assert by_id["chunk_0001"].text == "Cats sleep a lot."
    assert by_id["chunk_0001"].start_char == 0
    assert by_id["chunk_0001"].end_char == 16


def test_search_indexes_uses_one_query_embedding(monkeypatch):
    from retrieval.semantic_search import search_indexes

    embed_calls = []

    def fake_embed_text(text, *, task_type=QUERY_TASK_TYPE, settings=None):
        embed_calls.append((text, task_type))
        return _query_vector()

    monkeypatch.setattr("retrieval.semantic_search.embed_text", fake_embed_text)
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_texts",
        lambda texts, **kwargs: _document_vectors(len(texts)),
    )

    chunks_a = _chunks()[:2]
    chunks_b = _chunks()[2:]
    # Tag chunks with distinct filenames.
    chunks_a = [
        TextChunk(
            chunk.chunk_id,
            chunk.text,
            chunk.page_numbers,
            chunk.start_char,
            chunk.end_char,
            document_id="doc-a",
            file_name="a.pdf",
        )
        for chunk in chunks_a
    ]
    chunks_b = [
        TextChunk(
            chunk.chunk_id,
            chunk.text,
            chunk.page_numbers,
            chunk.start_char,
            chunk.end_char,
            document_id="doc-b",
            file_name="b.pdf",
        )
        for chunk in chunks_b
    ]

    index_a = build_index(chunks_a, document_id="doc-a", file_name="a.pdf")
    index_b = build_index(chunks_b, document_id="doc-b", file_name="b.pdf")

    results = search_indexes([index_a, index_b], "question", top_k=3)

    assert len(embed_calls) == 1
    assert embed_calls[0] == ("question", QUERY_TASK_TYPE)
    assert len(results) == 3
    file_names = {result.file_name for result in results}
    assert file_names <= {"a.pdf", "b.pdf"}


def test_search_indexes_selected_only():
    # Smoke: empty selection returns no results without embedding.
    from retrieval.semantic_search import search_indexes

    assert search_indexes([], "question", query_vector=_query_vector()) == []
