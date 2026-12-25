"""Store chunk vectors in a FAISS index and search them."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any
from dataclasses import dataclass

import faiss
import numpy as np

from config import TOP_K
from ingestion.chunk_processor import TextChunk
from retrieval.embedding_engine import (
    DEFAULT_TASK_TYPE,
    QUERY_TASK_TYPE,
    embed_text,
    embed_texts,
)


@dataclass(frozen=True)
class SearchResult:
    """One matching chunk with its similarity score."""

    chunk: TextChunk
    score: float
    document_id: str = ""
    file_name: str = ""


@dataclass
class SemanticIndex:
    """A FAISS index of chunk vectors and the chunks they come from."""

    chunks: list[TextChunk]
    faiss_index: faiss.IndexFlatIP
    document_id: str = ""
    file_name: str = ""

    def search(
        self,
        question: str = "",
        top_k: int = TOP_K,
        query_vector: Any = None,
    ) -> list[SearchResult]:
        """Return the best matching chunks for a question, best first."""
        if query_vector is None:
            if not isinstance(question, str) or not question.strip():
                raise ValueError("question must be a non-empty string.")
            vector = embed_text(
                question, task_type=QUERY_TASK_TYPE
            )
        else:
            vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        query = vector.reshape(1, -1)
        k = min(top_k, len(self.chunks))
        if k <= 0:
            return []
        scores, positions = self.faiss_index.search(query, k)
        results: list[SearchResult] = []
        for score, position in zip(scores[0], positions[0]):
            if int(position) < 0:
                continue
            chunk = self.chunks[int(position)]
            did = chunk.document_id or self.document_id
            fname = chunk.file_name or self.file_name
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=float(score),
                    document_id=did,
                    file_name=fname,
                )
            )
        return results


def build_index(
    chunks: Sequence[TextChunk],
    document_id: str = "",
    file_name: str = "",
) -> SemanticIndex:
    """Embed chunks and put their vectors in a FAISS inner-product index."""
    if not chunks:
        raise ValueError("There are no chunks to index.")
    if chunks is None:
        raise ValueError("There are no chunks to index.")

    vectors = embed_texts(
        [chunk.text for chunk in chunks], task_type=DEFAULT_TASK_TYPE
    )
    faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)

    resolved_document_id = document_id or getattr(chunks[0], "document_id", "")
    resolved_file_name = file_name or getattr(chunks[0], "file_name", "")
    return SemanticIndex(
        chunks=list(chunks),
        faiss_index=faiss_index,
        document_id=resolved_document_id,
        file_name=resolved_file_name,
    )


def search_indexes(
    indexes: Iterable[SemanticIndex],
    question: str,
    top_k: int = TOP_K,
    query_vector: Any = None,
) -> list[SearchResult]:
    """Search several indexes, merge by score, return the top chunks."""
    if query_vector is None:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        vector = embed_text(question, task_type=QUERY_TASK_TYPE)
    else:
        vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)

    collected: list[SearchResult] = []
    for index in indexes or []:
        if index is None:
            continue
        results = index.search(
            question=question,
            top_k=top_k,
            query_vector=vector,
        )
        collected.extend(results)

    collected.sort(key=lambda result: result.score, reverse=True)
    return collected[:top_k]


# Backward-friendly aliases.
search_multiple = search_indexes
merge_search_results = search_indexes
