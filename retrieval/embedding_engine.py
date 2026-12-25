"""Create text embeddings with the Google Gemini API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import requests

from config import EmbeddingSettings, get_embedding_settings

DEFAULT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"


class EmbeddingError(Exception):
    """Base error for all embedding problems."""


class MissingAPIKeyError(EmbeddingError):
    """The embedding API key is not set."""


class EmbeddingAPIError(EmbeddingError):
    """The API returned an error status or no response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class EmbeddingResponseError(EmbeddingError):
    """The API response has a bad shape, type or vector size."""


def _clean_text(text: str, label: str = "text") -> str:
    """Return stripped text. Raise ValueError for a non-string or empty text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{label} must be a non-empty string.")
    return text.strip()


def _require_api_key(settings: EmbeddingSettings) -> str:
    """Return the key or raise. The key value is never logged."""
    key = settings.api_key
    if not key:
        raise MissingAPIKeyError(
            f"{settings.api_key_env} is not set. "
            "Add it to Project Secrets or the environment."
        )
    return key


def _build_request(
    text: str, settings: EmbeddingSettings, task_type: str
) -> dict[str, Any]:
    """Build the JSON body for one text."""
    return {
        "model": f"models/{settings.model}",
        "content": {"parts": [{"text": text}]},
        "embedContentConfig": {
            "taskType": task_type,
            "outputDimensionality": settings.dimensions,
            "autoTruncate": False,
        },
    }


def _error_detail(response: requests.Response) -> str:
    """Read a short error message from a failed response."""
    try:
        detail = response.json()["error"]["message"]
    except Exception:
        return ""
    return str(detail).strip()[:300]


def _post(
    url: str, payload: dict[str, Any], settings: EmbeddingSettings
) -> dict[str, Any]:
    """Send one POST request. Return the JSON object or raise an error."""
    headers = {
        "x-goog-api-key": _require_api_key(settings),
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=settings.timeout_seconds,
        )
    except requests.exceptions.Timeout as exc:
        raise EmbeddingAPIError(
            f"Embedding request timed out after {settings.timeout_seconds} seconds."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise EmbeddingAPIError(f"Embedding request failed: {exc}") from exc

    status = response.status_code
    if status != 200:
        if status in (401, 403):
            message = f"Gemini rejected the API key. Check {settings.api_key_env}."
        elif status == 429:
            message = "Gemini rate limit reached. Wait, then try again."
        else:
            message = f"Gemini embedding request failed (HTTP {status})."
        detail = _error_detail(response)
        if detail:
            message = f"{message} Details: {detail}"
        raise EmbeddingAPIError(message, status_code=status)

    try:
        data = response.json()
    except ValueError as exc:
        raise EmbeddingResponseError("Embedding response is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise EmbeddingResponseError("Embedding response is not a JSON object.")
    return data


def _extract_vector(values: Any, settings: EmbeddingSettings) -> np.ndarray:
    """Check one vector and return it as a normalised float32 array."""
    if not isinstance(values, list):
        raise EmbeddingResponseError("Embedding response has no values.")
    try:
        vector = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EmbeddingResponseError("Embedding values are not numbers.") from exc
    # The Gemini REST API ignores outputDimensionality when it is nested
    # inside embedContentConfig and returns the full 3072-dim vector.
    # Truncate to the configured size and re-normalise, which gives the
    # same result as a native reduced-dimension embedding.
    if vector.ndim == 1 and vector.shape[0] > settings.dimensions:
        vector = vector[: settings.dimensions]

    if vector.shape != (settings.dimensions,):
        raise EmbeddingResponseError(
            f"Expected {settings.dimensions} values, "
            f"got array shape {vector.shape}. "
            f"Check the embedding model: {settings.model}."
        )
    if not np.all(np.isfinite(vector)):
        raise EmbeddingResponseError("Embedding vector has invalid numbers.")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise EmbeddingResponseError("Embedding vector has zero length.")
    return (vector / norm).astype(np.float32)


def embed_text(
    text: str,
    *,
    task_type: str = DEFAULT_TASK_TYPE,
    settings: EmbeddingSettings | None = None,
) -> np.ndarray:
    """Embed one text. Return a normalised float32 vector of shape (768,)."""
    cfg = settings or get_embedding_settings()
    payload = _build_request(_clean_text(text), cfg, task_type)
    data = _post(cfg.embed_url, payload, cfg)

    embedding = data.get("embedding")
    if not isinstance(embedding, dict):
        raise EmbeddingResponseError(
            "Embedding response has no 'embedding' object."
        )
    return _extract_vector(embedding.get("values"), cfg)


def embed_texts(
    texts: Sequence[str],
    *,
    task_type: str = DEFAULT_TASK_TYPE,
    settings: EmbeddingSettings | None = None,
) -> np.ndarray:
    """Embed many texts. Return float32 vectors of shape (n, 768).

    Texts go to the API in batches of settings.batch_size.
    The row order is the same as the input order.
    """
    if isinstance(texts, str):
        raise ValueError("texts must be a list of strings, not one string.")
    items = [
        _clean_text(item, f"texts[{index}]")
        for index, item in enumerate(texts)
    ]
    if not items:
        raise ValueError("texts must contain at least one text.")

    cfg = settings or get_embedding_settings()
    vectors: list[np.ndarray] = []

    for offset in range(0, len(items), cfg.batch_size):
        batch = items[offset : offset + cfg.batch_size]
        payload = {
            "requests": [_build_request(text, cfg, task_type) for text in batch]
        }
        data = _post(cfg.batch_embed_url, payload, cfg)

        raw_embeddings = data.get("embeddings")
        if (
            not isinstance(raw_embeddings, list)
            or len(raw_embeddings) != len(batch)
        ):
            raise EmbeddingResponseError(
                f"Expected {len(batch)} embeddings in the response."
            )
        for raw in raw_embeddings:
            values = raw.get("values") if isinstance(raw, dict) else None
            vectors.append(_extract_vector(values, cfg))

    return np.vstack(vectors)
