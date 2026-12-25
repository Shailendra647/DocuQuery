"""Tests for retrieval.embedding_engine. All HTTP calls are mocked."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests

from config import get_embedding_settings
from retrieval.embedding_engine import (
    DEFAULT_TASK_TYPE,
    QUERY_TASK_TYPE,
    EmbeddingAPIError,
    EmbeddingResponseError,
    MissingAPIKeyError,
    embed_text,
    embed_texts,
)

FAKE_KEY = "test-gemini-placeholder"


def _response(status: int = 200, payload=None, json_error=None) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    if json_error is not None:
        response.json.side_effect = json_error
    else:
        response.json.return_value = payload
    return response


def _vector(index: int = 0, value: float = 1.0) -> list[float]:
    values = [0.0] * 768
    values[index] = value
    return values


def _single_payload(values: list[float] | None = None) -> dict:
    return {"embedding": {"values": values if values is not None else _vector()}}


def _batch_payload(vectors: list[list[float]]) -> dict:
    return {"embeddings": [{"values": vector} for vector in vectors]}


@pytest.fixture
def gemini_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)


def test_successful_embedding_response(gemini_key):
    values = [3.0, 4.0] + [0.0] * 766
    response = _response(payload=_single_payload(values))

    with patch(
        "retrieval.embedding_engine.requests.post", return_value=response
    ) as mock_post:
        vector = embed_text("  hello  ")

    assert vector.shape == (768,)
    assert vector.dtype == np.float32
    assert np.isclose(np.linalg.norm(vector), 1.0)
    assert np.isclose(vector[0], 0.6)
    assert np.isclose(vector[1], 0.8)

    args, kwargs = mock_post.call_args
    assert args[0].endswith("/models/gemini-embedding-001:embedContent")
    assert kwargs["headers"]["x-goog-api-key"] == FAKE_KEY
    assert kwargs["headers"]["Content-Type"] == "application/json"
    assert kwargs["timeout"] == 90

    payload = kwargs["json"]
    assert payload["model"] == "models/gemini-embedding-001"
    assert payload["content"] == {"parts": [{"text": "hello"}]}
    assert payload["embedContentConfig"] == {
        "taskType": DEFAULT_TASK_TYPE,
        "outputDimensionality": 768,
        "autoTruncate": False,
    }
    # The deprecated top-level fields must not come back.
    assert "taskType" not in payload
    assert "outputDimensionality" not in payload

    # Query embeddings use the query task type inside the same nested config.
    response = _response(payload=_single_payload())
    with patch("retrieval.embedding_engine.requests.post", return_value=response) as mock_post:
        embed_text("question", task_type=QUERY_TASK_TYPE)
    assert mock_post.call_args.kwargs["json"]["embedContentConfig"]["taskType"] == (
        QUERY_TASK_TYPE
    )


def test_batch_embeddings_keep_order_and_use_batches(gemini_key):
    vectors = [_vector(0), _vector(1, 2.0), _vector(2, 3.0)]
    responses = [
        _response(payload=_batch_payload(vectors[:2])),
        _response(payload=_batch_payload(vectors[2:])),
    ]
    settings = replace(get_embedding_settings(), batch_size=2)

    with patch(
        "retrieval.embedding_engine.requests.post", side_effect=responses
    ) as mock_post:
        matrix = embed_texts(["one", "two", "three"], settings=settings)

    assert matrix.shape == (3, 768)
    assert matrix.dtype == np.float32
    assert np.isclose(matrix[0][0], 1.0)
    assert np.isclose(matrix[1][1], 1.0)
    assert np.isclose(matrix[2][2], 1.0)

    assert mock_post.call_count == 2
    first_url = mock_post.call_args_list[0].args[0]
    second_url = mock_post.call_args_list[1].args[0]
    assert first_url.endswith(":batchEmbedContents")
    assert second_url.endswith(":batchEmbedContents")

    first_requests = mock_post.call_args_list[0].kwargs["json"]["requests"]
    second_requests = mock_post.call_args_list[1].kwargs["json"]["requests"]
    assert len(first_requests) == 2
    assert len(second_requests) == 1
    assert first_requests[0]["content"]["parts"][0]["text"] == "one"
    assert first_requests[1]["content"]["parts"][0]["text"] == "two"
    assert second_requests[0]["content"]["parts"][0]["text"] == "three"
    assert first_requests[0]["embedContentConfig"]["taskType"] == DEFAULT_TASK_TYPE


def test_missing_gemini_api_key():
    with patch("retrieval.embedding_engine.requests.post") as mock_post:
        with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY is not set"):
            embed_text("hello")
        with pytest.raises(MissingAPIKeyError):
            embed_texts(["one", "two"])

    mock_post.assert_not_called()


def test_api_errors(gemini_key):
    cases = [
        (401, {"error": {"message": "API key not valid"}}, "rejected the API key"),
        (429, {"error": {"message": "Quota exceeded"}}, "rate limit reached"),
        (503, {"error": {"message": "Service unavailable"}}, "HTTP 503"),
    ]

    for status, payload, expected in cases:
        response = _response(status=status, payload=payload)
        with patch("retrieval.embedding_engine.requests.post", return_value=response):
            with pytest.raises(EmbeddingAPIError) as error:
                embed_text("hello")
        assert expected in str(error.value)
        assert error.value.status_code == status

    # A failed response without readable JSON still gives a clear error.
    response = _response(status=500, json_error=ValueError("no json"))
    with patch("retrieval.embedding_engine.requests.post", return_value=response):
        with pytest.raises(EmbeddingAPIError, match="HTTP 500"):
            embed_text("hello")

    # Network errors become EmbeddingAPIError and never show the key.
    for exc, expected in [
        (requests.exceptions.ConnectionError("network down"), "failed: network down"),
        (requests.exceptions.Timeout(), "timed out"),
    ]:
        with patch("retrieval.embedding_engine.requests.post", side_effect=exc):
            with pytest.raises(EmbeddingAPIError) as error:
                embed_text("hello")
        assert expected in str(error.value)
        assert FAKE_KEY not in str(error.value)
        assert error.value.status_code is None


def test_invalid_json_response(gemini_key):
    response = _response(json_error=ValueError("bad json"))
    with patch("retrieval.embedding_engine.requests.post", return_value=response):
        with pytest.raises(EmbeddingResponseError, match="not valid JSON"):
            embed_text("hello")

    response = _response(payload=["not", "an", "object"])
    with patch("retrieval.embedding_engine.requests.post", return_value=response):
        with pytest.raises(EmbeddingResponseError, match="not a JSON object"):
            embed_text("hello")


def test_missing_embedding_values(gemini_key):
    cases = [
        ({}, "no 'embedding' object"),
        ({"embedding": {}}, "no values"),
    ]
    for payload, expected in cases:
        response = _response(payload=payload)
        with patch("retrieval.embedding_engine.requests.post", return_value=response):
            with pytest.raises(EmbeddingResponseError, match=expected):
                embed_text("hello")

    response = _response(payload={"embeddings": []})
    with patch("retrieval.embedding_engine.requests.post", return_value=response):
        with pytest.raises(EmbeddingResponseError, match="Expected 2 embeddings"):
            embed_texts(["one", "two"])

    response = _response(payload={"embeddings": [{}, {}]})
    with patch("retrieval.embedding_engine.requests.post", return_value=response):
        with pytest.raises(EmbeddingResponseError, match="no values"):
            embed_texts(["one", "two"])


def test_unexpected_embedding_dimensions(gemini_key):
    bad_vectors = [
        ([0.1] * 100, "Expected 768 values"),
        ([0.0] * 768, "zero length"),
        ([float("nan")] + [0.0] * 767, "invalid numbers"),
        (["a"] * 768, "not numbers"),
        ([[0.1] * 768], "Expected 768 values"),
    ]

    for values, expected in bad_vectors:
        response = _response(payload=_single_payload(values))
        with patch("retrieval.embedding_engine.requests.post", return_value=response):
            with pytest.raises(EmbeddingResponseError, match=expected):
                embed_text("hello")


def test_empty_input(gemini_key):
    with patch("retrieval.embedding_engine.requests.post") as mock_post:
        with pytest.raises(ValueError, match="non-empty string"):
            embed_text("   ")
        with pytest.raises(ValueError, match="non-empty string"):
            embed_text(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="at least one text"):
            embed_texts([])
        with pytest.raises(ValueError, match="list of strings"):
            embed_texts("hello")
        with pytest.raises(ValueError, match=r"texts\[1\] must be a non-empty string"):
            embed_texts(["ok", "  "])

    mock_post.assert_not_called()


def test_request_timeout(gemini_key):
    with patch(
        "retrieval.embedding_engine.requests.post",
        side_effect=requests.exceptions.Timeout(),
    ):
        with pytest.raises(
            EmbeddingAPIError, match="Embedding request timed out after 90 seconds."
        ) as error:
            embed_text("hello")

    assert error.value.status_code is None
    assert isinstance(error.value, EmbeddingAPIError)
