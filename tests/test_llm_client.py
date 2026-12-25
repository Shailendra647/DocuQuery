"""Tests for generation.llm_client. All HTTP calls are mocked."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from generation.llm_client import (
    LLMAPIError,
    LLMResponseError,
    MissingLLMKeyError,
    stream_chat,
)

FAKE_KEY = "test-groq-placeholder"
MESSAGES = [
    {"role": "system", "content": "Answer from the PDF."},
    {"role": "user", "content": "What is RAG?"},
]


def _data(payload) -> bytes:
    return b"data: " + json.dumps(payload).encode()


def _content(text: str) -> bytes:
    return _data({"choices": [{"delta": {"content": text}}]})


def _response(
    status: int = 200,
    lines=(),
    payload=None,
    iter_error: Exception | None = None,
    json_error: Exception | None = None,
) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    if json_error is not None:
        response.json.side_effect = json_error
    else:
        response.json.return_value = payload
    if iter_error is None:
        response.iter_lines.return_value = iter(list(lines))
    else:
        def failing_iter():
            yield from lines
            raise iter_error

        response.iter_lines.return_value = failing_iter()
    return response


@pytest.fixture
def groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)


def test_successful_streaming(groq_key):
    lines = [
        _data({"choices": [{"delta": {"role": "assistant"}}]}),
        b"",
        _content("RAG "),
        _content("uses "),
        _content("your PDF."),
        _data({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        b"data: [DONE]",
    ]
    response = _response(lines=lines)

    with patch("generation.llm_client.requests.post", return_value=response):
        pieces = list(stream_chat(MESSAGES))

    assert pieces == ["RAG ", "uses ", "your PDF."]
    assert "".join(pieces) == "RAG uses your PDF."


def test_correct_groq_request_payload(groq_key):
    response = _response(lines=[_content("ok"), b"data: [DONE]"])

    with patch(
        "generation.llm_client.requests.post", return_value=response
    ) as mock_post:
        list(stream_chat(MESSAGES))

    args, kwargs = mock_post.call_args
    assert args[0] == "https://api.groq.com/openai/v1/chat/completions"
    assert kwargs["json"] == {
        "model": "openai/gpt-oss-120b",
        "messages": MESSAGES,
        "temperature": 0.2,
        "max_tokens": 700,
        "stream": True,
    }
    assert kwargs["stream"] is True
    assert kwargs["timeout"] == 90
    assert kwargs["headers"]["Content-Type"] == "application/json"


def test_authorization_header(groq_key):
    response = _response(lines=[_content("ok"), b"data: [DONE]"])

    with patch(
        "generation.llm_client.requests.post", return_value=response
    ) as mock_post:
        list(stream_chat(MESSAGES))

    args, kwargs = mock_post.call_args
    assert kwargs["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    assert FAKE_KEY not in args[0]
    assert FAKE_KEY not in json.dumps(kwargs["json"])


def test_multiple_streamed_chunks(groq_key):
    lines = [
        b": keepalive",
        b"event: message",
        b"",
        _data({"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
        _content("One "),
        _content("two "),
        _content("three."),
        b"data: [DONE]",
    ]
    response = _response(lines=lines)

    with patch("generation.llm_client.requests.post", return_value=response):
        pieces = list(stream_chat(MESSAGES))

    assert pieces == ["One ", "two ", "three."]


def test_empty_response(groq_key):
    for lines in ([b"data: [DONE]"], [], [b"", b": comment"]):
        response = _response(lines=lines)
        with patch("generation.llm_client.requests.post", return_value=response):
            with pytest.raises(
                LLMResponseError, match="ended without an answer"
            ):
                list(stream_chat(MESSAGES))


def test_done_event_stops_the_stream(groq_key):
    lines = [
        _content("Before."),
        b"data: [DONE]",
        _content("After."),
    ]
    response = _response(lines=lines)

    with patch("generation.llm_client.requests.post", return_value=response):
        pieces = list(stream_chat(MESSAGES))

    assert pieces == ["Before."]


def test_api_error_event(groq_key):
    lines = [_data({"error": {"message": "overloaded"}})]
    response = _response(lines=lines)

    with patch("generation.llm_client.requests.post", return_value=response):
        with pytest.raises(LLMAPIError, match="Groq stream error: overloaded") as error:
            list(stream_chat(MESSAGES))

    assert error.value.status_code is None

    response = _response(lines=[_data({"error": "plain text error"})])
    with patch("generation.llm_client.requests.post", return_value=response):
        with pytest.raises(LLMAPIError, match="Groq stream error: plain text error"):
            list(stream_chat(MESSAGES))


def test_invalid_json_event(groq_key):
    cases = [
        ([b"data: {not json"], "invalid JSON"),
        ([b"data: [1, 2, 3]"], "unexpected event"),
        ([_data({"choices": []})], "no choices"),
        ([_data({})], "no choices"),
    ]
    for lines, expected in cases:
        response = _response(lines=lines)
        with patch("generation.llm_client.requests.post", return_value=response):
            with pytest.raises(LLMResponseError, match=expected):
                list(stream_chat(MESSAGES))


def test_timeout(groq_key):
    with patch(
        "generation.llm_client.requests.post",
        side_effect=requests.exceptions.Timeout(),
    ):
        with pytest.raises(
            LLMAPIError, match="LLM request timed out after 90 seconds."
        ) as error:
            list(stream_chat(MESSAGES))

    assert error.value.status_code is None


def test_connection_failure(groq_key):
    with patch(
        "generation.llm_client.requests.post",
        side_effect=requests.exceptions.ConnectionError("network down"),
    ):
        with pytest.raises(LLMAPIError, match="LLM request failed: network down"):
            list(stream_chat(MESSAGES))

    response = _response(
        lines=[_content("Part")],
        iter_error=requests.exceptions.ConnectionError("connection dropped"),
    )
    with patch("generation.llm_client.requests.post", return_value=response):
        with pytest.raises(
            LLMAPIError,
            match="LLM connection failed during the answer: connection dropped",
        ):
            list(stream_chat(MESSAGES))
    response.close.assert_called_once()


def test_http_errors(groq_key):
    cases = [
        (401, {"error": {"message": "Invalid API Key"}}, "rejected the API key"),
        (403, {"error": {"message": "Forbidden"}}, "rejected the API key"),
        (429, {"error": {"message": "Rate limit reached"}}, "rate limit reached"),
        (503, {"error": {"message": "Service unavailable"}}, "HTTP 503"),
    ]
    for status, payload, expected in cases:
        response = _response(status=status, payload=payload)
        with patch("generation.llm_client.requests.post", return_value=response):
            with pytest.raises(LLMAPIError) as error:
                list(stream_chat(MESSAGES))
        assert expected in str(error.value)
        assert error.value.status_code == status
        assert FAKE_KEY not in str(error.value)
        response.close.assert_called_once()

    response = _response(status=500, json_error=ValueError("no json"))
    with patch("generation.llm_client.requests.post", return_value=response):
        with pytest.raises(LLMAPIError, match="HTTP 500"):
            list(stream_chat(MESSAGES))


def test_response_closure(groq_key):
    # Closed after a full answer.
    response = _response(lines=[_content("ok"), b"data: [DONE]"])
    with patch("generation.llm_client.requests.post", return_value=response):
        list(stream_chat(MESSAGES))
    response.close.assert_called_once()

    # Closed after a stream error.
    response = _response(lines=[b"data: {not json"])
    with patch("generation.llm_client.requests.post", return_value=response):
        with pytest.raises(LLMResponseError):
            list(stream_chat(MESSAGES))
    response.close.assert_called_once()


def test_early_generator_termination(groq_key):
    response = _response(lines=[_content("First"), _content("Second"), b"data: [DONE]"])

    with patch("generation.llm_client.requests.post", return_value=response):
        generator = stream_chat(MESSAGES)
        first = next(generator)
        assert first == "First"
        assert response.close.called is False
        generator.close()

    response.close.assert_called_once()


def test_api_key_read_at_call_time(monkeypatch):
    responses = [
        _response(lines=[_content("first"), b"data: [DONE]"]),
        _response(lines=[_content("second"), b"data: [DONE]"]),
    ]
    with patch(
        "generation.llm_client.requests.post", side_effect=responses
    ) as mock_post:
        monkeypatch.setenv("GROQ_API_KEY", "first-placeholder")
        assert list(stream_chat(MESSAGES)) == ["first"]
        monkeypatch.setenv("GROQ_API_KEY", "second-placeholder")
        assert list(stream_chat(MESSAGES)) == ["second"]

        first_header = mock_post.call_args_list[0].kwargs["headers"]["Authorization"]
        second_header = mock_post.call_args_list[1].kwargs["headers"]["Authorization"]
        assert first_header == "Bearer first-placeholder"
        assert second_header == "Bearer second-placeholder"

        # A missing key is detected when the generator runs, not at import.
        monkeypatch.delenv("GROQ_API_KEY")
        with pytest.raises(MissingLLMKeyError, match="GROQ_API_KEY is not set"):
            list(stream_chat(MESSAGES))
        assert mock_post.call_count == 2


def test_missing_key_and_empty_messages(groq_key, monkeypatch):
    with patch("generation.llm_client.requests.post") as mock_post:
        with pytest.raises(ValueError, match="at least one message"):
            list(stream_chat([]))
        mock_post.assert_not_called()

    monkeypatch.delenv("GROQ_API_KEY")
    with patch("generation.llm_client.requests.post") as mock_post:
        with pytest.raises(MissingLLMKeyError) as error:
            list(stream_chat(MESSAGES))
        mock_post.assert_not_called()

    assert FAKE_KEY not in str(error.value)
