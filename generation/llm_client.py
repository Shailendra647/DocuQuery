"""Stream answers from the Groq chat completions API."""

from __future__ import annotations

import json
from collections.abc import Iterator

import requests

from config import LLMSettings, get_llm_settings


class LLMError(Exception):
    """Base error for all LLM problems."""


class MissingLLMKeyError(LLMError):
    """The LLM API key is not set."""


class LLMAPIError(LLMError):
    """The API returned an error status or the request failed."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMResponseError(LLMError):
    """The API stream has a malformed event or no answer."""


def _require_api_key(settings: LLMSettings) -> str:
    """Return the key or raise. The key value is never logged."""
    key = settings.api_key
    if not key:
        raise MissingLLMKeyError(
            f"{settings.api_key_env} is not set. "
            "Add it to Project Secrets or the environment."
        )
    return key


def _error_detail(response: requests.Response) -> str:
    """Read a short error message from a failed response."""
    try:
        detail = response.json()["error"]["message"]
    except Exception:
        return ""
    return str(detail).strip()[:300]


def _http_error(
    response: requests.Response, settings: LLMSettings
) -> LLMAPIError:
    """Build a clear error for a non-200 response."""
    status = response.status_code
    if status in (401, 403):
        message = f"Groq rejected the API key. Check {settings.api_key_env}."
    elif status == 429:
        message = "Groq rate limit reached. Wait, then try again."
    else:
        message = f"Groq request failed (HTTP {status})."
    detail = _error_detail(response)
    if detail:
        message = f"{message} Details: {detail}"
    return LLMAPIError(message, status_code=status)


def _event_text(data: str) -> str:
    """Read the answer text from one stream event."""
    try:
        event = json.loads(data)
    except json.JSONDecodeError as exc:
        raise LLMResponseError("LLM stream sent invalid JSON.") from exc
    if not isinstance(event, dict):
        raise LLMResponseError("LLM stream sent an unexpected event.")

    error = event.get("error")
    if error:
        detail = (
            error.get("message", "") if isinstance(error, dict) else str(error)
        )
        detail = detail or "Unknown error."
        raise LLMAPIError(f"Groq stream error: {detail}")

    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMResponseError("LLM stream sent an event with no choices.")
    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
    content = delta.get("content") if isinstance(delta, dict) else None
    return content if isinstance(content, str) else ""


def _read_stream(response: requests.Response) -> Iterator[str]:
    """Yield text pieces from a server-sent events stream."""
    answered = False
    try:
        for line in response.iter_lines():
            if not line:
                continue
            text = line.decode("utf-8").strip()
            if not text.startswith("data:"):
                continue
            data = text[len("data:") :].strip()
            if data == "[DONE]":
                break
            piece = _event_text(data)
            if piece:
                answered = True
                yield piece
    except requests.exceptions.RequestException as exc:
        raise LLMAPIError(
            f"LLM connection failed during the answer: {exc}"
        ) from exc

    if not answered:
        raise LLMResponseError("The LLM stream ended without an answer.")


def stream_chat(
    messages: list[dict[str, str]],
    *,
    settings: LLMSettings | None = None,
) -> Iterator[str]:
    """Stream answer text from the Groq chat completions API.

    messages: a list of {"role": ..., "content": ...} dicts.
    Yields text pieces as they arrive. Join them for the full answer.
    """
    if not messages:
        raise ValueError("messages must contain at least one message.")

    cfg = settings or get_llm_settings()
    payload = {
        "model": cfg.model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "stream": True,
    }
    headers = {
        "Authorization": f"Bearer {_require_api_key(cfg)}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            cfg.chat_url,
            headers=headers,
            json=payload,
            stream=True,
            timeout=cfg.timeout_seconds,
        )
    except requests.exceptions.Timeout as exc:
        raise LLMAPIError(
            f"LLM request timed out after {cfg.timeout_seconds} seconds."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise LLMAPIError(f"LLM request failed: {exc}") from exc

    try:
        if response.status_code != 200:
            raise _http_error(response, cfg)
        yield from _read_stream(response)
    finally:
        response.close()
