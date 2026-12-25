"""Shared pytest fixtures. All tests run without real API keys or network."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    """Remove API keys and provider overrides so tests are predictable."""
    names = (
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "XAI_API_KEY",
        "PAPERPILOT_LLM_PROVIDER",
        "PAPERPILOT_LLM_MODEL",
        "PAPERPILOT_EMBEDDING_PROVIDER",
        "PAPERPILOT_EMBEDDING_MODEL",
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)
