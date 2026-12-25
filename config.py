"""
config.py - Central configuration for DocuQuery.

All settings live here. API keys are NEVER stored in this file.
Keys are read from environment variables at call time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Load a local .env file if present. Real environment variables win.
load_dotenv()

# --------------------------------------------------------------------------
# Pipeline settings
# --------------------------------------------------------------------------
CHUNK_SIZE = 800            # characters per chunk
CHUNK_OVERLAP = 150         # characters shared by neighbour chunks
TOP_K = 5                   # passages retrieved per question
MAX_HISTORY_TURNS = 4       # recent user+assistant pairs sent to the LLM

# --------------------------------------------------------------------------
# Environment variable names
# --------------------------------------------------------------------------
LLM_PROVIDER_ENV = "PAPERPILOT_LLM_PROVIDER"
LLM_MODEL_ENV = "PAPERPILOT_LLM_MODEL"
EMBEDDING_PROVIDER_ENV = "PAPERPILOT_EMBEDDING_PROVIDER"
EMBEDDING_MODEL_ENV = "PAPERPILOT_EMBEDDING_MODEL"

DEFAULT_LLM_PROVIDER = "groq"
DEFAULT_EMBEDDING_PROVIDER = "gemini"

# --------------------------------------------------------------------------
# Provider registry. Add a new provider by adding one entry here.
# --------------------------------------------------------------------------
LLM_PROVIDERS: dict[str, dict] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "default_model": "openai/gpt-oss-120b",
    },
    "xai": {
        "base_url": "https://api.x.ai/v1",
        "api_key_env": "XAI_API_KEY",
        "default_model": "grok-4.3",
    },
}

EMBEDDING_PROVIDERS: dict[str, dict] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env": "GEMINI_API_KEY",
        "default_model": "gemini-embedding-001",
        "dimensions": 768,
        "batch_size": 50,
    },
}

# Fixed call settings
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 700
REQUEST_TIMEOUT_SECONDS = 90


# --------------------------------------------------------------------------
# Settings objects
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    base_url: str
    api_key_env: str
    temperature: float = LLM_TEMPERATURE
    max_tokens: int = LLM_MAX_TOKENS
    timeout_seconds: int = REQUEST_TIMEOUT_SECONDS

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    @property
    def models_url(self) -> str:
        return f"{self.base_url}/models"

    @property
    def api_key(self) -> str:
        return os.getenv(self.api_key_env, "").strip()


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: str
    model: str
    base_url: str
    api_key_env: str
    dimensions: int
    batch_size: int
    timeout_seconds: int = REQUEST_TIMEOUT_SECONDS

    @property
    def embed_url(self) -> str:
        return f"{self.base_url}/models/{self.model}:embedContent"

    @property
    def batch_embed_url(self) -> str:
        return f"{self.base_url}/models/{self.model}:batchEmbedContents"

    @property
    def api_key(self) -> str:
        return os.getenv(self.api_key_env, "").strip()


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------
def get_llm_settings() -> LLMSettings:
    """Return LLM settings from the active provider and env overrides."""
    provider = os.getenv(LLM_PROVIDER_ENV, DEFAULT_LLM_PROVIDER).strip().lower()
    if provider not in LLM_PROVIDERS:
        known = ", ".join(sorted(LLM_PROVIDERS))
        raise ValueError(
            f"Unknown LLM provider '{provider}'. Set {LLM_PROVIDER_ENV} to one of: {known}."
        )
    info = LLM_PROVIDERS[provider]
    model = os.getenv(LLM_MODEL_ENV, info["default_model"]).strip()
    return LLMSettings(
        provider=provider,
        model=model,
        base_url=info["base_url"],
        api_key_env=info["api_key_env"],
    )


def get_embedding_settings() -> EmbeddingSettings:
    """Return embedding settings from the active provider and env overrides."""
    provider = os.getenv(EMBEDDING_PROVIDER_ENV, DEFAULT_EMBEDDING_PROVIDER).strip().lower()
    if provider not in EMBEDDING_PROVIDERS:
        known = ", ".join(sorted(EMBEDDING_PROVIDERS))
        raise ValueError(
            f"Unknown embedding provider '{provider}'. "
            f"Set {EMBEDDING_PROVIDER_ENV} to one of: {known}."
        )
    info = EMBEDDING_PROVIDERS[provider]
    model = os.getenv(EMBEDDING_MODEL_ENV, info["default_model"]).strip()
    return EmbeddingSettings(
        provider=provider,
        model=model,
        base_url=info["base_url"],
        api_key_env=info["api_key_env"],
        dimensions=info["dimensions"],
        batch_size=info["batch_size"],
    )


# --------------------------------------------------------------------------
# Key checks (never return or print a key value)
# --------------------------------------------------------------------------
def has_api_key(settings: LLMSettings | EmbeddingSettings) -> bool:
    """True when the environment variable for this provider is set."""
    return bool(settings.api_key)


def missing_keys() -> list[str]:
    """Names of required environment variables that are not set."""
    needed = [
        get_llm_settings().api_key_env,
        get_embedding_settings().api_key_env,
    ]
    return [name for name in needed if not os.getenv(name, "").strip()]
