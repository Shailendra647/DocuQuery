"""Manage in-memory chat sessions and their conversation history."""

from __future__ import annotations

import uuid

from config import MAX_HISTORY_TURNS

_ROLES = ("user", "assistant")


class SessionNotFoundError(Exception):
    """The session ID does not match an active session."""


class SessionManager:
    """Keep chat sessions and their recent conversation history in memory."""

    def __init__(self) -> None:
        """Create an empty session store."""
        self._sessions: dict[str, list[dict[str, str]]] = {}

    def create_session(self) -> str:
        """Create a new empty session and return its unique ID."""
        session_id = uuid.uuid4().hex
        self._sessions[session_id] = []
        return session_id

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        """Return a copy of the session history, oldest message first."""
        messages = self._require_session(session_id)
        return [dict(message) for message in messages]

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Add one message to a session.

        role must be "user" or "assistant". A user message opens a turn.
        Its assistant message closes the turn. Turns must not overlap.
        """
        messages = self._require_session(session_id)
        if not isinstance(role, str):
            raise TypeError("role must be a string.")
        if role not in _ROLES:
            raise ValueError("role must be 'user' or 'assistant'.")
        if not isinstance(content, str):
            raise TypeError("content must be a string.")
        content = content.strip()
        if not content:
            raise ValueError("content must not be empty.")

        last_role = messages[-1]["role"] if messages else None
        if role == "user" and last_role == "user":
            raise ValueError(
                "The last turn has no assistant message yet. "
                "Add the assistant message first."
            )
        if role == "assistant" and last_role != "user":
            raise ValueError("An assistant message needs a user message first.")

        messages.append({"role": role, "content": content})
        if role == "assistant":
            self._trim(messages)

    def add_user_message(self, session_id: str, content: str) -> None:
        """Add the user's question to a session."""
        self.add_message(session_id, "user", content)

    def add_assistant_message(self, session_id: str, content: str) -> None:
        """Add the assistant's answer to a session."""
        self.add_message(session_id, "assistant", content)

    def clear_history(self, session_id: str) -> None:
        """Remove all messages from a session and keep the session."""
        self._require_session(session_id).clear()

    def delete_session(self, session_id: str) -> None:
        """Remove a session and its history."""
        self._require_session(session_id)
        del self._sessions[session_id]

    def _require_session(self, session_id: str) -> list[dict[str, str]]:
        """Return the stored message list or raise a clear error."""
        if not isinstance(session_id, str):
            raise TypeError("session_id must be a string.")
        if not session_id.strip():
            raise ValueError("session_id must not be empty.")
        if session_id not in self._sessions:
            raise SessionNotFoundError(
                f"Session '{session_id}' does not exist."
            )
        return self._sessions[session_id]

    def _trim(self, messages: list[dict[str, str]]) -> None:
        """Drop the oldest complete turns above MAX_HISTORY_TURNS."""
        limit = MAX_HISTORY_TURNS * 2
        if len(messages) > limit:
            del messages[: len(messages) - limit]
