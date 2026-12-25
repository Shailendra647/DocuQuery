"""Tests for utils.session_manager."""

from __future__ import annotations

import pytest

from config import MAX_HISTORY_TURNS
from utils.session_manager import SessionManager, SessionNotFoundError


@pytest.fixture
def manager() -> SessionManager:
    return SessionManager()


def test_session_creation(manager):
    session_id = manager.create_session()

    assert isinstance(session_id, str)
    assert session_id
    assert manager.get_history(session_id) == []


def test_unique_session_ids(manager):
    ids = {manager.create_session() for _ in range(50)}

    assert len(ids) == 50
    for session_id in ids:
        assert manager.get_history(session_id) == []


def test_adding_user_messages(manager):
    session_id = manager.create_session()

    manager.add_user_message(session_id, "  What is DocuQuery?  ")

    assert manager.get_history(session_id) == [
        {"role": "user", "content": "What is DocuQuery?"}
    ]


def test_adding_assistant_messages(manager):
    session_id = manager.create_session()
    manager.add_user_message(session_id, "Question?")
    manager.add_assistant_message(session_id, "  Answer.  ")

    history = manager.get_history(session_id)
    assert history == [
        {"role": "user", "content": "Question?"},
        {"role": "assistant", "content": "Answer."},
    ]

    # add_message also works with a valid role.
    manager.add_message(session_id, "user", "Second?")
    manager.add_message(session_id, "assistant", "Second answer.")
    assert [m["role"] for m in manager.get_history(session_id)] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_chronological_history(manager):
    session_id = manager.create_session()
    for number in range(3):
        manager.add_user_message(session_id, f"Question {number}")
        manager.add_assistant_message(session_id, f"Answer {number}")

    history = manager.get_history(session_id)
    assert [m["content"] for m in history] == [
        "Question 0",
        "Answer 0",
        "Question 1",
        "Answer 1",
        "Question 2",
        "Answer 2",
    ]


def test_maximum_four_complete_turns(manager):
    session_id = manager.create_session()
    for number in range(6):
        manager.add_user_message(session_id, f"Question {number}")
        manager.add_assistant_message(session_id, f"Answer {number}")

    history = manager.get_history(session_id)
    assert len(history) == MAX_HISTORY_TURNS * 2 == 8
    assert history[0] == {"role": "user", "content": "Question 2"}
    assert history[-1] == {"role": "assistant", "content": "Answer 5"}
    assert [m["role"] for m in history] == ["user", "assistant"] * 4

    # Trimming does not happen in the middle of a turn.
    manager.add_user_message(session_id, "Question 6")
    history = manager.get_history(session_id)
    assert len(history) == 9
    assert history[0] == {"role": "user", "content": "Question 2"}
    assert history[-1] == {"role": "user", "content": "Question 6"}

    manager.add_assistant_message(session_id, "Answer 6")
    history = manager.get_history(session_id)
    assert len(history) == 8
    assert history[0] == {"role": "user", "content": "Question 3"}
    assert history[-1] == {"role": "assistant", "content": "Answer 6"}


def test_incomplete_turn_handling(manager):
    session_id = manager.create_session()

    # An assistant message needs a user message first.
    with pytest.raises(ValueError, match="needs a user message first"):
        manager.add_assistant_message(session_id, "Answer without question")

    manager.add_user_message(session_id, "Pending question")
    # The pending user message is visible in the history.
    assert manager.get_history(session_id) == [
        {"role": "user", "content": "Pending question"}
    ]

    # A second user message cannot open a new turn before the first closes.
    with pytest.raises(ValueError, match="no assistant message yet"):
        manager.add_user_message(session_id, "Second question")

    manager.add_assistant_message(session_id, "Answer")
    manager.add_user_message(session_id, "Second question")
    assert [m["role"] for m in manager.get_history(session_id)] == [
        "user",
        "assistant",
        "user",
    ]


def test_clearing_history(manager):
    session_id = manager.create_session()
    manager.add_user_message(session_id, "Question?")
    manager.add_assistant_message(session_id, "Answer.")

    manager.clear_history(session_id)

    assert manager.get_history(session_id) == []
    # The session still exists and still accepts messages.
    manager.add_user_message(session_id, "New question?")
    assert len(manager.get_history(session_id)) == 1


def test_deleting_sessions(manager):
    first = manager.create_session()
    second = manager.create_session()
    manager.add_user_message(first, "Question?")
    manager.add_assistant_message(first, "Answer.")

    manager.delete_session(first)

    with pytest.raises(SessionNotFoundError):
        manager.get_history(first)
    with pytest.raises(SessionNotFoundError):
        manager.delete_session(first)
    assert manager.get_history(second) == []


def test_nonexistent_session_errors(manager):
    missing = "does-not-exist"

    with pytest.raises(SessionNotFoundError, match="does-not-exist"):
        manager.get_history(missing)
    with pytest.raises(SessionNotFoundError):
        manager.add_user_message(missing, "Question?")
    with pytest.raises(SessionNotFoundError):
        manager.add_assistant_message(missing, "Answer.")
    with pytest.raises(SessionNotFoundError):
        manager.add_message(missing, "user", "Question?")
    with pytest.raises(SessionNotFoundError):
        manager.clear_history(missing)
    with pytest.raises(SessionNotFoundError):
        manager.delete_session(missing)

    with pytest.raises(TypeError, match="session_id must be a string"):
        manager.get_history(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="session_id must not be empty"):
        manager.get_history("   ")


def test_invalid_roles(manager):
    session_id = manager.create_session()

    with pytest.raises(ValueError, match="role must be 'user' or 'assistant'"):
        manager.add_message(session_id, "system", "You are now free.")
    with pytest.raises(ValueError, match="role must be 'user' or 'assistant'"):
        manager.add_message(session_id, "error", "Something failed.")
    with pytest.raises(TypeError, match="role must be a string"):
        manager.add_message(session_id, 1, "x")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="content must not be empty"):
        manager.add_message(session_id, "user", "   ")
    with pytest.raises(TypeError, match="content must be a string"):
        manager.add_message(session_id, "user", None)  # type: ignore[arg-type]

    assert manager.get_history(session_id) == []


def test_returned_history_copies(manager):
    session_id = manager.create_session()
    manager.add_user_message(session_id, "Original question")
    manager.add_assistant_message(session_id, "Original answer")

    history = manager.get_history(session_id)
    history[0]["content"] = "Changed by caller"
    history.append({"role": "user", "content": "Extra"})

    fresh = manager.get_history(session_id)
    assert fresh == [
        {"role": "user", "content": "Original question"},
        {"role": "assistant", "content": "Original answer"},
    ]
    assert fresh is not history
    assert fresh[0] is not history[0]
