"""Streamlit AppTest checks for app.py. No real API calls are made."""

from __future__ import annotations

import hashlib
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import TOP_K
from generation.llm_client import LLMAPIError
from generation.prompt_builder import SYSTEM_PROMPT
from ingestion.chunk_processor import TextChunk
from retrieval.semantic_search import SearchResult
from tests.helpers import build_pdf

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
ANSWER_PIECES = ["DocuQuery ", "answers from your PDF ", "[page 3]."]
ANSWER = "".join(ANSWER_PIECES)
MISSING_KEY_ERROR = (
    "Could not generate an answer. GROQ_API_KEY is not set. "
    "Add it to Project Secrets or the environment."
)


import numpy as np
import pytest

@pytest.fixture(autouse=True)
def _mock_embed(monkeypatch):
    monkeypatch.setattr(
        "retrieval.semantic_search.embed_text",
        lambda *args, **kwargs: np.ones(768, dtype="float32"),
    )


class FakeIndex:
    """Stand-in for SemanticIndex that records search calls."""

    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self.results = list(results) if results is not None else _results()
        self.calls: list[tuple[str, int]] = []

    def search(
        self,
        question: str,
        top_k: int = TOP_K,
        query_vector=None,
    ) -> list[SearchResult]:
        self.calls.append((question, top_k))
        return self.results[:top_k]


def _results() -> list[SearchResult]:
    return [
        SearchResult(
            TextChunk(
                "chunk_0001",
                "DocuQuery answers questions about PDFs.",
                (3, 4),
                0,
                40,
                file_name="guide.pdf",
            ),
            0.91,
            file_name="guide.pdf",
        ),
        SearchResult(
            TextChunk(
                "chunk_0002",
                "Sources show the real page numbers.",
                (7,),
                41,
                75,
                file_name="guide.pdf",
            ),
            0.72,
            file_name="guide.pdf",
        ),
    ]


def _document(index: FakeIndex) -> dict:
    return {
        "file_id": "seed-file-id",
        "file_name": "guide.pdf",
        "page_count": 8,
        "skipped_pages": (),
        "chunk_count": 2,
        "index": index,
    }


def _new_app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=30)


def _start_with_index() -> tuple[AppTest, FakeIndex]:
    index = FakeIndex()
    at = _new_app()
    at.session_state["document"] = _document(index)
    at.run()
    return at, index


def _install_fake_stream(monkeypatch, fail_after=None) -> list[list[dict[str, str]]]:
    """Replace generation.llm_client.stream_chat and record its inputs."""
    calls: list[list[dict[str, str]]] = []

    def fake_stream_chat(messages):
        calls.append([dict(message) for message in messages])

        def generator():
            for position, piece in enumerate(ANSWER_PIECES):
                yield piece
                if fail_after is not None and position == fail_after:
                    raise LLMAPIError(
                        "LLM connection failed during the answer: "
                        "connection dropped"
                    )

        return generator()

    monkeypatch.setattr("generation.llm_client.stream_chat", fake_stream_chat)
    return calls


def _ask(at: AppTest, question: str) -> None:
    at.chat_input[0].set_value(question)
    at.run()


def _values(elements) -> list[str]:
    return [element.value for element in elements]


def _sidebar_markdown(at: AppTest) -> list[str]:
    return _values(at.markdown) + _values(at.sidebar.markdown)


def test_application_startup():
    at = _new_app()
    at.run()

    assert not at.exception
    assert at.title[0].value == "DocuQuery"


def test_initial_interface():
    at = _new_app()
    at.run()

    assert not at.exception
    assert at.file_uploader[0].label == "Upload a PDF"
    assert at.file_uploader[0].allowed_type == [".pdf"]
    assert [button.label for button in at.sidebar.button] == [
        "New conversation",
        "Clear conversation",
    ]
    assert "Ask questions. Find answers. Explore your PDFs." in _values(at.caption)
    captions = _values(at.caption) + _values(at.sidebar.caption)
    assert "Upload a text-based PDF to get started." in captions
    assert "The assistant remembers the last 4 turns." in captions
    assert at.info[0].value == (
        "Upload a PDF in the sidebar to start asking questions."
    )
    assert len(at.chat_input) == 0

    warning_text = " ".join(_values(at.warning))
    assert "GROQ_API_KEY" in warning_text
    assert "GEMINI_API_KEY" in warning_text


def test_pdf_upload_and_processing(monkeypatch):
    build_calls = []

    def fake_build_index(chunks, *args, **kwargs):
        build_calls.append(list(chunks))
        return FakeIndex()

    monkeypatch.setattr("retrieval.semantic_search.build_index", fake_build_index)
    at = _new_app()
    at.run()

    pdf = build_pdf(["Hello from page one.", "Second page text."])
    at.file_uploader[0].set_value(("guide.pdf", pdf, "application/pdf"))
    at.run()

    assert not at.exception
    document = at.session_state["document"]
    assert document["file_name"] == "guide.pdf"
    assert document["file_id"] == hashlib.sha256(pdf).hexdigest()
    assert document["page_count"] == 2
    assert document["skipped_pages"] == ()
    assert len(build_calls) == 1
    assert document["chunk_count"] == len(build_calls[0])
    assert document["chunk_count"] >= 1
    assert isinstance(document["index"], FakeIndex)

    markdown = _sidebar_markdown(at)
    assert "**File:** guide.pdf" in markdown
    assert (
        f"**Pages:** 2 | **Chunks:** {document['chunk_count']}" in markdown
    )
    assert "Document ready" in _values(at.success) + _values(at.sidebar.success)
    assert at.session_state["messages"] == []
    assert len(at.chat_input) == 1


def test_invalid_pdf_handling(monkeypatch):
    import ingestion.pdf_extractor as extractor

    real_extract_pages = extractor.extract_pages
    calls = []

    def spy_extract_pages(path):
        calls.append(Path(path).name)
        return real_extract_pages(path)

    monkeypatch.setattr(extractor, "extract_pages", spy_extract_pages)
    at = _new_app()
    at.run()

    broken = b"%PDF-1.4\nthis is not a valid pdf"
    at.file_uploader[0].set_value(("broken.pdf", broken, "application/pdf"))
    at.run()

    assert not at.exception
    assert at.session_state["document"] is None
    errors = " ".join(_values(at.error) + _values(at.sidebar.error))
    assert "Could not read this PDF." in errors
    assert "broken.pdf" in errors
    assert calls == ["broken.pdf"]
    failed = at.session_state["failed_file"]
    assert failed["file_id"] == hashlib.sha256(broken).hexdigest()

    # A rerun with the same failed file does not try to process it again.
    at.run()
    assert calls == ["broken.pdf"]
    errors = " ".join(_values(at.error) + _values(at.sidebar.error))
    assert "Could not read this PDF." in errors

    # The uploader blocks non-PDF files. The internal check also rejects them.
    import app

    import pytest

    with pytest.raises(ValueError, match="Only PDF files are supported"):
        app._process_pdf("notes.txt", b"plain text")
    with pytest.raises(ValueError, match="The uploaded file is empty"):
        app._process_pdf("empty.pdf", b"")


def test_document_state_persistence(monkeypatch):
    def fail_build_index(chunks, *args, **kwargs):
        raise AssertionError("build_index must not run on reruns")

    monkeypatch.setattr("retrieval.semantic_search.build_index", fail_build_index)
    at, index = _start_with_index()
    first_index = at.session_state["document"]["index"]

    at.run()
    at.run()

    assert not at.exception
    assert at.session_state["document"]["index"] is first_index
    assert at.session_state["document"]["file_name"] == "guide.pdf"
    assert "**File:** guide.pdf" in _sidebar_markdown(at)
    assert "Document ready" in _values(at.success) + _values(at.sidebar.success)
    assert len(at.chat_input) == 1


def test_question_submission(monkeypatch):
    calls = _install_fake_stream(monkeypatch)
    at, index = _start_with_index()

    _ask(at, "What is DocuQuery?")

    assert not at.exception
    assert len(calls) == 1
    messages = at.session_state["messages"]
    assert messages[0] == {"role": "user", "content": "What is DocuQuery?"}
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == ANSWER
    markdown = _sidebar_markdown(at)
    assert "What is DocuQuery?" in markdown
    assert ANSWER in markdown


def test_retrieval_integration(monkeypatch):
    _install_fake_stream(monkeypatch)
    at, index = _start_with_index()

    _ask(at, "What does the PDF say?")

    assert not at.exception
    assert TOP_K == 5
    assert index.calls == [("What does the PDF say?", TOP_K)]


def test_prompt_construction(monkeypatch):
    calls = _install_fake_stream(monkeypatch)
    at, index = _start_with_index()

    _ask(at, "What is DocuQuery?")

    assert not at.exception
    assert len(calls) == 1
    prompt = calls[0]
    assert [message["role"] for message in prompt] == ["system", "user"]
    assert prompt[0]["content"] == SYSTEM_PROMPT

    user_message = prompt[1]["content"]
    assert "--- BEGIN PDF CONTEXT ---" in user_message
    assert "--- END PDF CONTEXT ---" in user_message
    assert "[Source 1 | guide.pdf, pages 3, 4]" in user_message
    assert "[Source 2 | guide.pdf, page 7]" in user_message
    assert "DocuQuery answers questions about PDFs." in user_message
    assert "Sources show the real page numbers." in user_message
    assert user_message.endswith("Question: What is DocuQuery?")


def test_mocked_llm_streaming(monkeypatch):
    calls = _install_fake_stream(monkeypatch)
    at, index = _start_with_index()

    _ask(at, "What is DocuQuery?")

    assert not at.exception
    assert len(calls) == 1
    messages = at.session_state["messages"]
    assert messages[1]["content"] == "".join(ANSWER_PIECES)
    assert ANSWER in _values(at.markdown)


def test_source_display(monkeypatch):
    _install_fake_stream(monkeypatch)
    at, index = _start_with_index()

    _ask(at, "What is DocuQuery?")

    assert not at.exception
    markdown = "\n".join(_sidebar_markdown(at))
    assert "**Sources**" in markdown
    assert "- Source 1: guide.pdf, pages 3, 4" in markdown
    assert "- Source 2: guide.pdf, page 7" in markdown

    expanders = {expander.label: expander for expander in at.expander}
    assert "View retrieved passages" in expanders
    passage_markdown = _values(expanders["View retrieved passages"].markdown)
    assert "**Source 1 (pages 3, 4)**" in passage_markdown
    assert "**Source 2 (page 7)**" in passage_markdown
    assert "DocuQuery answers questions about PDFs." in passage_markdown
    assert "Sources show the real page numbers." in passage_markdown


def test_follow_up_questions(monkeypatch):
    calls = _install_fake_stream(monkeypatch)
    at, index = _start_with_index()

    _ask(at, "What is DocuQuery?")
    _ask(at, "What about sources?")

    assert not at.exception
    assert len(calls) == 2
    assert [message["role"] for message in calls[1]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert calls[1][1] == {"role": "user", "content": "What is DocuQuery?"}
    assert calls[1][2] == {"role": "assistant", "content": ANSWER}
    assert calls[1][3]["content"].endswith("Question: What about sources?")
    assert calls[1][0]["content"] == SYSTEM_PROMPT

    history = at.session_state["manager"].get_history(
        at.session_state["session_id"]
    )
    assert len(history) == 4
    assert [message["role"] for message in history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert index.calls == [
        ("What is DocuQuery?", TOP_K),
        ("What about sources?", TOP_K),
    ]


def test_new_conversation(monkeypatch):
    _install_fake_stream(monkeypatch)
    at, index = _start_with_index()
    _ask(at, "First question?")
    old_session_id = at.session_state["session_id"]
    manager = at.session_state["manager"]
    assert len(manager.get_history(old_session_id)) == 2

    button = next(
        item for item in at.button if item.label == "New conversation"
    )
    button.click()
    at.run()

    assert not at.exception
    new_session_id = at.session_state["session_id"]
    assert new_session_id != old_session_id
    assert manager.get_history(new_session_id) == []
    assert at.session_state["messages"] == []
    assert at.session_state["document"] is not None
    assert len(at.chat_message) == 0

    # The new session accepts a question and keeps only the new turn.
    _ask(at, "New question?")
    history = manager.get_history(new_session_id)
    assert [message["content"] for message in history] == [
        "New question?",
        ANSWER,
    ]


def test_clear_conversation(monkeypatch):
    _install_fake_stream(monkeypatch)
    at, index = _start_with_index()
    _ask(at, "First question?")
    session_id = at.session_state["session_id"]
    manager = at.session_state["manager"]
    assert len(manager.get_history(session_id)) == 2

    button = next(
        item for item in at.button if item.label == "Clear conversation"
    )
    button.click()
    at.run()

    assert not at.exception
    assert at.session_state["session_id"] == session_id
    assert manager.get_history(session_id) == []
    assert at.session_state["messages"] == []
    assert at.session_state["document"] is not None

    _ask(at, "New question?")
    history = manager.get_history(session_id)
    assert [message["content"] for message in history] == [
        "New question?",
        ANSWER,
    ]


def test_missing_api_key_handling():
    # conftest removes GROQ_API_KEY, so the real stream_chat raises the error.
    at, index = _start_with_index()

    _ask(at, "What is the answer?")

    assert not at.exception
    errors = _values(at.error)
    assert MISSING_KEY_ERROR in errors
    manager = at.session_state["manager"]
    session_id = at.session_state["session_id"]
    assert manager.get_history(session_id) == []
    messages = at.session_state["messages"]
    assert [message["role"] for message in messages] == ["user", "error"]
    assert index.calls == [("What is the answer?", TOP_K)]


def test_interrupted_llm_stream(monkeypatch):
    _install_fake_stream(monkeypatch, fail_after=0)
    at, index = _start_with_index()

    _ask(at, "What is the answer?")

    assert not at.exception
    errors = " ".join(_values(at.error))
    assert (
        "Could not generate an answer. LLM connection failed during the "
        "answer: connection dropped"
    ) in errors
    manager = at.session_state["manager"]
    session_id = at.session_state["session_id"]
    assert manager.get_history(session_id) == []
    messages = at.session_state["messages"]
    assert [message["role"] for message in messages] == ["user", "error"]
    assert not any(message["role"] == "assistant" for message in messages)


def test_no_repeated_document_processing_on_reruns(monkeypatch):
    build_calls = []

    def fake_build_index(chunks, *args, **kwargs):
        build_calls.append(chunks)
        return FakeIndex()

    monkeypatch.setattr("retrieval.semantic_search.build_index", fake_build_index)
    at = _new_app()
    at.run()

    pdf = build_pdf(["Rerun test text."])
    at.file_uploader[0].set_value(("guide.pdf", pdf, "application/pdf"))
    at.run()
    assert len(build_calls) == 1
    index = at.session_state["document"]["index"]

    for _ in range(3):
        at.run()
        assert len(build_calls) == 1
        assert at.session_state["document"]["index"] is index

    # Uploading the same bytes again reuses the ready document.
    at.file_uploader[0].set_value(("guide.pdf", pdf, "application/pdf"))
    at.run()
    assert len(build_calls) == 1
    assert at.session_state["document"]["index"] is index
    assert at.session_state["document"]["file_name"] == "guide.pdf"


def test_two_document_uploads_keep_history(monkeypatch):
    build_calls = []

    def fake_build_index(chunks, *args, **kwargs):
        build_calls.append(list(chunks))
        return FakeIndex()

    monkeypatch.setattr("retrieval.semantic_search.build_index", fake_build_index)
    at = _new_app()
    at.run()

    pdf = build_pdf(["Hello from page one."])
    at.file_uploader[0].set_value(("first.pdf", pdf, "application/pdf"))
    at.run()
    assert len(build_calls) == 1

    calls = _install_fake_stream(monkeypatch)
    _ask(at, "First question?")
    assert len(at.session_state["messages"]) == 2

    second_pdf = build_pdf(["Second document text."])
    at.file_uploader[0].set_value(("second.pdf", second_pdf, "application/pdf"))
    at.run()
    assert len(build_calls) == 2
    assert len(at.session_state["documents"]) == 2
    assert len(at.session_state["active_documents"]) == 2
    assert len(at.session_state["messages"]) == 2


def test_duplicate_upload_reuses_document(monkeypatch):
    build_calls = []

    def fake_build_index(chunks, *args, **kwargs):
        build_calls.append(list(chunks))
        return FakeIndex()

    monkeypatch.setattr("retrieval.semantic_search.build_index", fake_build_index)
    at = _new_app()
    at.run()

    pdf = build_pdf(["Hello from page one."])
    file_id = hashlib.sha256(pdf).hexdigest()
    at.file_uploader[0].set_value(("guide.pdf", pdf, "application/pdf"))
    at.run()
    assert len(build_calls) == 1
    first_index = at.session_state["documents"][file_id]["index"]

    # Upload the same bytes again.
    at.file_uploader[0].set_value(("guide.pdf", pdf, "application/pdf"))
    at.run()
    assert len(build_calls) == 1
    assert at.session_state["documents"][file_id]["index"] is first_index
    assert file_id in at.session_state["active_documents"]


def test_remove_document(monkeypatch):
    build_calls = []

    def fake_build_index(chunks, *args, **kwargs):
        build_calls.append(list(chunks))
        return FakeIndex()

    monkeypatch.setattr("retrieval.semantic_search.build_index", fake_build_index)
    at = _new_app()
    at.run()

    pdf = build_pdf(["Hello from page one."])
    at.file_uploader[0].set_value(("guide.pdf", pdf, "application/pdf"))
    at.run()
    assert len(at.session_state["documents"]) == 1

    # Click Remove.
    remove_button = next(
        button for button in at.button if button.label == "Remove"
    )
    remove_button.click()
    at.run()
    assert len(at.session_state["documents"]) == 0
    assert len(at.session_state["active_documents"]) == 0
    assert at.session_state["document"] is None
