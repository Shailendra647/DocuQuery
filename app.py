"""DocuQuery: ask questions about PDFs with retrieval-augmented answers."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import streamlit as st

from config import MAX_HISTORY_TURNS, TOP_K, missing_keys
from generation.llm_client import LLMError, stream_chat
from generation.prompt_builder import build_messages
from ingestion.chunk_processor import chunk_document
from ingestion.pdf_extractor import PdfExtractionError, extract_pages
from retrieval.embedding_engine import EmbeddingError
from retrieval.semantic_search import (
    SearchResult,
    build_index,
    search_indexes,
)
from utils.session_manager import SessionManager, SessionNotFoundError


def _pages_label(page_numbers: tuple[int, ...]) -> str:
    """Return a short page label without inventing missing pages."""
    if not page_numbers:
        return "page not available"
    if len(page_numbers) == 1:
        return f"page {page_numbers[0]}"
    return "pages " + ", ".join(str(number) for number in page_numbers)


def _init_state() -> None:
    """Create the objects that must live across Streamlit reruns."""
    if "manager" not in st.session_state:
        st.session_state.manager = SessionManager()
    if "session_id" not in st.session_state:
        st.session_state.session_id = (
            st.session_state.manager.create_session()
        )
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "documents" not in st.session_state:
        st.session_state.documents = {}
    if "active_documents" not in st.session_state:
        st.session_state.active_documents = set()
    if "document" not in st.session_state:
        st.session_state.document = None
    if "failed_file" not in st.session_state:
        st.session_state.failed_file = None
    if "removed_files" not in st.session_state:
        st.session_state.removed_files = set()
    _sync_document_compat()


def _sync_document_compat() -> None:
    """Keep the old single-document key in line with the new collection."""
    documents = st.session_state.documents
    if not documents and st.session_state.document is not None:
        doc = st.session_state.document
        documents[doc["file_id"]] = doc
        st.session_state.documents = documents
        st.session_state.active_documents = {doc["file_id"]}
    if documents and st.session_state.document is None:
        selected = st.session_state.active_documents & set(documents)
        chosen_id = next(iter(selected), None)
        if chosen_id is None:
            chosen_id = next(iter(documents))
        st.session_state.document = documents[chosen_id]
    if documents and st.session_state.document is not None:
        current_id = st.session_state.document.get("file_id")
        if current_id not in documents:
            selected = st.session_state.active_documents & set(documents)
            chosen_id = next(iter(selected), None)
            if chosen_id is None:
                chosen_id = next(iter(documents))
            st.session_state.document = documents[chosen_id]


def _start_new_conversation() -> None:
    """Delete the active session and start a new, empty one."""
    manager = st.session_state.manager
    try:
        manager.delete_session(st.session_state.session_id)
    except SessionNotFoundError:
        pass
    st.session_state.session_id = manager.create_session()
    st.session_state.messages = []


def _clear_conversation() -> None:
    """Remove the history and the shown messages of the active session."""
    st.session_state.manager.clear_history(st.session_state.session_id)
    st.session_state.messages = []


def _process_pdf(file_name: str, data: bytes, document_id: str = "") -> dict:
    """Extract, chunk and index one uploaded PDF.

    Raises PdfExtractionError, EmbeddingError or ValueError on failure.
    """
    safe_name = Path(file_name).name
    if not safe_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")
    if not data:
        raise ValueError("The uploaded file is empty.")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / safe_name
        temp_path.write_bytes(data)
        extracted = extract_pages(temp_path)

    chunks = chunk_document(
        extracted, document_id=document_id, file_name=extracted.file_name
    )
    if not chunks:
        raise ValueError("No usable text chunks were created from this PDF.")

    index = build_index(
        chunks, document_id=document_id, file_name=extracted.file_name
    )
    return {
        "file_id": document_id,
        "file_name": extracted.file_name,
        "page_count": extracted.page_count,
        "skipped_pages": extracted.skipped_pages,
        "chunk_count": len(chunks),
        "chunks": chunks,
        "index": index,
    }


def _load_document(file_name: str, data: bytes, file_id: str) -> None:
    """Process an upload, then update the document collection."""
    error_message = None
    was_empty = not bool(st.session_state.documents)
    try:
        with st.spinner(f"Processing {Path(file_name).name}..."):
            document = _process_pdf(file_name, data, document_id=file_id)
    except PdfExtractionError as exc:
        error_message = f"Could not read this PDF. {exc}"
    except EmbeddingError as exc:
        error_message = f"Could not build the search index. {exc}"
    except ValueError as exc:
        error_message = str(exc)
    except Exception as exc:
        error_message = f"Unexpected error while processing this PDF: {exc}"

    if error_message is not None:
        st.session_state.failed_file = {
            "file_id": file_id,
            "message": error_message,
        }
        st.error(error_message)
        return

    st.session_state.documents[file_id] = document
    st.session_state.active_documents.add(file_id)
    st.session_state.failed_file = None
    st.session_state.document = document
    _sync_document_compat()

    if was_empty:
        _start_new_conversation()


def _remove_document(file_id: str) -> None:
    """Remove one document and release its index."""
    documents = st.session_state.documents
    documents.pop(file_id, None)
    st.session_state.documents = documents
    st.session_state.active_documents.discard(file_id)
    st.session_state.removed_files.add(file_id)
    current = st.session_state.document
    if current is not None and current.get("file_id") == file_id:
        st.session_state.document = None
    _sync_document_compat()


def _document_sidebar() -> None:
    """Show upload, document list, selection and conversation controls."""
    with st.sidebar:
        st.header("Document")
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

        if uploaded is not None:
            data = uploaded.getvalue()
            file_id = hashlib.sha256(data).hexdigest()
            documents = st.session_state.documents
            failed = st.session_state.failed_file
            removed = st.session_state.removed_files
            # A newly chosen file clears the removal memory.
            if removed and file_id not in removed:
                removed.clear()
            if file_id in documents:
                st.session_state.active_documents.add(file_id)
                st.session_state.failed_file = None
                st.session_state.document = documents[file_id]
                _sync_document_compat()
            elif file_id in removed:
                # The user removed this file; do not process it again
                # until a different file is uploaded.
                pass
            elif failed is not None and failed["file_id"] == file_id:
                st.error(failed["message"])
            else:
                _load_document(uploaded.name, data, file_id)

        documents = st.session_state.documents
        if documents:
            st.markdown("**Documents**")
            for file_id, document in list(documents.items()):
                st.markdown(f"**File:** {document['file_name']}")
                checked = file_id in st.session_state.active_documents
                new_checked = st.checkbox(
                    document["file_name"], value=checked, key=f"select_{file_id}"
                )
                if new_checked:
                    st.session_state.active_documents.add(file_id)
                else:
                    st.session_state.active_documents.discard(file_id)

                info_col, remove_col = st.columns([3, 1])
                with info_col:
                    st.markdown(
                        f"**Pages:** {document['page_count']} | "
                        f"**Chunks:** {document['chunk_count']}"
                    )
                    st.caption(
                        f"Pages: {document['page_count']} | "
                        f"Chunks: {document['chunk_count']}"
                    )
                with remove_col:
                    if st.button("Remove", key=f"remove_{file_id}"):
                        _remove_document(file_id)
                        st.rerun()

                if document.get("skipped_pages"):
                    skipped = ", ".join(
                        str(page) for page in document["skipped_pages"]
                    )
                    st.warning(
                        f"Text extraction failed on page(s): {skipped}"
                    )
            st.success("Document ready")
        else:
            st.caption("Upload a text-based PDF to get started.")

        st.divider()
        st.header("Conversation")
        st.button("New conversation", on_click=_start_new_conversation)
        st.button("Clear conversation", on_click=_clear_conversation)
        st.caption(
            f"The assistant remembers the last {MAX_HISTORY_TURNS} turns."
        )


def _build_sources(results: list[SearchResult]) -> list[dict]:
    """Turn retrieved chunks into source records for display only."""
    sources = []
    for number, result in enumerate(results, start=1):
        chunk = result.chunk
        file_name = result.file_name or getattr(chunk, "file_name", "")
        sources.append(
            {
                "number": number,
                "file_name": file_name,
                "page_numbers": tuple(chunk.page_numbers),
                "text": chunk.text,
            }
        )
    return sources


def _show_sources(sources: list[dict]) -> None:
    """Show source numbers, file name and pages, plus the passages."""
    if not sources:
        return
    lines = [
        f"- Source {source['number']}: {source['file_name']}, "
        f"{_pages_label(source['page_numbers'])}"
        for source in sources
    ]
    st.markdown("**Sources**\n\n" + "\n".join(lines))
    with st.expander("View retrieved passages"):
        for source in sources:
            pages = _pages_label(source["page_numbers"])
            st.markdown(f"**Source {source['number']} ({pages})**")
            st.write(source["text"])


def _render_chat() -> None:
    """Show all messages of the current conversation."""
    for message in st.session_state.messages:
        role = message["role"]
        if role == "error":
            st.error(message["content"])
            continue
        with st.chat_message(role):
            st.markdown(message["content"])
            _show_sources(message.get("sources", []))


def _error_entry(message: str) -> None:
    """Show an error in the chat area and keep it for reruns."""
    st.session_state.messages.append({"role": "error", "content": message})
    st.error(message)


def _selected_documents() -> list[dict]:
    """Return the documents currently selected by the user."""
    documents = st.session_state.documents
    active = st.session_state.active_documents
    return [
        documents[file_id]
        for file_id in documents
        if file_id in active
    ]


def _answer_question(question: str) -> None:
    """Retrieve context, stream an answer, then save the turn."""
    question = question.strip() if isinstance(question, str) else ""
    if not question:
        _error_entry("Please type a question.")
        return

    selected_documents = _selected_documents()
    if not selected_documents:
        if st.session_state.documents:
            _error_entry("Select at least one document.")
        else:
            _error_entry("Upload a PDF first.")
        return

    manager = st.session_state.manager
    session_id = st.session_state.session_id

    # 1. Read the saved history before the new question is added.
    history = manager.get_history(session_id)

    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # 2. Retrieve the most relevant chunks from selected documents only.
    indexes = [document["index"] for document in selected_documents]
    try:
        results = search_indexes(indexes, question, top_k=TOP_K)
    except EmbeddingError as exc:
        _error_entry(f"Could not search the PDF. {exc}")
        return

    if not results:
        answer = (
            "I could not find relevant passages in the selected PDFs "
            "for that question."
        )
        with st.chat_message("assistant"):
            st.markdown(answer)
        manager.add_user_message(session_id, question)
        manager.add_assistant_message(session_id, answer)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": []}
        )
        return

    # 3. Build the grounded prompt.
    try:
        prompt_messages = build_messages(
            question, results, chat_history=history
        )
    except (TypeError, ValueError) as exc:
        _error_entry(f"Could not build the prompt. {exc}")
        return

    # 4. Stream the answer.
    sources = _build_sources(results)
    error_text = None
    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_chat(prompt_messages))
        except LLMError as exc:
            error_text = f"Could not generate an answer. {exc}"
        else:
            _show_sources(sources)

    if error_text is not None:
        _error_entry(error_text)
        return

    # 5 and 6. Save the turn only after the full answer arrived.
    manager.add_user_message(session_id, question)
    manager.add_assistant_message(session_id, answer)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )


def main() -> None:
    """Draw the DocuQuery page and handle one user interaction."""
    st.set_page_config(page_title="DocuQuery")
    _init_state()

    st.title("DocuQuery")
    st.caption("Ask questions. Find answers. Explore your PDFs.")

    missing = missing_keys()
    if missing:
        st.warning(
            "Missing API key(s): "
            + ", ".join(missing)
            + ". Add them to your .env file or Project Secrets, "
            "then restart the app."
        )

    _document_sidebar()
    _render_chat()

    selected_documents = _selected_documents()
    if selected_documents:
        question = st.chat_input("Ask a question about the selected PDFs")
        if question:
            _answer_question(question)
    else:
        if st.session_state.documents:
            st.info("Select at least one document in the sidebar.")
        else:
            st.info("Upload a PDF in the sidebar to start asking questions.")


if __name__ == "__main__":
    main()
