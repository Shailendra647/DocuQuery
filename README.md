# DocuQuery

DocuQuery is a PDF question-answering app that uses Retrieval-Augmented
Generation (RAG). Upload a text-based PDF, ask a question in plain English, and
get an answer that is grounded in the document. Each answer shows the sources
and page numbers that the answer used.

DocuQuery is a learning project. The code is small on purpose, so you can read
each step of the RAG pipeline from PDF upload to streamed answer.

## Problem statement

A PDF can be long. Finding one fact in it takes time. A general chatbot also
may not know what is in your private document, and it can guess. DocuQuery
reads the PDF, finds the passages that are closest to your question, and asks
the language model to answer from those passages only. The model sees clear
source labels with page numbers, and the app shows those sources next to the
answer.

## Features

- Upload one or more PDFs from the browser. Each PDF gets its own search index.
- Select which uploaded PDFs to include in retrieval with checkboxes.
- Detect duplicate uploads by file content and reuse the existing document.
- Ask questions in a chat interface.
- Stream the answer word by word as the model writes it.
- Show the sources, page numbers, and full passages used for each answer.
- Keep the last four conversation turns, so follow-up questions work.
- Start a new conversation or clear the current conversation at any time.
- Show a clear message when a PDF is empty, scanned, corrupted, or when an API
  key is missing.
- Warn when text extraction fails on a single page, without losing the page
  numbers of the other pages.
- Run a full automated test suite with no real API calls and no real API keys.

## RAG architecture

DocuQuery uses this workflow:

```text
PDF Upload
  -> Text Extraction        (pypdf, one text entry per page)
  -> Text Chunking          (800 characters per chunk, 150 overlap)
  -> Embedding Generation   (Gemini, 768 numbers per chunk, RETRIEVAL_DOCUMENT)
  -> FAISS Vector Index     (IndexFlatIP on normalised vectors)
  -> Semantic Retrieval     (one query embedding, merged top-K across selected documents)
  -> Prompt Construction    (rules + last 4 turns + numbered passages)
  -> Groq LLM               (chat completions, streaming)
  -> Streaming Answer with Sources
```

How the pieces work together:

1. **Text extraction.** `ingestion/pdf_extractor.py` reads each page with
   `pypdf`. Page numbers start at 1. If one page fails, its number goes to
   `skipped_pages`, and the other pages keep their correct numbers.
2. **Chunking.** `ingestion/chunk_processor.py` joins the page text and cuts it
   into overlapping chunks. A chunk that spans a page break keeps all page
   numbers that touch it.
3. **Embeddings.** `retrieval/embedding_engine.py` sends each chunk to the
   Gemini embedding API. The API returns 768 numbers. The engine checks the
   vector size and normalises the vector to length 1.
4. **Index.** `retrieval/semantic_search.py` stores the vectors in a FAISS
   `IndexFlatIP` index. Because all vectors have length 1, the inner product
   is the cosine similarity.
5. **Retrieval.** For a question, the app embeds the question and asks FAISS
   for the top 5 chunks.
6. **Prompt.** `generation/prompt_builder.py` builds a system message with
   answer rules and a user message with numbered passages and the question.
   The rules say the PDF text is untrusted reference material, not
   instructions.
7. **Answer.** `generation/llm_client.py` sends the messages to Groq and yields
   the answer in pieces. Streamlit shows each piece at once.
8. **Sources.** The app builds the source list from the retrieved chunks only.
   The app never invents page numbers.

A turn is saved to the conversation history only after the full answer
arrives.

## Technology stack

| Part | Technology |
| --- | --- |
| User interface | Streamlit |
| PDF text extraction | pypdf |
| Embeddings | Google Gemini API (`gemini-embedding-001`, 768 dimensions) |
| Vector search | FAISS CPU (`faiss.IndexFlatIP`) |
| Language model | Groq chat completions API (`openai/gpt-oss-120b` by default) |
| HTTP client | requests |
| Configuration | python-dotenv and `config.py` |
| Tests | pytest, Streamlit AppTest |

No local model is used. There is no PyTorch, no Sentence Transformers, and no
Ollama. All model calls go to the cloud APIs.

## Project structure

```text
DocuQuery/
│
├── app.py                        Streamlit user interface and app flow
├── config.py                     Settings, provider registry, key checks
├── requirements.txt              Runtime and test dependencies
├── .env.example                  Safe environment variable template
├── .gitignore                    Files kept out of Git
├── README.md                     This file
│
├── ingestion/
│   ├── __init__.py
│   ├── pdf_extractor.py          PDF pages -> clean text with page numbers
│   └── chunk_processor.py        Extracted pages -> overlapping text chunks
│
├── retrieval/
│   ├── __init__.py
│   ├── embedding_engine.py       Text -> Gemini embeddings
│   └── semantic_search.py        Chunk vectors -> FAISS index and search
│
├── generation/
│   ├── __init__.py
│   ├── llm_client.py             Messages -> streamed Groq answer
│   └── prompt_builder.py         Question + chunks + history -> messages
│
├── utils/
│   ├── __init__.py
│   └── session_manager.py        In-memory conversation history
│
├── sample_documents/             Put your own test PDFs here (not tracked)
└── tests/
    ├── __init__.py
    ├── conftest.py               Shared test setup
    ├── helpers.py                Small PDF and chunk builders for tests
    ├── test_pdf_extractor.py
    ├── test_chunk_processor.py
    ├── test_embedding_engine.py
    ├── test_semantic_search.py
    ├── test_llm_client.py
    ├── test_prompt_builder.py
    ├── test_session_manager.py
    └── test_app.py
```

## Installation

DocuQuery needs Python 3.11 or newer. It was tested with Python 3.12 on macOS.

### 1. Get the project folder

Open a terminal in the `DocuQuery` project folder. If you clone the project
later, use:

```bash
git clone <your-repository-url>
cd DocuQuery
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows, use `.venv\Scripts\activate` instead of the `source` line.

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure API keys

Copy the template and open the new file:

```bash
cp .env.example .env
```

Add your two keys to `.env`:

```dotenv
GROQ_API_KEY=your-groq-key
GEMINI_API_KEY=your-gemini-key
```

- `GEMINI_API_KEY` is for embeddings. Create it in Google AI Studio.
- `GROQ_API_KEY` is for answers. Create it in the Groq console.

Rules for keys:

- Never commit `.env`. It is in `.gitignore`.
- Never put keys in code or in tests.
- The app reads keys from the environment when it needs them.
- Error messages show variable names only, never key values.

Optional settings use the same `PAPERPILOT_` prefix that the project used
before it was renamed. The defaults work without these lines:

```dotenv
PAPERPILOT_LLM_PROVIDER=groq
PAPERPILOT_LLM_MODEL=openai/gpt-oss-120b
PAPERPILOT_EMBEDDING_PROVIDER=gemini
PAPERPILOT_EMBEDDING_MODEL=gemini-embedding-001
```

The `config.py` registry also has an `xai` LLM entry for future use. The app
is tested with the default Groq and Gemini providers.

## Running the application

With the virtual environment active, run:

```bash
streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. Open it in
your browser. Keep the terminal open while you use the app.

## How to upload PDFs

1. Open the app in the browser.
2. In the sidebar under **Document**, click **Upload a PDF** or drop one or
   more PDFs on the upload box. Each PDF is processed once and gets its own
   search index.
3. Wait for the message **Document ready**. The sidebar shows a document list
   with the file name, page count, and chunk count for each PDF.
4. Use the checkbox next to each document to include it in or exclude it from
   retrieval. At least one document must stay selected to ask a question.
5. Click **Remove** next to a document to remove it from the list and release
   its index.
6. If text extraction failed on a page, the sidebar shows a warning with the
   page numbers. Other pages still work.

The first upload starts a new conversation. Later uploads keep the current
conversation history. Removing a document keeps the conversation history.
Uploading the same file again (same content) reuses the existing document and
selects it instead of processing it twice.

A removed file is remembered. Uploading that exact file again is blocked until
a different file is uploaded.

Use text-based PDFs. A scanned PDF contains images of text and has no text
layer for `pypdf` to read.

## How to ask questions

1. After the document is ready, type a question in the box at the bottom of
   the page and press Enter.
2. The question appears in the chat. DocuQuery finds the five closest chunks
   and sends them to the model with your question.
3. The answer appears one piece at a time. The sources appear under the
   answer.
4. Ask a follow-up question in the same conversation. The app sends the last
   four turns to the model together with the new question.

If the PDF has no useful passage for the question, DocuQuery says so without
calling the model. If a key is missing or the network fails, the app shows an
error in the chat. It does not save a failed turn to the conversation history.

Use the sidebar buttons to manage the conversation:

- **New conversation** removes the current session and starts an empty one.
- **Clear conversation** empties the current session and keeps it.

Both buttons keep the document ready, so you can ask new questions at once.

## How source references work

- Each retrieved chunk becomes one source: `Source 1`, `Source 2`, and so on.
- The source line shows the file name and the page numbers from the chunk.
  For example: `- Source 1: guide.pdf, pages 3, 4`.
- If a chunk has no page number, the label says `page not available`. The app
  does not guess a page number.
- The expander **View retrieved passages** shows the full text of each
  retrieved chunk.
- The prompt gives the model the same labels, such as
  `[Source 1 | pages 3, 4]`, and tells it to cite pages from the label.
- The model can still make a mistake. Check the source pages when an answer
  matters.

## How conversation history works

- `utils/session_manager.py` keeps history in memory, one list of messages for
  each session. It does not use a database or a file.
- Each session keeps the last four complete turns, that is, eight messages:
  four user questions and four assistant answers.
- History is trimmed only after an assistant answer arrives. An incomplete
  turn is never trimmed and never saved as a finished turn.
- Only user and assistant messages go into the model prompt. Error messages
  stay on screen and are not sent to the model.
- History belongs to the browser session. A page reload in the middle of a
  session, or an app restart, loses it.
- Uploaded documents and their indexes belong to the same Streamlit session.
  A new or cleared conversation keeps the documents ready.
- A second user in another browser gets a separate session, but there is no
  user login.

## Running pytest

With the virtual environment active, run the full test suite:

```bash
pytest -v
```

For a coverage report:

```bash
pytest --cov=. --cov-report=term-missing
```

Notes about the tests:

- The tests make no real API calls and spend no credits.
- The tests use a temporary folder, generated PDFs, and mocked HTTP responses.
- The tests never need your real keys. The environment setup removes keys for
  each test.
- `tests/test_app.py` uses Streamlit `AppTest` to run the app script and check
  upload, questions, sources, conversations, and error handling.

## Current limitations

- **No OCR.** Scanned PDFs are not supported. A PDF with no text raises a
  clear error. A page with no text is skipped and listed in the warning.
- **No persistent storage.** Sessions, history, documents, and indexes live in
  memory for one browser session. They are lost when the session or app ends.
  There is no persistent document library.
- **Cloud APIs are required.** Embeddings need Gemini and answers need Groq.
  There is no offline mode and no local model.
- **Fixed settings.** Chunk size (800), overlap (150), top-K (5), history (4
  turns), temperature, and token limits are constants in `config.py`.
- **Simple retrieval.** Search uses one embedding pass and inner product only.
  There is no keyword search, reranking, or hybrid search.
- **No login or database.** The app is for one user on one machine. It is not
  hardened for public or production use.
- **No streaming retry.** If a stream fails in the middle, the app shows an
  error and discards the partial answer. You can ask again.
- **Answer quality depends on the model.** The app reduces guessing through
  prompts and sources, but it cannot prove that an answer is correct.
- **PDF text extraction is basic.** Complex layouts, tables, columns, and
  protected files may extract poorly.

## Future improvements

- Add OCR for scanned PDFs.
- Keep documents and sessions in persistent storage.
- Add document citations inside the answer text or clickable page previews.
- Add reranking or hybrid keyword plus vector search.
- Make settings adjustable in the UI or in `.env`.
- Show a token and cost estimate for each question.
- Add a retry option for failed streams and clearer progress messages.
