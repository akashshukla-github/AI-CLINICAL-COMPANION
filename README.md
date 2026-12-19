# AI Clinical Companion

**B.Tech capstone team project · Retrieval-augmented generation (RAG) · Educational prototype**

An educational medical-document question-answering prototype built around retrieval-augmented generation (RAG). It retrieves text from a PDF-derived Pinecone index, passes the retrieved excerpts to a Hugging Face-hosted chat model, and displays the response together with retrieved reference metadata.

**Research/portfolio prototype — not a clinically validated medical device.** Do not use for diagnosis, treatment, dosing, emergencies, or identifiable patient information.

## Features

- PDF ingestion and recursive character-based chunking (500 characters, 20-character overlap).
- 384-dimensional sentence embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Pinecone cosine similarity retrieval of the top three chunks.
- LangChain prompt and document-combination pipeline with a configurable Hugging Face chat model (default: Llama 3.1 8B Instruct).
- Retrieval-source labels, including page numbers when indexed metadata is available.
- No-context abstention and educational-scope prompt instructions.
- Flask application factory, lazy initialization, validation, graceful failure handling, and a browser interface that renders responses as text rather than HTML.
- Offline test suite for routes, retrieval, prompt composition, metadata, and indexing using mock external services.

## Architecture

```mermaid
flowchart TD
    PDF[Authorized PDF corpus] --> Loader[PDF loader]
    Loader --> Split[Chunk text and preserve source/page]
    Split --> Embed[MiniLM embeddings]
    Embed --> DB[(Pinecone)]
    UI[Flask chat UI] --> API[POST /get]
    API --> R[Retrieve top 3 chunks]
    R <--> DB
    R --> C{Non-empty context?}
    C -- No --> F[Abstain]
    C -- Yes --> P[Question and retrieved context]
    P --> L[Hugging Face chat model]
    L --> A[Answer and retrieval references]
    F --> UI
    A --> UI
```

## Getting started

Use Python 3.12 in a virtual environment (the version tested in the offline suite).

```bash
git clone https://github.com/akashshukla-github/AI-CLINICAL-COMPANION.git
cd AI-CLINICAL-COMPANION
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and provide your own Pinecone API key and Hugging Face token. The model must be accessible through your Hugging Face inference provider/account.

| Setting | Description |
| --- | --- |
| `PINECONE_API_KEY` | Pinecone API credential |
| `HF_TOKEN` | Hugging Face inference credential |
| `PINECONE_INDEX_NAME` | Index name; default `medical-chatbot` |
| `PINECONE_NAMESPACE` | Dedicated namespace for new ingestion; unset for legacy default-namespace retrieval |
| `HF_MODEL_ID` | Configurable model ID; default `meta-llama/Llama-3.1-8B-Instruct` |

### Build the index

Only index documents you have permission to use. The example corpus has not been audited for redistribution rights. Place them in a local folder. For migrated data, set a fresh `PINECONE_NAMESPACE` such as `clinical-companion-v2`. Retrieval and ingestion use the same index and namespace settings.

```bash
python -m src.store_index --data-dir data
```

The script checks the index dimension and similarity metric; it creates an index if necessary. Cloud services can incur charges. Stable content-derived IDs prevent duplicate identical chunks within the same namespace when re-ingesting an unchanged corpus. Changed or removed text is not automatically deleted: use a fresh namespace for changed corpora rather than mixing versions.

Existing default-namespace vectors can still be queried by leaving `PINECONE_NAMESPACE` unset. Because older ingestion discarded page metadata, legacy references may display “page unavailable”; re-index with the new ingestion code to make page labels available.

### Start the application

```bash
python app.py
```

Open `http://127.0.0.1:8080`. External services are initialized on the first valid question, not when the homepage loads.

The endpoint `POST /get` receives a form field named `msg` and returns JSON with `answer` and `sources`. Error responses return an `error` field. Requests are stateless; the UI conversation history is not passed back to the model.

## Tests

The offline suite does not require API keys, live Pinecone, a model download, or medical PDFs:

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

Tests exercise the actual Flask test client, LangChain documents and prompt chain, with fake external retrieval/generation clients. They do not establish clinical accuracy, the quality of the embedding search, or live provider compatibility.

## Repository structure

```
app.py                  Flask application factory and routes
src/
  config.py             Shared environment settings
  helper.py             PDF loading, metadata, splitting, embeddings
  store_index.py        Explicit namespace ingestion
  qa.py                 Retrieval, generation and reference extraction
  prompt.py             Educational-scope prompt
templates/chat.html     Chat page
static/                 Browser logic and styles
research/               Original experimental notebook
data/                   Existing reference materials
tests/                  Offline automated tests
```

## Limitations and next steps

- Retrieved references are not independently verified citations; top-k similarity is not a clinical confidence score. A non-empty context can still be irrelevant.
- Prompt instructions and empty-context abstention are limited safeguards, not validated medical-content filtering. The model may hallucinate or fail to follow instructions.
- A single reference volume does not cover all medical topics; source currency and rights require verification. The repository license does not necessarily cover third-party documents.
- Model/provider availability, indexing with real embeddings, retrieval relevance, prompt-injection robustness, and response quality require separate live evaluation.
- Build a synthetic question/reference benchmark; measure retrieval recall and answer grounding, and report failures as well as successes.
- Current implementation is document question answering; symptom triage, diagnosis, and environmental personalization are not implemented. No clinical accuracy, safety or generalization metric is claimed.
- External services process questions or embeddings. Do not submit private or identifying health information. The prototype lacks production authentication, rate limiting, and audited privacy controls.

## Acknowledgments

This is a B.Tech team capstone; see commit history for contributors. The original repository README referenced [Build a Complete Medical Chatbot with LLMs, LangChain, Pinecone, Flask and AWS](https://github.com/entbappy/Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS). This repository extends the existing chatbot implementation with the engineering improvements described above; credit for prior work is retained.

Code license: see [LICENSE](LICENSE).
