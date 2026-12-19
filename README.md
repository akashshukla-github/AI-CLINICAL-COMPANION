# AI Clinical Companion

**An educational medical reference assistant powered by retrieval-augmented generation.**

B.Tech capstone team project · Python · Flask · LangChain · Pinecone · Hugging Face

AI Clinical Companion explores how a language model can answer general medical-information questions by retrieving passages from reference documents and using them as context for generation. The application combines semantic search with a conversational language model and a responsive web interface.

> **Educational prototype, not a clinical product.** This project has not been clinically validated. Do not use it for diagnosis, treatment, emergency decisions, or identifiable patient information. Generated answers can be incomplete or wrong.

## Interface preview

[![Desktop interface preview](docs/chat-preview.png)](docs/chat-preview.png)

*Actual locally rendered homepage. No live medical answer was generated for this preview.* · [Mobile preview](docs/chat-mobile.png)

## Project overview

The project has two pipelines:

- **Knowledge base:** load authorized PDFs, split text into overlapping chunks, generate sentence embeddings and store them in Pinecone.
- **Question answering:** embed a question, retrieve three similar passages, supply the context to Llama 3.1 through Hugging Face, and display the generated answer.

### Architecture

```mermaid
flowchart LR
    subgraph I["Offline document indexing"]
        A[Authorized medical PDFs] --> B[Load and chunk]
        B --> C[MiniLM embeddings]
        C --> D[(Pinecone)]
    end
    subgraph Q["Online question answering"]
        E[Flask chat UI] --> F[Embed question]
        F --> G[Retrieve top 3 passages]
        D --> G
        G --> H[Context + question]
        H --> J[Llama 3.1 8B Instruct]
        J --> K[Answer]
        K --> E
    end
```

## Features

- Document-based retrieval-augmented generation with semantic similarity search.
- A responsive chat interface with example questions, clear-chat control, input limits and a loading indicator.
- Lazy initialization of external services, graceful error responses and safe plain-text rendering.
- Educational-scope prompt instructions and visible limitations.
- Offline Flask route tests with simulated AI services.

## Technical stack

| Component | Implementation |
| --- | --- |
| Language | Python |
| Backend | Flask |
| Interface | HTML, CSS and JavaScript |
| Document ingestion | PyPDFLoader and DirectoryLoader |
| Chunking | Recursive character splitting, 500 characters with 20-character overlap |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Vector search | Pinecone, cosine similarity, top 3 chunks |
| Generation | `meta-llama/Llama-3.1-8B-Instruct` via Hugging Face |
| Orchestration | LangChain |

## Getting started

### 1. Set up the environment

```bash
git clone https://github.com/akashshukla-github/AI-CLINICAL-COMPANION.git
cd AI-CLINICAL-COMPANION
python -m venv .venv

# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

The offline HTTP tests were run on Python 3.12. A fresh full installation and live model integration have not been verified.

### 2. Configure external services

Copy [`.env.example`](.env.example) to `.env` and add your own credentials:

```dotenv
PINECONE_API_KEY=your_pinecone_key
HF_TOKEN=your_hugging_face_token
```

Never commit real credentials. A Hugging Face inference provider must offer access to the configured model; availability, permissions, and charges can vary.

### 3. Index authorized PDFs

Place documents you have permission to process in `data/`, then run:

```bash
python -m src.store_index
```

The original indexing script uses the Pinecone index named `medical-chatbot`. Use an isolated development account/index. Re-running the script against the same collection may duplicate vectors; do not repeatedly ingest unchanged documents without a deduplication plan. The example corpus has not been audited for redistribution rights.

### 4. Launch the application

```bash
python app.py
```

Open **http://127.0.0.1:8080**. The homepage loads without initializing the AI services; the first valid question initializes the external retrieval and generation pipeline.

## Testing

The lightweight tests can be run without Pinecone credentials, a Hugging Face token, model weights or PDFs:

```bash
python -m pip install Flask==3.1.3 python-dotenv==1.2.2
python -m unittest discover -s tests -v
```

Tests cover homepage loading, validation, oversized requests, mocked answers, safe response types, initialization/retry behavior and generic upstream errors. They do not measure retrieval relevance, clinical accuracy, grounding or live inference quality. The browser interface was also smoke-tested at desktop and mobile viewport sizes using mocked AI responses.

## Repository structure

```text
AI-CLINICAL-COMPANION/
├── app.py                # Flask interface and original RAG pipeline
├── src/
│   ├── helper.py         # PDF loading, chunking and embeddings
│   ├── store_index.py    # Pinecone indexing
│   └── prompt.py         # Educational-scope system prompt
├── templates/chat.html   # Responsive chat interface
├── static/               # Styling and browser interaction
├── docs/                 # Actual desktop and mobile interface previews
├── research/             # Original experiments
├── data/                 # Reference documents
├── tests/                # Offline HTTP tests
└── requirements.txt
```

## Limitations

- This is the original team capstone: page-level citations, hybrid retrieval, clinical triage, environmental personalization and closed-loop evaluation are not implemented.
- Prompt instructions are not validated medical safety controls; the model may ignore them or hallucinate.
- Each question is processed independently; chat history is displayed in the browser but not passed to the model.
- External services process questions or embeddings. Do not enter private, identifying or patient data. No audited privacy controls or production authentication are provided.
- Clinical accuracy, generalization, retrieval quality, and live service compatibility have not been established.

## Acknowledgments

This is a **B.Tech team capstone**. See the repository commit history for contributors. The original README referenced the [medical chatbot tutorial repository](https://github.com/entbappy/Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS), whose contribution is acknowledged here.

See [LICENSE](LICENSE) for the repository's code license. Third-party documents and models are subject to their own terms.
