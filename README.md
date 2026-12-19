# AI Clinical Companion

**B.Tech capstone team project · Retrieval-augmented generation (RAG) · Educational prototype**

AI Clinical Companion explores how a language model can answer general medical-information questions using retrieved passages from a document collection, rather than relying only on the model's internal knowledge. It is a Flask web application backed by LangChain, Hugging Face and Pinecone.

> **Not a clinical product.** This prototype has not been clinically validated. It is not intended for diagnosis, treatment decisions, emergency triage or patient care. Responses may be incomplete or incorrect. Use only non-sensitive, fictional queries when testing it.

## Architecture

```mermaid
flowchart LR
    A[Authorized PDF documents] --> B[Load and split text]
    B --> C[MiniLM embeddings]
    C --> D[(Pinecone index)]
    E[Flask chat interface] --> F[Similarity retrieval]
    D --> F
    F --> G[Retrieved context + question]
    G --> H[Llama 3.1 via Hugging Face]
    H --> E
```

| Component | Implementation |
| --- | --- |
| Document ingestion | PyPDFLoader / DirectoryLoader |
| Chunking | Recursive character splitting: 500 characters, 20-character overlap |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Vector store | Pinecone, cosine similarity; index name `medical-chatbot` |
| Retrieval | Top 3 similar chunks |
| Generator | `meta-llama/Llama-3.1-8B-Instruct` via Hugging Face endpoint |
| Interface | Flask, HTML, CSS and JavaScript |

## Getting started

The app uses external services. You need a Pinecone account and Hugging Face token with access to an inference provider serving the configured model. Availability, costs and provider permissions can vary.

From a terminal:

```bash
git clone https://github.com/akashshukla-github/AI-CLINICAL-COMPANION.git
cd AI-CLINICAL-COMPANION
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# On Windows PowerShell, use: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use a Python environment compatible with the pinned dependencies. These instructions describe the current implementation; a fresh end-to-end install has not yet been verified.

Copy [`.env.example`](.env.example) to `.env` and enter your own credentials. Never commit real credentials.

```bash
# Run from the repository root after supplying credentials and authorized PDFs.
python -m src.store_index
python app.py
```

Open http://localhost:8080. Indexing writes document embeddings to your Pinecone service. Use an isolated development account/index, and only PDFs you are authorized to process. Do not repeatedly index the same collection without a plan for deduplication. The example corpus in this repository has not been audited for redistribution rights.

## Repository structure

| Path | Purpose |
| --- | --- |
| `app.py` | Flask routes and retrieval/generation chain |
| `src/helper.py` | PDF loading, document preparation, chunking and embeddings |
| `src/store_index.py` | Populate the Pinecone index |
| `src/prompt.py` | Context-grounded answer prompt |
| `templates/chat.html` / `static/style.css` | Browser interface |
| `research/trials.ipynb` | Exploratory development notebook |
| `requirements.txt` | Python dependencies |

## Engineering and evaluation roadmap

- Preserve document page metadata and surface citations for retrieved evidence.
- Build an offline retrieval/answer evaluation set with synthetic questions and known references.
- Measure retrieval recall and answer grounding; report failures, not just successful responses.
- Add input validation, safe rendering, privacy-conscious logging and test coverage.
- Verify dependency compatibility and external-service configuration before deployment.
- Review corpus licenses and data handling before any public demo.

No clinical accuracy, safety or generalization metric is claimed. The current code performs document question answering; symptom triage, diagnosis and environmental personalization are not implemented in this repository.

## Acknowledgments

This is a B.Tech team capstone. The original README referenced the [medical chatbot tutorial repository](https://github.com/entbappy/Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS); its contribution is acknowledged here. See commit history for contributors and [LICENSE](LICENSE) for repository code licensing. Third-party models and documents are subject to their own terms.
