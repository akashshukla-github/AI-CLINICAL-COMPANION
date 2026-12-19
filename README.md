<div align="center">

# AI Clinical Companion

**Medical reference question answering with retrieval-augmented generation**

B.Tech Major Project · Artificial Intelligence and Data Science · Samrat Ashok Technological Institute, Vidisha

**Bhavika Nikaju · Akash Shukla · Ronit Singh Rathor · Yuvraj Singh Tomar**

**[Try the reference desk in Colab](https://colab.research.google.com/github/akashshukla-github/AI-CLINICAL-COMPANION/blob/main/Reference_Desk.ipynb)** &nbsp; · &nbsp; **[Download the browser app](https://github.com/akashshukla-github/AI-CLINICAL-COMPANION/raw/refs/heads/main/docs/Ask.html)** &nbsp; · &nbsp; **[Project report (PDF)](docs/Project_Report.pdf)** &nbsp; · &nbsp; **[LaTeX source](docs/Project_Report.tex)** · **[Run the full app](#getting-started)**

</div>

## Where do I type a question?

**Try it now.** Open Colab above and run the single cell, or save [Ask.html](docs/Ask.html) and open it in a browser. In **Ask a general question**, type **What carries oxygen in blood?** and press **Find answer**. The matching note links to [MedlinePlus](https://medlineplus.gov/blood.html). Try **Who won the football match?** to see how the desk handles an unrelated question.

| Edition | How it answers | What you need |
| --- | --- | --- |
| Reference desk | Searches eight notes on blood and immunity by keyword and displays their sources | A browser |
| Full Flask app | Retrieves three PDF passages with MiniLM and Pinecone, then asks Llama 3.1 to compose an answer | Python, indexed PDFs and two service credentials |

[![Full Flask application with the question box and Send question button at the bottom](docs/chat-preview.png)](docs/chat-preview.png)

**Figure 1.** In the full app, choose a sample or type in the **bottom text box** and select **Send question**. The screenshot shows the actual local homepage. [View mobile layout](docs/chat-mobile.png).

> Educational use only. Use fictional questions. Neither edition is clinically validated or suitable for diagnosis, treatment or emergencies.

## From a question to an answer

A reader may ask about oxygen transport without knowing the term *red blood cell*. The project explores how to find related passages even when the question and reference use different words. The model receives the retrieved passages with each question. Its weights stay fixed.

![Two paths showing PDF ingestion and retrieval for a question](docs/figure1.png)

**Figure 2.** During indexing, the encoder represents each passage with 384 numbers. At query time, it represents the question in the same space. The three closest passages supply context for generation.

For nonzero vectors, the similarity between question $q$ and passage $d$ is

$$
\cos(q,d)=\frac{q\cdot d}{\lVert q\rVert_2\,\lVert d\rVert_2}
$$

![Three overlapping text windows with repeated ends shaded](docs/figure2.png)

**Figure 3.** With a 500-character window and 20 characters of overlap, an idealized second chunk begins at character $500-20=480$. The actual splitter respects text boundaries, so overlaps can vary.

## What we tested

| Check | Result | What it establishes |
| --- | --- | --- |
| Flask test client | 9 / 9 passed | Input handling, response format, initialization and recovery with a simulated chain |
| Browser topic lookup | 8 / 8 matched | Every topic title retrieves its own note |
| Unrelated query | No match | A question about football returns no reference |
| Live Pinecone and Llama | Unverified | No retrieval accuracy or medical performance claim |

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
├── docs/                 # Browser app, report, diagrams and previews
├── Reference_Desk.ipynb   # Single-cell Colab launcher
├── research/             # Original experiments
├── data/                 # Reference documents
├── tests/                # Offline HTTP tests
└── requirements.txt
```

## Limitations

- Page-level citations, hybrid retrieval, clinical triage, environmental personalization and closed-loop evaluation are not implemented.
- Prompt instructions are not validated medical safety controls; the model may ignore them or hallucinate.
- Each question is processed independently; chat history is displayed in the browser but not passed to the model.
- External services process questions or embeddings. Do not enter private, identifying or patient data. No audited privacy controls or production authentication are provided.
- Clinical accuracy, generalization, retrieval quality, and live service compatibility have not been established.

## Report source

Run `xelatex Project_Report.tex` twice inside the docs folder to rebuild the report. The document uses Arial when installed and Liberation Sans otherwise. The diagrams are drawn in TikZ.

## Help and credits

For setup problems, [open an issue](https://github.com/akashshukla-github/AI-CLINICAL-COMPANION/issues) with the command, Python version and a sanitized error. Leave out tokens and medical information.

**B.Tech Major Project** by Bhavika Nikaju · Akash Shukla · Ronit Singh Rathor · Yuvraj Singh Tomar. See the repository commit history for contributors. The original README referenced the [medical chatbot tutorial repository](https://github.com/entbappy/Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS), whose contribution is acknowledged here.

See [LICENSE](LICENSE) for the repository's code license. Third-party documents and models are subject to their own terms.
