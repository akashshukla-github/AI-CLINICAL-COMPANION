"""Retrieval and generation for educational question answering."""

from pathlib import PurePosixPath

from src.config import index_name, index_namespace, model_id, require_env

NO_EVIDENCE_ANSWER = (
    "I cannot answer reliably from the available reference material. "
    "Please consult a qualified clinician for personal medical concerns."
)


def collect_sources(documents):
    """Return unique retrieved reference labels, never local directory paths."""
    sources = []
    seen = set()
    for doc in documents:
        raw_source = doc.metadata.get("source")
        if not isinstance(raw_source, str) or not raw_source.strip():
            continue
        filename = PurePosixPath(raw_source.strip().replace("\\", "/")).name
        if not filename:
            continue
        raw_page = doc.metadata.get("page")
        # PyPDFLoader uses zero-based page indices. Legacy vectors omit the page.
        # A vector store may round-trip integer metadata as whole-number floats.
        valid_page = type(raw_page) is int or (
            type(raw_page) is float and raw_page.is_integer()
        )
        page = int(raw_page) + 1 if valid_page and raw_page >= 0 else None
        key = (filename, page)
        if key not in seen:
            seen.add(key)
            sources.append({"document": filename, "page": page})
    return sources


class RetrievalQA:
    """Compose retrieval and generation, with an explicit no-context fallback."""

    def __init__(self, retriever, answer_chain):
        self.retriever = retriever
        self.answer_chain = answer_chain

    def invoke(self, inputs):
        question = inputs["input"]
        documents = [
            doc for doc in self.retriever.invoke(question)
            if doc.page_content.strip()
        ]
        if not documents:
            # No reference material means no call to the generative model.
            return {"answer": NO_EVIDENCE_ANSWER, "sources": []}

        answer = self.answer_chain.invoke({"input": question, "context": documents})
        return {"answer": answer, "sources": collect_sources(documents)}


def build_rag_chain():
    """Connect to the model and vector store only when a question is asked."""
    credentials = require_env("PINECONE_API_KEY", "HF_TOKEN")

    from langchain_classic.chains.combine_documents import create_stuff_documents_chain
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
    from langchain_pinecone import PineconeVectorStore

    from src.helper import download_embeddings
    from src.prompt import question_prompt, system_prompt

    docsearch = PineconeVectorStore.from_existing_index(
        index_name=index_name(),
        namespace=index_namespace(),
        embedding=download_embeddings(),
    )
    retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    endpoint = HuggingFaceEndpoint(
        repo_id=model_id(),
        task="conversational",
        huggingfacehub_api_token=credentials["HF_TOKEN"],
        temperature=0.3,
        max_new_tokens=512,
    )
    chat_model = ChatHuggingFace(llm=endpoint)
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", question_prompt)]
    )
    question_answer_chain = create_stuff_documents_chain(chat_model, prompt)
    return RetrievalQA(retriever, question_answer_chain)
