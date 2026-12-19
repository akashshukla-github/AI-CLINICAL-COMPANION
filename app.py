"""Flask interface for the capstone's original RAG pipeline."""

import os
from threading import Lock

from dotenv import load_dotenv
from flask import Flask, Response, render_template, request

MAX_QUESTION_LENGTH = 2000


def build_rag_chain():
    """Initialize the original embedding, Pinecone and Llama pipeline."""
    load_dotenv()
    missing = [name for name in ("PINECONE_API_KEY", "HF_TOKEN") if not os.getenv(name)]
    if missing:
        raise RuntimeError("Missing configuration: " + ", ".join(missing))

    from langchain_classic.chains import create_retrieval_chain
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
    from langchain_pinecone import PineconeVectorStore
    from src.helper import download_embeddings
    from src.prompt import system_prompt

    docsearch = PineconeVectorStore.from_existing_index(
        index_name="medical-chatbot", embedding=download_embeddings()
    )
    retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    endpoint = HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task="conversational",
        huggingfacehub_api_token=os.getenv("HF_TOKEN"),
        temperature=0.3,
        max_new_tokens=512,
    )
    chat_model = ChatHuggingFace(llm=endpoint)
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{input}")]
    )
    qa = create_stuff_documents_chain(chat_model, prompt)
    return create_retrieval_chain(retriever, qa)


def create_app(chain_factory=build_rag_chain):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    chain = None
    lock = Lock()

    def answer_text(message, status=200):
        return Response(message, status=status, mimetype="text/plain",
                        headers={"Cache-Control": "no-store"})

    @app.get("/")
    def index():
        return render_template("chat.html", max_question_length=MAX_QUESTION_LENGTH)

    @app.post("/get")
    def chat():
        nonlocal chain
        question = request.form.get("msg", "").strip()
        if not question:
            return answer_text("Please enter a question.", 400)
        if len(question) > MAX_QUESTION_LENGTH:
            return answer_text("Please limit your question to 2,000 characters.", 400)

        try:
            with lock:
                if chain is None:
                    chain = chain_factory()
            result = chain.invoke({"input": question})
            answer = result.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty answer")
        except Exception:
            # Avoid logging private health text or credential-bearing errors.
            app.logger.warning("The answer service could not complete a request.")
            return answer_text("The answer service is temporarily unavailable. Please try again later.", 503)
        return answer_text(answer)

    @app.errorhandler(413)
    def oversized(_error):
        return answer_text("The request is too large.", 413)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080, debug=False)
