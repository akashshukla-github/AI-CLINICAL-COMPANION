"""HTTP interface for AI Clinical Companion."""

from threading import Lock

from flask import Flask, jsonify, render_template, request

from src.qa import build_rag_chain


MAX_QUESTION_LENGTH = 2000


def create_app(chain_factory=build_rag_chain):
    """Create the application with a replaceable RAG dependency for testing."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    chain = None
    initialization_lock = Lock()

    def get_chain():
        nonlocal chain
        # Cache one initialized chain per process; failed initialization can retry.
        with initialization_lock:
            if chain is None:
                chain = chain_factory()
            return chain

    def json_response(payload, status=200):
        response = jsonify(payload)
        response.status_code = status
        response.headers["Cache-Control"] = "no-store"
        return response

    def error(message, status):
        return json_response({"error": message}, status)

    @app.get("/")
    def index():
        return render_template("chat.html", max_question_length=MAX_QUESTION_LENGTH)

    @app.post("/get")
    def chat():
        question = request.form.get("msg", "").strip()
        if not question:
            return error("Please enter a question.", 400)
        if len(question) > MAX_QUESTION_LENGTH:
            return error(f"Please limit your question to {MAX_QUESTION_LENGTH} characters.", 400)

        try:
            response = get_chain().invoke({"input": question})
            answer = response.get("answer")
            sources = response.get("sources", [])
            if not isinstance(answer, str) or not answer.strip() or not isinstance(sources, list):
                raise ValueError("Invalid answer")
        except Exception:
            # Do not log questions, answers, tokens, or upstream exception contents.
            app.logger.warning("The answer service could not complete a request.")
            return error("The answer service is unavailable. Please try again later.", 503)

        return json_response({"answer": answer, "sources": sources})

    @app.errorhandler(413)
    def request_too_large(_error):
        return error("The request is too large.", 413)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080, debug=False)
