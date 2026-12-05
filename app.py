"""Single-user loopback Flask application."""
import os
from pathlib import Path
import re
from threading import Lock

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from pydantic import ValidationError
from werkzeug.exceptions import BadRequest, HTTPException

from services.document_loader import DocumentError, MAX_BYTES
from services.embeddings import EmbeddingError, LocalEmbeddings
from services.rag_service import CUTOFF, MODEL, GenerationError, context_for, generate, label_sources
from services.schemas import AskRequest, SearchRequest
from services.vector_store import DuplicateDocument, Library, LibraryError, UnknownDocument


def create_app(config=None):
    load_dotenv(Path(__file__).with_name(".env"))
    app = Flask(__name__)
    app.config.update(
        TRUSTED_HOSTS=["localhost", "127.0.0.1", "[::1]"],
        MAX_CONTENT_LENGTH=MAX_BYTES + 64 * 1024, MAX_FORM_PARTS=4,
        AI_ENABLED=os.environ.get("AI_ENABLED", "").lower() == "true",
        GEMINI_API_KEY=os.environ.get("GEMINI_API_KEY", "").strip(),
        DATA_DIR=Path(__file__).resolve().parent / "data",
        RELEVANCE_CUTOFF=float(os.environ.get("RELEVANCE_CUTOFF", CUTOFF)),
        GENERATE=generate,
    )
    app.config.update(config or {})
    cutoff = app.config["RELEVANCE_CUTOFF"]
    if not -1 <= cutoff <= 1:
        raise ValueError("RELEVANCE_CUTOFF must be between -1 and 1.")
    startup_lock = Lock()

    def library():
        with startup_lock:
            if "document_library" not in app.extensions:
                app.extensions["document_library"] = Library(
                    app.config["DATA_DIR"], app.config.get("EMBEDDINGS") or LocalEmbeddings(),
                )
            return app.extensions["document_library"]

    def unavailable():
        if not app.config["AI_ENABLED"]:
            return "Generation is disabled. Local search is available."
        if not app.config["GEMINI_API_KEY"]:
            return "Set GEMINI_API_KEY in your local .env, then restart Flask."
        return None

    def failure(message, code, **details):
        return jsonify(error=message, **details), code

    @app.before_request
    def local_only():
        if not request.path.startswith("/api/"):
            return None
        origin = request.headers.get("Origin")
        if (origin is not None and origin != request.host_url.rstrip("/")) or request.headers.get(
            "Sec-Fetch-Site"
        ) not in (None, "same-origin", "none"):
            return failure("Open Document Studio on this local origin.", 403)
        return None

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
            "img-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        if request.path.startswith("/api/"):
            message = "The request exceeds the allowed size." if error.code == 413 else error.name
            return failure(message, error.code)
        return error

    @app.errorhandler(DocumentError)
    @app.errorhandler(EmbeddingError)
    @app.errorhandler(LibraryError)
    def expected_error(error):
        code = 409 if isinstance(error, DuplicateDocument) else 404 if isinstance(error, UnknownDocument) else 422
        return failure(str(error), code)

    @app.errorhandler(Exception)
    def unexpected_error(error):
        app.logger.error("Unexpected studio error (%s).", type(error).__name__)
        return failure("The local app could not finish this operation. Retry or restart Flask.", 500)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/status")
    def status():
        return jsonify(model=MODEL, generation_available=unavailable() is None, message=unavailable(), cutoff=cutoff)

    @app.get("/api/documents")
    def documents():
        return jsonify(documents=library().documents())

    @app.post("/api/documents")
    def upload():
        if request.mimetype != "multipart/form-data":
            return failure("Submit a multipart form with one document.", 415)
        files = request.files.getlist("document")
        if len(files) != 1 or len(request.files) != 1 or request.form or not files[0].filename:
            return failure("Choose exactly one document.", 400)
        file = files[0]
        return jsonify(document=library().add(file.filename, file.read(MAX_BYTES + 1))), 201

    @app.delete("/api/documents/<doc_id>")
    def delete(doc_id):
        if not re.fullmatch(r"[0-9a-f]{64}", doc_id):
            return failure("The selected document is not indexed.", 404)
        library().delete(doc_id)
        return "", 204

    def parse(contract):
        request.max_content_length = 16 * 1024
        if request.mimetype != "application/json":
            return None, failure("Submit an application/json request.", 415)
        try:
            return contract.model_validate(request.get_json()), None
        except (BadRequest, ValidationError, RecursionError):
            return None, failure("Check the question, Top-K and document selection.", 400)

    def find(data):
        return library().search(data.question, data.top_k, data.document_ids, cutoff)

    @app.post("/api/search")
    def search():
        data, error = parse(SearchRequest)
        if error:
            return error
        return jsonify(sources=label_sources(find(data)), cutoff=cutoff)

    @app.post("/api/ask")
    def ask():
        data, error = parse(AskRequest)
        if error:
            return error
        sources = context_for(find(data)) if data.mode == "rag" else []
        if data.mode == "rag" and not sources:
            return jsonify(
                mode="rag", sources=[], answer=None, insufficient_evidence=True,
                message="No passages met the relevance cutoff in this scope. Try a more specific question or wider scope.",
            )
        problem = unavailable()
        if problem:
            return failure(problem, 503, mode=data.mode, sources=sources)
        try:
            answer = app.config["GENERATE"](app.config["GEMINI_API_KEY"], data.mode, data.question, sources)
        except GenerationError as error:
            return failure(str(error), error.status, mode=data.mode, sources=sources)
        except Exception as error:
            app.logger.error("Unexpected generation failure (%s).", type(error).__name__)
            return failure("Generation failed. Review the passages and retry.", 502, mode=data.mode, sources=sources)
        return jsonify(mode=data.mode, sources=sources, **answer)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
