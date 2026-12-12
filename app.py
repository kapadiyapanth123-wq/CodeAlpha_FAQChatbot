"""Flask web application for the CodeAlpha FAQ Chatbot."""

from __future__ import annotations

from dataclasses import asdict
from flask import Flask, jsonify, render_template, request

from chatbot_engine import FAQChatbotEngine

app = Flask(__name__)
_engine: FAQChatbotEngine | None = None


def get_engine() -> FAQChatbotEngine:
    """Lazy-initialize and reuse the FAQChatbotEngine instance."""
    global _engine
    if _engine is None:
        _engine = FAQChatbotEngine()
    return _engine


@app.route("/", methods=["GET"])
def index():
    """Render the interactive FAQ chat UI."""
    engine = get_engine()
    return render_template("index.html", sample_questions=engine.get_sample_questions(6))


@app.route("/api/faqs", methods=["GET"])
def list_faqs():
    """Return all curated FAQs."""
    engine = get_engine()
    return jsonify({"faqs": [asdict(item) for item in engine.faqs]})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Match a user question to the closest FAQ and return the chatbot response."""
    payload = request.get_json(silent=True) or {}
    question = payload.get("question", "")
    try:
        response = get_engine().reply(question)
        return jsonify(asdict(response))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5002, debug=False)
