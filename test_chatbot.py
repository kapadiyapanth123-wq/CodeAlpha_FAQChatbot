"""Automated unit and integration tests for the FAQ Chatbot."""

from __future__ import annotations

import pytest

from app import app
from chatbot_engine import FAQChatbotEngine
from nlp_pipeline import preprocess_tokens


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_preprocess_tokens_removes_stopwords_and_lemmatizes():
    tokens = preprocess_tokens("How are the certificates being verified?")
    assert "how" not in tokens
    assert "are" not in tokens
    assert "certificate" in tokens


def test_chatbot_matches_relevant_faqs():
    engine = FAQChatbotEngine()

    res_cert = engine.reply("How many tasks are required for the internship certificate?")
    assert res_cert.matched is True
    assert res_cert.confidence >= 0.2
    assert "2 or 3" in res_cert.answer

    res_repo = engine.reply("What naming format should my GitHub repository use?")
    assert res_repo.matched is True
    assert "CodeAlpha_ProjectName" in res_repo.answer


def test_chatbot_handles_out_of_scope_query():
    engine = FAQChatbotEngine()
    res = engine.reply("recipe for chocolate banana pancakes with maple syrup")
    assert res.matched is False
    assert len(res.suggestions) > 0


def test_chat_api_and_ui_routes(client):
    home = client.get("/")
    assert home.status_code == 200
    assert b"CodeAlpha FAQ Chatbot" in home.data

    chat_resp = client.post("/api/chat", json={"question": "How can I contact CodeAlpha?"})
    assert chat_resp.status_code == 200
    data = chat_resp.get_json()
    assert data["matched"] is True
    assert "services@codealpha.tech" in data["answer"]

    empty_resp = client.post("/api/chat", json={"question": "   "})
    assert empty_resp.status_code == 400
