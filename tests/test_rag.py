import os
os.environ.setdefault("GEMINI_API_KEY", "test-key")  # tests never call the real API

from unittest.mock import patch
import rag


def test_retrieval_finds_shipping_doc():
    docs = rag.db.similarity_search("how long does express delivery take", k=1)
    assert "shipping" in docs[0].metadata["source"].lower()


def test_retrieval_finds_refund_doc():
    docs = rag.db.similarity_search("can I get my money back", k=1)
    assert "refund" in docs[0].metadata["source"].lower()


def test_prompt_contains_context_and_question():
    prompt = rag.PROMPT.format(context="CTX_TEXT", question="Q_TEXT")
    assert "CTX_TEXT" in prompt and "Q_TEXT" in prompt


def test_answer_uses_llm_response():
    with patch("rag.client") as mock_client:
        mock_client.models.generate_content.return_value.text = "mocked answer"
        text, docs = rag.answer("what is the refund window?")
    assert text == "mocked answer"
    assert len(docs) > 0
