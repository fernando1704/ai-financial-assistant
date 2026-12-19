from conftest import FakeLLMEmpty, FakeLLMError

from ai_financial_assistant.dependencies import get_llm_client
from ai_financial_assistant.errors import LLMError, LLMTimeoutError, LLMUnavailableError
from ai_financial_assistant.main import app


def test_rag_returns_answer(client):
    response = client.post("/ask/rag", json={"question": "What is Tesouro Direto?"})

    assert response.status_code == 200
    assert response.json() == {"answer": "fake answer"}


def test_rag_sends_context_to_llm(client, fake_llm):
    client.post("/ask/rag", json={"question": "What is Tesouro Direto?"})

    assert "Tesouro Direto is a government bond program" in fake_llm.last_prompt
    assert "What is Tesouro Direto?" in fake_llm.last_prompt


def test_rag_sends_system_instruction(client, fake_llm):
    client.post("/ask/rag", json={"question": "What is Tesouro Direto?"})

    assert "context" in fake_llm.last_system.lower()


def test_rag_uses_custom_top_k(client, fake_llm):
    client.post("/ask/rag", json={"question": "What is Tesouro Direto?", "top_k": 1})

    assert "Tesouro Direto is a government bond program" in fake_llm.last_prompt
    assert "CDB" not in fake_llm.last_prompt


def test_rag_rejects_short_question(client):
    response = client.post("/ask/rag", json={"question": "ab"})
    assert response.status_code == 422


def test_rag_returns_504_on_timeout(client):
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMError(
        LLMTimeoutError("timeout")
    )

    response = client.post("/ask/rag", json={"question": "What is Tesouro Direto?"})
    assert response.status_code == 504


def test_rag_returns_503_on_unavailable(client):
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMError(
        LLMUnavailableError("unavailable")
    )

    response = client.post("/ask/rag", json={"question": "What is Tesouro Direto?"})
    assert response.status_code == 503


def test_rag_returns_502_on_generic_error(client):
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMError(
        LLMError("generic error")
    )

    response = client.post("/ask/rag", json={"question": "What is Tesouro Direto?"})
    assert response.status_code == 502


def test_rag_stream_returns_chunks(client):
    response = client.post(
        "/ask/rag/stream", json={"question": "What is Tesouro Direto?"}
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    text = response.text
    assert "fake" in text
    assert "answer" in text


def test_rag_stream_empty_response(client):
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMEmpty()

    response = client.post(
        "/ask/rag/stream", json={"question": "What is Tesouro Direto?"}
    )

    assert response.status_code == 200
    assert "[empty response]" in response.text


def test_rag_stream_mid_stream_error(client):
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMError(
        LLMError("mid-stream failure")
    )

    response = client.post(
        "/ask/rag/stream", json={"question": "What is Tesouro Direto?"}
    )

    assert response.status_code == 200
    text = response.text
    assert "partial" in text
