import pytest
from pydantic import ValidationError

from ai_financial_assistant.schemas import AskRequest, AskResponse, HealthResponse


def test_ask_request_valid():
    req = AskRequest(question="What is Tesouro Direto?")
    assert req.question == "What is Tesouro Direto?"
    assert req.top_k == 3


def test_ask_request_custom_top_k():
    req = AskRequest(question="What is CDB?", top_k=5)
    assert req.top_k == 5


def test_ask_request_rejects_short_question():
    with pytest.raises(ValidationError):
        AskRequest(question="ab")


def test_ask_request_rejects_top_k_zero():
    with pytest.raises(ValidationError):
        AskRequest(question="valid question", top_k=0)


def test_ask_request_rejects_top_k_above_max():
    with pytest.raises(ValidationError):
        AskRequest(question="valid question", top_k=11)


def test_ask_request_strips_whitespace():
    req = AskRequest(question="  What is CDB?  ")
    assert req.question == "What is CDB?"


def test_ask_response_valid():
    res = AskResponse(answer="Tesouro Direto is a government bond program.")
    assert res.answer == "Tesouro Direto is a government bond program."


def test_health_response_ok():
    res = HealthResponse(status="ok")
    assert res.status == "ok"


def test_health_response_degraded():
    res = HealthResponse(status="degraded")
    assert res.status == "degraded"


def test_health_response_rejects_invalid_status():
    with pytest.raises(ValidationError):
        HealthResponse(status="unknown")
