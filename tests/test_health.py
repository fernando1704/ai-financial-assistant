from unittest.mock import AsyncMock, patch

import httpx


def test_health_returns_ok_when_ollama_is_up(client):
    with patch("ai_financial_assistant.main.httpx.AsyncClient") as mock_class:
        mock_client = AsyncMock()
        mock_class.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_class.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_client.get.return_value.raise_for_status = lambda: None

        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_returns_degraded_when_ollama_is_down(client):
    with patch("ai_financial_assistant.main.httpx.AsyncClient") as mock_class:
        mock_client = AsyncMock()
        mock_class.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_class.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_client.get.side_effect = httpx.ConnectError("connection refused")

        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "degraded"}
