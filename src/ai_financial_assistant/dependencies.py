from typing import Annotated

from fastapi import Depends, Request

from ai_financial_assistant.config import Settings, get_settings
from ai_financial_assistant.embeddings import EmbeddingClient, OllamaEmbedding
from ai_financial_assistant.llm import LLMClient, OllamaClient
from ai_financial_assistant.repository import DocumentRepository


def get_llm_client(settings: Annotated[Settings, Depends(get_settings)]) -> LLMClient:
    return OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_chat_model,
        timeout=settings.ollama_timeout,
        temperature=settings.ollama_temperature,
    )


def get_embedding_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EmbeddingClient:
    return OllamaEmbedding(
        base_url=settings.ollama_base_url, model=settings.ollama_embed_model
    )


def get_document_repository(request: Request) -> DocumentRepository:
    return DocumentRepository(pool=request.app.state.pool)
