from typing import Annotated

from fastapi import Depends

from ai_financial_assistant.config import Settings, get_settings
from ai_financial_assistant.llm import LLMClient, OllamaClient


def get_llm_client(settings: Annotated[Settings, Depends(get_settings)]) -> LLMClient:
    return OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_chat_model,
        timeout=settings.ollama_timeout,
        temperature=settings.ollama_temperature,
    )
