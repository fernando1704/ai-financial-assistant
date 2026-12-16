from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "llama3.2"
    ollama_timeout: float = 60.0
    ollama_temperature: float = 0.3

    ollama_embed_model: str = "nomic-embed-text"

    database_url: str = (
        "postgresql://assistant:assistant@localhost:5432/ai_financial_assistant"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
