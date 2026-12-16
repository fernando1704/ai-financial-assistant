from typing import Protocol

import httpx


class EmbeddingClient(Protocol):
    async def embed(self, input: list[str]) -> list[list[float]]: ...


class OllamaEmbedding:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url
        self.model = model

    async def embed(self, input: list[str]) -> list[list[float]]:
        async with httpx.AsyncClient(base_url=self.base_url) as client:
            response = await client.post(
                "/api/embed", json={"model": self.model, "input": input}
            )

            response.raise_for_status()
            data = response.json()

            return data["embeddings"]
