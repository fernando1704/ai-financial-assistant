import json
import logging
import time
from collections.abc import AsyncIterator, Generator
from contextlib import contextmanager
from typing import Any, Protocol

import httpx

from ai_financial_assistant.errors import LLMError, LLMTimeoutError, LLMUnavailableError
from ai_financial_assistant.metrics import LLM_DURATION

logger = logging.getLogger(__name__)


def _build_messages(prompt: str, *, system: str | None = None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []

    if system:
        messages.append({"role": "system", "content": system})

    messages.append({"role": "user", "content": prompt})

    return messages


def _build_payload(
    model: str,
    prompt: str,
    *,
    system: str | None = None,
    stream: bool = False,
    temperature: float,
) -> dict[str, Any]:

    return {
        "model": model,
        "messages": _build_messages(prompt=prompt, system=system),
        "stream": stream,
        "options": {"temperature": temperature},
    }


@contextmanager
def _translate_errors(base_url: str, timeout: float) -> Generator[None]:
    try:
        yield
    except httpx.TimeoutException as e:
        raise LLMTimeoutError(f"Timeout: LLM did not respond within {timeout}s") from e
    except httpx.ConnectError as e:
        raise LLMUnavailableError(f"Could not connect to Ollama at {base_url}") from e
    except httpx.HTTPError as e:
        raise LLMError(f"Ollama request failed: {e}") from e


class LLMClient(Protocol):
    async def generate(self, prompt: str, *, system: str | None = None) -> str: ...

    def stream(
        self, prompt: str, *, system: str | None = None
    ) -> AsyncIterator[str]: ...

    async def chat(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> dict: ...


class OllamaClient:
    def __init__(
        self, base_url: str, model: str, timeout: float, temperature: float
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.temperature = temperature

    async def generate(self, prompt: str, *, system: str | None = None) -> str:
        start = time.time()

        with _translate_errors(base_url=self.base_url, timeout=self.timeout):
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=self.timeout
            ) as client:
                response = await client.post(
                    "/api/chat",
                    json=_build_payload(
                        model=self.model,
                        prompt=prompt,
                        system=system,
                        temperature=self.temperature,
                    ),
                )
                response.raise_for_status()
                data = response.json()

            duration = time.time() - start
            logger.info(
                "LLM generate completed in %.2fms",
                duration * 1000,
            )

            LLM_DURATION.labels(operation="generate").observe(duration)

            return str(data["message"]["content"])

    async def stream(
        self, prompt: str, *, system: str | None = None
    ) -> AsyncIterator[str]:

        with _translate_errors(base_url=self.base_url, timeout=self.timeout):
            async with (
                httpx.AsyncClient(
                    base_url=self.base_url, timeout=self.timeout
                ) as client,
                client.stream(
                    "POST",
                    "/api/chat",
                    json=_build_payload(
                        model=self.model,
                        prompt=prompt,
                        system=system,
                        stream=True,
                        temperature=self.temperature,
                    ),
                ) as response,
            ):
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue

                    data = json.loads(line)

                    chunk = data["message"]["content"]

                    if chunk:
                        yield chunk
                    if data["done"]:
                        break

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:

        start = time.time()

        with _translate_errors(base_url=self.base_url, timeout=self.timeout):
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=self.timeout
            ) as client:
                response = await client.post(
                    "/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "stream": False,
                        "tools": tools,
                        "options": {"temperature": self.temperature},
                    },
                )

                response.raise_for_status()
                data = response.json()

                duration = time.time() - start
                logger.info(
                    "LLM chat completed in %.2fms",
                    duration * 1000,
                )

                LLM_DURATION.labels(operation="chat").observe(duration)

                return data
