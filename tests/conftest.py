from contextlib import asynccontextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_financial_assistant.dependencies import (
    get_document_repository,
    get_embedding_client,
    get_llm_client,
)
from ai_financial_assistant.main import app


class FakeLLM:
    def __init__(self, answer="fake answer"):
        self.answer = answer
        self.last_prompt = None
        self.last_system = None

    async def generate(self, prompt, *, system=None):
        self.last_prompt = prompt
        self.last_system = system
        return self.answer

    async def stream(self, prompt, *, system=None):
        self.last_prompt = prompt
        self.last_system = system
        for word in self.answer.split():
            yield word + " "

    async def chat(self, messages, tools=None):
        self.last_prompt = messages[-1]["content"]
        return {"message": {"role": "assistant", "content": self.answer}}


class FakeLLMEmpty:
    async def generate(self, prompt, *, system=None):
        return ""

    async def stream(self, prompt, *, system=None):
        return
        yield

    async def chat(self, messages, tools=None):
        return {"message": {"role": "assistant", "content": ""}}


class FakeLLMError:
    def __init__(self, error):
        self.error = error

    async def generate(self, prompt, *, system=None):
        raise self.error

    async def stream(self, prompt, *, system=None):
        yield "partial "
        raise self.error

    async def chat(self, messages, tools=None):
        raise self.error


class FakeLLMWithToolCall:
    def __init__(self, tool_response_answer="fake tool answer"):
        self.tool_response_answer = tool_response_answer
        self.call_count = 0

    async def chat(self, messages, tools=None):
        self.call_count += 1
        if self.call_count == 1:
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "search_documents",
                                "arguments": {"query": "test query", "limit": 3},
                            }
                        }
                    ],
                }
            }
        return {"message": {"role": "assistant", "content": self.tool_response_answer}}


class FakeEmbeddingClient:
    def __init__(self, embeddings=None):
        self.embeddings = embeddings or [[0.1, 0.2, 0.3]]
        self.last_texts = None

    async def embed(self, texts):
        self.last_texts = texts
        return self.embeddings


class FakeDocumentRepository:
    def __init__(self, search_results=None):
        self.search_results = search_results or []

    async def search(self, embedding, limit=3):
        return self.search_results[:limit]


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def fake_embedding_client():
    return FakeEmbeddingClient()


@pytest.fixture
def fake_repository():
    return FakeDocumentRepository(
        search_results=[
            {"content": "Tesouro Direto is a government bond program", "distance": 0.1},
            {"content": "CDB is a bank deposit certificate", "distance": 0.3},
        ]
    )


@pytest.fixture
def client(fake_llm, fake_embedding_client, fake_repository):
    @asynccontextmanager
    async def test_lifespan(app: FastAPI):
        app.state.pool = None
        yield

    app.router.lifespan_context = test_lifespan

    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_embedding_client] = lambda: fake_embedding_client
    app.dependency_overrides[get_document_repository] = lambda: fake_repository

    yield TestClient(app)

    app.dependency_overrides.clear()
