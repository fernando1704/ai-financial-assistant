import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

import asyncpg
import httpx
from fastapi import Depends, FastAPI
from fastapi.responses import Response, StreamingResponse
from prometheus_client import generate_latest

from ai_financial_assistant.agent import run_agent
from ai_financial_assistant.config import Settings, get_settings
from ai_financial_assistant.dependencies import (
    get_document_repository,
    get_embedding_client,
    get_llm_client,
)
from ai_financial_assistant.embeddings import EmbeddingClient
from ai_financial_assistant.errors import LLMError
from ai_financial_assistant.guardrails import check_input, check_output
from ai_financial_assistant.handlers import register_exception_handlers
from ai_financial_assistant.llm import LLMClient
from ai_financial_assistant.memory import generate_history, insert_message
from ai_financial_assistant.middleware import logging_middleware
from ai_financial_assistant.repository import DocumentRepository
from ai_financial_assistant.schemas import AskRequest, AskResponse, HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    pool = await asyncpg.create_pool(settings.database_url)
    app.state.pool = pool
    yield

    await pool.close()


app = FastAPI(title="AI Financial Assistant", lifespan=lifespan)
register_exception_handlers(app)
app.middleware("http")(logging_middleware)

SYSTEM_PROMPT = (
    "You are a helpful assistant for questions about finance. Answer concisely."
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

memory: dict[str, list[dict]] = {}


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type="text/plain")


@app.get("/health")
async def health(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    try:
        async with httpx.AsyncClient(base_url=settings.ollama_base_url) as client:
            response = await client.get("/api/tags")
            response.raise_for_status()

            return HealthResponse(status="ok")

    except httpx.HTTPError:
        return HealthResponse(status="degraded")


@app.post("/ask/rag")
async def ask_rag(
    body: AskRequest,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    embedding_client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    document_repository: Annotated[
        DocumentRepository, Depends(get_document_repository)
    ],
) -> AskResponse:

    input_guardrail = check_input(question=body.question)
    if input_guardrail:
        return AskResponse(answer=input_guardrail)

    session_id = body.session_id or secrets.token_urlsafe(16)

    if session_id not in memory:
        memory[session_id] = []

    embedding = await embedding_client.embed([body.question])
    documents = await document_repository.search(
        embedding=str(embedding[0]), limit=body.top_k
    )

    system_rag = (
        "You are a helpful assistant for questions about finance. "
        "Answer concisely based on the provided context only."
        " If you don't know just answer don't know."
    )

    context = "\n".join(d["content"] for d in documents)

    history = generate_history(memory=memory, session_id=session_id)

    prompt = (
        f"Context:\n{context}\n\n"
        f"Conversation history:\n{history}\n\n"
        f"Question: {body.question}"
    )

    response = await llm_client.generate(prompt=prompt, system=system_rag)

    insert_message(
        memory=memory, session_id=session_id, user_text=body.question, response=response
    )

    return AskResponse(answer=check_output(response=response), session_id=session_id)


@app.post("/ask/rag/stream")
async def ask_rag_stream(
    body: AskRequest,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    embedding_client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    document_repository: Annotated[
        DocumentRepository, Depends(get_document_repository)
    ],
) -> StreamingResponse:

    input_guardrail = check_input(question=body.question)
    if input_guardrail:
        return StreamingResponse(content=input_guardrail, media_type="text/plain")

    embedding = await embedding_client.embed([body.question])
    documents = await document_repository.search(
        embedding=str(embedding[0]), limit=body.top_k
    )

    system_rag = (
        "You are a helpful assistant for questions about finance. "
        "Answer concisely based on the provided context only."
        " If you don't know just answer don't know."
    )

    context = "\n".join(d["content"] for d in documents)

    prompt = f"Context:\n{context}\n\nQuestion:\n{body.question}"

    chunks = llm_client.stream(prompt=prompt, system=system_rag)
    try:
        first_chunk = await anext(chunks)
    except StopAsyncIteration:
        return StreamingResponse(content="[empty response]", media_type="text/plain")

    async def body():
        yield first_chunk
        try:
            async for chunk in chunks:
                yield chunk
        except LLMError as e:
            logger.warning("Error in stream response %s", e)
            yield "LLM error"

    # Output guardrails are not applied to streaming responses.
    # Input validation and system prompt constraints are the primary safeguards here.
    return StreamingResponse(content=body(), media_type="text/plain")


@app.post("/ask/agent")
async def ask_agent(
    body: AskRequest,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    embedding_client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    document_repository: Annotated[
        DocumentRepository, Depends(get_document_repository)
    ],
) -> AskResponse:

    input_guardrail = check_input(question=body.question)
    if input_guardrail:
        return AskResponse(answer=input_guardrail)

    session_id = body.session_id or secrets.token_urlsafe(16)

    if session_id not in memory:
        memory[session_id] = []

    response = await run_agent(
        prompt=body.question,
        llm_client=llm_client,
        embedding_client=embedding_client,
        repository=document_repository,
    )

    return AskResponse(answer=check_output(response=response))
