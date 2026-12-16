import logging
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse

from ai_financial_assistant.config import Settings, get_settings
from ai_financial_assistant.dependencies import get_llm_client
from ai_financial_assistant.errors import LLMError
from ai_financial_assistant.llm import LLMClient
from ai_financial_assistant.schemas import AskRequest, AskResponse, HealthResponse

app = FastAPI(title="AI Financial Assistant")

SYSTEM_PROMPT = (
    "You are a helpful assistant for questions about finance. Answer concisely."
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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


@app.post("/chat")
async def chat(
    body: AskRequest, llm_client: Annotated[LLMClient, Depends(get_llm_client)]
) -> AskResponse:
    response = await llm_client.generate(prompt=body.question, system=SYSTEM_PROMPT)
    return AskResponse(answer=response)


@app.post("/chat/stream")
async def chat_stream(
    body: AskRequest, llm_client: Annotated[LLMClient, Depends(get_llm_client)]
) -> StreamingResponse:
    chunks = llm_client.stream(prompt=body.question, system=SYSTEM_PROMPT)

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
            logger.warning("Error while reading chunks %s", e)
            yield "\n[response interrupted]"

    return StreamingResponse(content=body(), media_type="text/plain")
