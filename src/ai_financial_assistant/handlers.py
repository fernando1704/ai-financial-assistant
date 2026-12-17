import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ai_financial_assistant.errors import LLMError, LLMTimeoutError, LLMUnavailableError

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(LLMTimeoutError, llm_timeout_handler)
    app.add_exception_handler(LLMUnavailableError, llm_unavailable_handler)
    app.add_exception_handler(LLMError, llm_error_handler)


async def llm_timeout_handler(request: Request, exc: LLMTimeoutError) -> JSONResponse:
    logger.warning("LLM timeout: %s", exc)
    return JSONResponse(
        status_code=504,
        content={"detail": "The language model took too long to respond."},
    )


async def llm_unavailable_handler(
    request: Request, exc: LLMUnavailableError
) -> JSONResponse:
    logger.warning("LLM unavailable: %s", exc)
    return JSONResponse(
        status_code=503, content={"detail": "Could not connect to the language model."}
    )


async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    logger.warning("LLM error: %s", exc)
    return JSONResponse(
        status_code=502, content={"detail": "The language model returned an error."}
    )
