import logging
import time

from fastapi import Request

from ai_financial_assistant.metrics import REQUEST_COUNT, REQUEST_DURATION

logger = logging.getLogger(__name__)


async def logging_middleware(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    logger.info(
        "%s %s completed in %.2fms", request.method, request.url.path, duration * 1000
    )

    REQUEST_COUNT.labels(method=request.method, path=request.url.path).inc()
    REQUEST_DURATION.labels(method=request.method, path=request.url.path).observe(
        duration
    )

    return response
