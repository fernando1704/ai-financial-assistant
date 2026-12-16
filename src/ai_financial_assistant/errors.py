class AppError(Exception):
    """Base error for the application."""


class LLMError(AppError):
    """Base error for LLM failures."""


class LLMTimeoutError(LLMError):
    """Raised when the LLM takes too long to respond."""


class LLMUnavailableError(LLMError):
    """Raised when the LLM service is unavailable."""
