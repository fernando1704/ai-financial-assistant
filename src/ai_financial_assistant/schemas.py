from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    session_id: str | None = None


class AskResponse(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    answer: str
    session_id: str | None = None


class HealthResponse(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    status: Literal["ok", "degraded"]
