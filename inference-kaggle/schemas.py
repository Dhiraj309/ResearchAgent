from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class GenerateRequest(BaseModel):
    model_config =  ConfigDict(extra="forbid")

    messages: List[ChatMessage] = Field(min_length = 1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=4096)
    temperature: float| None = Field(default=None, ge=0.0, le=2.0)
    do_sample: bool | None = None

class GenerateResponse(BaseModel):
    text: str
