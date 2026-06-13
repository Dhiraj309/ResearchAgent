from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(min_length=1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=4096)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    do_sample: bool | None = None


class GenerateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


ChatMessage.model_rebuild()
GenerateRequest.model_rebuild()
GenerateResponse.model_rebuild()
