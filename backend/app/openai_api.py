import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.auth import require_backend_auth
from app.config import Settings, get_settings
from app.llm.kaggle_client import KaggleClient, KaggleInferenceError
from app.llm.prompts import ensure_chat_system_prompt

router = APIRouter(
    prefix="/v1",
    dependencies=[Depends(require_backend_auth)],
)


class OpenAIMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    messages: list[OpenAIMessage] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=4096)


OpenAIMessage.model_rebuild()
ChatCompletionRequest.model_rebuild()


def _parse_chat_request(payload: dict[str, Any]) -> ChatCompletionRequest:
    try:
        return ChatCompletionRequest.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc


def _completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def _now() -> int:
    return int(time.time())


def _resolve_max_new_tokens(request: ChatCompletionRequest) -> int | None:
    return request.max_completion_tokens or request.max_tokens


def _messages_to_dicts(messages: list[OpenAIMessage]) -> list[dict[str, str]]:
    return [message.model_dump() for message in messages]


def _model_list_response(settings: Settings) -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": settings.DEFAULT_MODEL,
                "object": "model",
                "created": 0,
                "owned_by": "ai-research-paper-assistant",
            }
        ],
    }


def _chat_completion_response(
    *,
    completion_id: str,
    created: int,
    model: str,
    text: str,
) -> dict:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def _stream_chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    delta: dict,
    finish_reason: str | None = None,
) -> dict:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }


def _sse(data: dict | str) -> str:
    if isinstance(data, str):
        return f"data: {data}\n\n"

    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _chat_completion_stream(
    *,
    request: ChatCompletionRequest,
    settings: Settings,
) -> AsyncIterator[str]:
    completion_id = _completion_id()
    created = _now()

    messages = ensure_chat_system_prompt(_messages_to_dicts(request.messages))
    kaggle_client = KaggleClient(settings)

    yield _sse(
        _stream_chunk(
            completion_id=completion_id,
            created=created,
            model=request.model,
            delta={"role": "assistant"},
        )
    )

    try:
        async for text in kaggle_client.generate_stream(
            messages=messages,
            max_new_tokens=_resolve_max_new_tokens(request),
            temperature=request.temperature,
        ):
            yield _sse(
                _stream_chunk(
                    completion_id=completion_id,
                    created=created,
                    model=request.model,
                    delta={"content": text},
                )
            )

    except KaggleInferenceError as exc:
        yield _sse(
            {
                "error": {
                    "message": str(exc),
                    "type": "upstream_error",
                }
            }
        )
        yield _sse("[DONE]")
        return

    yield _sse(
        _stream_chunk(
            completion_id=completion_id,
            created=created,
            model=request.model,
            delta={},
            finish_reason="stop",
        )
    )
    yield _sse("[DONE]")


@router.get("/models")
def list_models(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict:
    return _model_list_response(settings)


@router.post("/chat/completions")
async def chat_completions(
    payload: dict[str, Any] = Body(...),
    settings: Settings = Depends(get_settings),
):
    request = _parse_chat_request(payload)

    if request.model != settings.DEFAULT_MODEL:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{request.model}' is not available.",
        )

    if request.stream:
        return StreamingResponse(
            _chat_completion_stream(request=request, settings=settings),
            media_type="text/event-stream",
        )

    messages = ensure_chat_system_prompt(_messages_to_dicts(request.messages))
    kaggle_client = KaggleClient(settings)

    try:
        text = await kaggle_client.generate(
            messages=messages,
            max_new_tokens=_resolve_max_new_tokens(request),
            temperature=request.temperature,
        )

    except KaggleInferenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return _chat_completion_response(
        completion_id=_completion_id(),
        created=_now(),
        model=request.model,
        text=text,
    )
