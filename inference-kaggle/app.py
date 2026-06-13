from __future__ import annotations

import hmac
import os
import traceback
from typing import Annotated, Any

import torch
from dotenv import load_dotenv
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from model_loader import generate, generate_stream, get_model_settings, is_model_loaded
from schemas import GenerateRequest, GenerateResponse

load_dotenv()

app = FastAPI(title="Kaggle Inference Backend", version="0.1.0")


def _get_expected_token() -> str:
    token = os.getenv("INFERENCE_API_TOKEN")
    if not token:
        raise RuntimeError("INFERENCE_API_TOKEN is not configured.")
    return token


def _debug_errors_enabled() -> bool:
    return os.getenv("DEBUG_ERRORS", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }


def require_inference_auth(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token.",
        )

    provided_token = authorization.removeprefix("Bearer ").strip()
    expected_token = _get_expected_token()

    if not hmac.compare_digest(provided_token, expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )


def _parse_generate_request(payload: dict[str, Any]) -> GenerateRequest:
    try:
        return GenerateRequest.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    traceback.print_exc()

    if _debug_errors_enabled():
        detail = f"{type(exc).__name__}: {exc}"
    else:
        detail = "Internal server error."

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": detail},
    )


@app.get("/health")
def health() -> dict:
    settings = get_model_settings()

    return {
        "status": "ok",
        "service": "kaggle-inference",
        "model_id": settings.model_id,
        "model_loaded": is_model_loaded(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
    }


@app.post(
    "/generate",
    response_model=GenerateResponse,
    dependencies=[Depends(require_inference_auth)],
)
def generate_route(
    payload: dict[str, Any] = Body(...),
) -> GenerateResponse:
    request = _parse_generate_request(payload)

    try:
        text = generate(request)
        return GenerateResponse(text=text)

    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        traceback.print_exc()

        if _debug_errors_enabled():
            detail = f"{type(exc).__name__}: {exc}"
        else:
            detail = "Generation failed."

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=detail,
        ) from exc


@app.post(
    "/generate/stream",
    dependencies=[Depends(require_inference_auth)],
)
def generate_stream_route(
    payload: dict[str, Any] = Body(...),
) -> StreamingResponse:
    request = _parse_generate_request(payload)

    try:
        return StreamingResponse(
            generate_stream(request),
            media_type="text/plain; charset=utf-8",
        )

    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        traceback.print_exc()

        if _debug_errors_enabled():
            detail = f"{type(exc).__name__}: {exc}"
        else:
            detail = "Streaming generation failed."

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=detail,
        ) from exc
