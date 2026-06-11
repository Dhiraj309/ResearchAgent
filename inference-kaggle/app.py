from __future__ import annotations

import hmac
import os
from typing import Annotated

import torch
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.responses import StreamingResponse

from model_loader import generate, generate_stream, get_model_settings, is_model_loaded
from schemas import GenerateRequest, GenerateResponse

load_dotenv()

app = FastAPI(title="Kaggle Inference Backend", version="0.1.0")


def _get_expected_token() -> str:
    token = os.getenv("INFERENCE_API_TOKEN")
    if not token:
        raise RuntimeError("INFERENCE_API_TOKEN is not configured.")
    return token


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
def generate_route(request: GenerateRequest) -> GenerateResponse:
    try:
        text = generate(request)
        return GenerateResponse(text=text)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Generation failed.",
        ) from exc


@app.post(
    "/generate/stream",
    dependencies=[Depends(require_inference_auth)],
)
def generate_stream_route(request: GenerateRequest) -> StreamingResponse:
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
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Streaming generation failed.",
        ) from exc
