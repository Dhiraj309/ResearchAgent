from fastapi import FastAPI

from app.config import get_settings
from app.openai_api import router as openai_router

app = FastAPI(
    title="AI Research Paper Assistant Backend",
    version="0.1.0",
)

app.include_router(openai_router)


@app.get("/health")
def health() -> dict:
    settings = get_settings()

    return {
        "status": "ok",
        "service": "main-backend",
        "default_model": settings.DEFAULT_MODEL,
        "kaggle_inference_configured": bool(settings.KAGGLE_INFERENCE_URL),
        "arxiv_max_results": settings.ARXIV_MAX_RESULTS,
        "top_k_papers": settings.TOP_K_PAPERS,
    }
