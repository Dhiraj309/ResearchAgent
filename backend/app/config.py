from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    BACKEND_API_TOKEN: str = Field(min_length=1)

    KAGGLE_INFERENCE_URL: str = Field(min_length=1)
    KAGGLE_INFERENCE_TOKEN: str = Field(min_length=1)

    DEFAULT_MODEL: str = "research-qwen-kaggle"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    ARXIV_MAX_RESULTS: int = Field(default=20, ge=1, le=100)
    TOP_K_PAPERS: int = Field(default=5, ge=1, le=20)
    REQUEST_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
