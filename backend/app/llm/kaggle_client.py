from collections.abc import AsyncIterator

import httpx

from app.config import Settings


class KaggleInferenceError(RuntimeError):
    """Raised when the Kaggle inference backend cannot return a valid response."""


class KaggleClient:
    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.KAGGLE_INFERENCE_URL.rstrip("/")
        self._token = settings.KAGGLE_INFERENCE_TOKEN
        self._timeout_seconds = settings.REQUEST_TIMEOUT_SECONDS

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

    async def generate(
        self,
        *,
        messages: list[dict[str, str]],
        max_new_tokens: int | None,
        temperature: float | None,
    ) -> str:
        payload = {
            "messages": messages,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        }

        try:
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                response = await client.post(
                    f"{self._base_url}/generate",
                    headers=self._headers,
                    json=payload,
                )
                response.raise_for_status()

        except httpx.TimeoutException as exc:
            raise KaggleInferenceError("Kaggle inference request timed out.") from exc

        except httpx.HTTPStatusError as exc:
            raise KaggleInferenceError(
                f"Kaggle inference returned HTTP {exc.response.status_code}: "
                f"{exc.response.text[:500]}"
            ) from exc

        except httpx.RequestError as exc:
            raise KaggleInferenceError("Could not connect to Kaggle inference.") from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise KaggleInferenceError("Kaggle inference returned non-JSON response.") from exc

        text = data.get("text")

        if not isinstance(text, str):
            raise KaggleInferenceError("Kaggle inference returned an invalid payload.")

        return text

    async def generate_stream(
        self,
        *,
        messages: list[dict[str, str]],
        max_new_tokens: int | None,
        temperature: float | None,
    ) -> AsyncIterator[str]:
        payload = {
            "messages": messages,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        }

        timeout = httpx.Timeout(self._timeout_seconds)

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self._base_url}/generate/stream",
                    headers=self._headers,
                    json=payload,
                ) as response:
                    response.raise_for_status()

                    async for chunk in response.aiter_text():
                        if chunk:
                            yield chunk

        except httpx.TimeoutException as exc:
            raise KaggleInferenceError("Kaggle streaming request timed out.") from exc

        except httpx.HTTPStatusError as exc:
            raise KaggleInferenceError(
                f"Kaggle streaming returned HTTP {exc.response.status_code}: "
                f"{exc.response.text[:500]}"
            ) from exc

        except httpx.RequestError as exc:
            raise KaggleInferenceError("Could not connect to Kaggle streaming.") from exc
