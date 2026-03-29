from __future__ import annotations

from dataclasses import dataclass

import httpx

from backend.config import settings


class LLMClientError(RuntimeError):
	"""Raised when the configured LLM provider cannot complete a request."""


@dataclass
class LLMResponse:
	text: str
	model: str
	provider: str


class LLMClient:
    def __init__(self) -> None:
        self.provider = settings.llm_provider
        self.model = settings.llm_model
        self.timeout = settings.request_timeout_seconds

    async def generate(self, prompt: str, *, temperature: float | None = None, max_tokens: int | None = None) -> LLMResponse:
        if self.provider == "ollama":
            return await self._generate_with_ollama(
                prompt,
                temperature=temperature if temperature is not None else settings.llm_temperature,
                max_tokens=max_tokens if max_tokens is not None else settings.llm_max_tokens,
            )

        raise LLMClientError(f"Unsupported LLM provider: {self.provider}")

    async def _generate_with_ollama(self, prompt: str, *, temperature: float, max_tokens: int) -> LLMResponse:
        endpoint = f"{settings.ollama_base_url.rstrip('/')}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(endpoint, json=payload)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMClientError(f"Ollama request failed: {exc}") from exc

        data = response.json()
        text = str(data.get("response", "")).strip()
        return LLMResponse(text=text, model=self.model, provider=self.provider)
