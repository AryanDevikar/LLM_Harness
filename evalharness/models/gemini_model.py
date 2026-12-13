"""Gemini adapter. Requires:  pip install -e ".[gemini]"  and GEMINI_API_KEY."""

from __future__ import annotations

import os
import time

from .base import ModelResponse


class GeminiAdapter:
    provider = "gemini"

    def __init__(self, name: str, model: str):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError('Gemini SDK missing. Run: pip install -e ".[gemini]"') from exc
        self.name = name
        self.model_id = model
        self._types = types
        self._client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    async def generate(
        self,
        messages: list[dict],
        *,
        system: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int = 512,
    ) -> ModelResponse:
        types = self._types
        contents = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part(text=m["content"])],
            )
            for m in messages
        ]
        config_kwargs: dict = {"max_output_tokens": max_tokens}
        if system:
            config_kwargs["system_instruction"] = system
        if temperature is not None:
            config_kwargs["temperature"] = temperature

        start = time.perf_counter()
        resp = await self._client.aio.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        latency = time.perf_counter() - start

        meta = getattr(resp, "usage_metadata", None)
        usage = {
            "input_tokens": getattr(meta, "prompt_token_count", None),
            "output_tokens": getattr(meta, "candidates_token_count", None),
        }
        return ModelResponse(text=resp.text or "", latency_s=latency, usage=usage)
