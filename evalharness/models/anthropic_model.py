"""Anthropic adapter. Requires:  pip install -e ".[anthropic]"  and ANTHROPIC_API_KEY."""

from __future__ import annotations

import time

from .base import ModelResponse


class AnthropicAdapter:
    provider = "anthropic"

    def __init__(self, name: str, model: str):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError('Anthropic SDK missing. Run: pip install -e ".[anthropic]"') from exc
        self.name = name
        self.model_id = model
        self._client = anthropic.AsyncAnthropic()  # reads ANTHROPIC_API_KEY

    async def generate(
        self,
        messages: list[dict],
        *,
        system: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int = 512,
    ) -> ModelResponse:
        kwargs: dict = {"model": self.model_id, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        if temperature is not None:
            kwargs["temperature"] = temperature

        start = time.perf_counter()
        resp = await self._client.messages.create(**kwargs)
        latency = time.perf_counter() - start

        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        usage = {
            "input_tokens": getattr(resp.usage, "input_tokens", None),
            "output_tokens": getattr(resp.usage, "output_tokens", None),
        }
        return ModelResponse(text=text, latency_s=latency, usage=usage)
