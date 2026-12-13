"""The one interface every model adapter implements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ModelResponse:
    text: str
    latency_s: float = 0.0
    usage: dict = field(default_factory=dict)


class ModelAdapter(Protocol):
    name: str      # label used in reports and as the cache folder
    provider: str  # "anthropic", "gemini", "mock"
    model_id: str  # the provider's own model identifier

    async def generate(
        self,
        messages: list[dict],
        *,
        system: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int = 512,
    ) -> ModelResponse: ...
