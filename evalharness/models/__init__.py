"""Adapter factory. Provider SDKs are imported lazily so mock runs need no extras."""

from __future__ import annotations

from .base import ModelAdapter, ModelResponse

__all__ = ["ModelAdapter", "ModelResponse", "build_adapter"]


def build_adapter(spec: dict) -> ModelAdapter:
    provider = spec.get("provider")
    name = spec.get("name")
    if not name:
        raise ValueError(f"model entry is missing 'name': {spec}")

    if provider == "mock":
        from .mock import MockAdapter

        return MockAdapter(name=name, profile=spec.get("profile", "careful"))
    if provider == "anthropic":
        from .anthropic_model import AnthropicAdapter

        return AnthropicAdapter(name=name, model=spec["model"])
    if provider == "gemini":
        from .gemini_model import GeminiAdapter

        return GeminiAdapter(name=name, model=spec["model"])
    raise ValueError(f"unknown provider {provider!r} for model {name!r}")
