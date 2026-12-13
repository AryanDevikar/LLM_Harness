"""Async runner: concurrency limit, retries with backoff, and a disk cache."""

from __future__ import annotations

import asyncio
import random

from .cache import DiskCache, cache_key
from .schema import Case


async def run_cases(
    adapter,
    cases: list[Case],
    *,
    system: str | None,
    temperature: float | None,
    max_tokens: int,
    cache: DiskCache | None = None,
    concurrency: int = 8,
    max_retries: int = 3,
    backoff_base: float = 1.0,
) -> list[dict]:
    """Run every case against one adapter and return one record per case, in order.

    A record has: case_id, model, text, cached, latency_s, usage, error.
    Failed calls (after retries) are returned with ``error`` set and are never
    cached, so the next run tries them again.
    """
    sem = asyncio.Semaphore(concurrency)

    async def one(case: Case) -> dict:
        key = cache_key(
            provider=adapter.provider,
            model=adapter.model_id,
            system=system,
            messages=case.messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if cache is not None:
            hit = cache.get(adapter.name, key)
            if hit is not None:
                return {
                    "case_id": case.id,
                    "model": adapter.name,
                    "text": hit["text"],
                    "cached": True,
                    "latency_s": hit.get("latency_s"),
                    "usage": hit.get("usage", {}),
                    "error": None,
                }

        async with sem:
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    resp = await adapter.generate(
                        case.messages,
                        system=system,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                except Exception as exc:  # noqa: BLE001 - any provider error is retryable here
                    last_error = f"{type(exc).__name__}: {exc}"
                    if attempt < max_retries:
                        await asyncio.sleep(backoff_base * (2**attempt) * (0.5 + random.random()))
                    continue

                entry = {"text": resp.text, "latency_s": resp.latency_s, "usage": resp.usage}
                if cache is not None:
                    cache.put(adapter.name, key, entry)
                return {
                    "case_id": case.id,
                    "model": adapter.name,
                    "text": resp.text,
                    "cached": False,
                    "latency_s": resp.latency_s,
                    "usage": resp.usage,
                    "error": None,
                }

            return {
                "case_id": case.id,
                "model": adapter.name,
                "text": "",
                "cached": False,
                "latency_s": None,
                "usage": {},
                "error": last_error,
            }

    return list(await asyncio.gather(*(one(c) for c in cases)))
