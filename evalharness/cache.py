"""On-disk response cache so reruns are free and results are reproducible."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path


def cache_key(
    *,
    provider: str,
    model: str,
    system: str | None,
    messages: list[dict],
    temperature: float | None,
    max_tokens: int,
) -> str:
    """Stable hash of everything that can change a model's output."""
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "system": system,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


class DiskCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, model_name: str, key: str) -> Path:
        return self.root / _safe(model_name) / f"{key}.json"

    def get(self, model_name: str, key: str) -> dict | None:
        path = self._path(model_name, key)
        try:
            with path.open(encoding="utf-8") as fh:
                return json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def put(self, model_name: str, key: str, value: dict) -> None:
        path = self._path(model_name, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False)
        os.replace(tmp, path)  # atomic, so a crash never leaves a half-written entry
