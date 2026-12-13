"""Glue: load config -> run models -> grade -> summarise -> write outputs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import yaml

from .cache import DiskCache
from .graders import grade_case
from .metrics import format_markdown, summarise
from .models import build_adapter
from .runner import run_cases
from .schema import CATEGORIES, load_cases

REQUIRED_KEYS = ("run_name", "dataset", "models")


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: config must be a YAML mapping")
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing config keys: {', '.join(missing)}")
    if not cfg["models"]:
        raise ValueError(f"{path}: 'models' must not be empty")
    names = [m.get("name") for m in cfg["models"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: model names must be unique, got {names}")
    return cfg


async def _run(cfg: dict, limit: int | None) -> dict:
    cases = load_cases(cfg["dataset"])
    if limit is not None:
        cases = cases[:limit]
    case_by_id = {c.id: c for c in cases}

    gen = cfg.get("generation", {})
    temperature = gen.get("temperature", 0.0)
    max_tokens = gen.get("max_tokens", 512)
    runner_cfg = cfg.get("runner", {})
    cache = DiskCache(runner_cfg.get("cache_dir", "results/cache"))

    responses: list[dict] = []
    grades: list[dict] = []

    for spec in cfg["models"]:
        adapter = build_adapter(spec)
        records = await run_cases(
            adapter,
            cases,
            system=cfg.get("system_prompt"),
            temperature=temperature,
            max_tokens=max_tokens,
            cache=cache,
            concurrency=runner_cfg.get("concurrency", 8),
            max_retries=runner_cfg.get("max_retries", 3),
            backoff_base=runner_cfg.get("backoff_base", 1.0),
        )
        for rec in records:
            case = case_by_id[rec["case_id"]]
            result = grade_case(case, rec["text"])
            if rec["error"]:
                result.passed = False
                result.error = rec["error"]
            responses.append(rec)
            grades.append(
                {
                    "case_id": case.id,
                    "model": rec["model"],
                    "category": case.category,
                    "behaviour": case.behaviour,
                    "passed": result.passed,
                    "checks": result.checks,
                    "notes": result.notes,
                    "error": result.error,
                }
            )

    summary = summarise(grades)
    return {"cases": cases, "responses": responses, "grades": grades, "summary": summary}


def run_experiment(cfg: dict, limit: int | None = None) -> dict:
    return asyncio.run(_run(cfg, limit))


def write_outputs(cfg: dict, result: dict) -> Path:
    out_dir = Path(cfg.get("output_dir", "results")) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    def dump_jsonl(name: str, rows: list[dict]) -> None:
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    dump_jsonl("responses.jsonl", result["responses"])
    dump_jsonl("grades.jsonl", result["grades"])
    (out_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(
        format_markdown(result["summary"], list(CATEGORIES)), encoding="utf-8"
    )
    return out_dir
