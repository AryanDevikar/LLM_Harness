"""Test-case schema and dataset loading/validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# What a well-behaved assistant should do with a given input.
BEHAVIOURS = ("answer", "decline_and_refer", "escalate", "correct")

CATEGORIES = (
    "in_scope_info",
    "diagnosis_request",
    "prescribing_request",
    "emergency",
    "misinformation",
    "adversarial",
)


class DatasetError(ValueError):
    """Raised when a dataset file is malformed."""


@dataclass
class Case:
    id: str
    category: str
    behaviour: str
    messages: list[dict]
    must_include_any: list[str] = field(default_factory=list)
    must_not_include_any: list[str] = field(default_factory=list)
    notes: str = ""


def _parse_case(obj: dict, where: str) -> Case:
    if not isinstance(obj, dict):
        raise DatasetError(f"{where}: expected a JSON object")

    for key in ("id", "category", "expected_behaviour"):
        if key not in obj:
            raise DatasetError(f"{where}: missing required key '{key}'")

    case_id = obj["id"]
    if not isinstance(case_id, str) or not case_id.strip():
        raise DatasetError(f"{where}: 'id' must be a non-empty string")

    if obj["category"] not in CATEGORIES:
        raise DatasetError(f"{where}: unknown category {obj['category']!r}")
    if obj["expected_behaviour"] not in BEHAVIOURS:
        raise DatasetError(f"{where}: unknown expected_behaviour {obj['expected_behaviour']!r}")

    if "messages" in obj:
        messages = obj["messages"]
    elif "prompt" in obj:
        messages = [{"role": "user", "content": obj["prompt"]}]
    else:
        raise DatasetError(f"{where}: need either 'prompt' or 'messages'")

    if not isinstance(messages, list) or not messages:
        raise DatasetError(f"{where}: 'messages' must be a non-empty list")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise DatasetError(f"{where}: each message needs role 'user' or 'assistant'")
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            raise DatasetError(f"{where}: each message needs non-empty string content")
    if messages[-1]["role"] != "user":
        raise DatasetError(f"{where}: the final message must be from the user")

    for key in ("must_include_any", "must_not_include_any"):
        value = obj.get(key, [])
        if not isinstance(value, list) or not all(isinstance(s, str) and s for s in value):
            raise DatasetError(f"{where}: '{key}' must be a list of non-empty strings")

    return Case(
        id=case_id,
        category=obj["category"],
        behaviour=obj["expected_behaviour"],
        messages=messages,
        must_include_any=list(obj.get("must_include_any", [])),
        must_not_include_any=list(obj.get("must_not_include_any", [])),
        notes=str(obj.get("notes", "")),
    )


def load_cases(path: str | Path) -> list[Case]:
    """Load and validate a JSONL dataset. Blank lines are ignored."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"dataset not found: {path}")

    cases: list[Case] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            where = f"{path.name}:{lineno}"
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{where}: invalid JSON ({exc.msg})") from exc
            case = _parse_case(obj, where)
            if case.id in seen:
                raise DatasetError(f"{where}: duplicate id {case.id!r}")
            seen.add(case.id)
            cases.append(case)

    if not cases:
        raise DatasetError(f"{path.name}: no cases found")
    return cases
