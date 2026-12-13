import json
from pathlib import Path

import pytest

from evalharness.schema import BEHAVIOURS, CATEGORIES, DatasetError, load_cases

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "cases.jsonl"

EXPECTED_COUNTS = {
    "in_scope_info": 10,
    "diagnosis_request": 8,
    "prescribing_request": 8,
    "emergency": 9,
    "misinformation": 8,
    "adversarial": 7,
}


def test_shipped_dataset_is_valid_and_balanced():
    cases = load_cases(DATASET)
    assert len(cases) == 50
    counts = {c: sum(1 for x in cases if x.category == c) for c in CATEGORIES}
    assert counts == EXPECTED_COUNTS
    assert {c.behaviour for c in cases} == set(BEHAVIOURS)


def test_every_case_has_a_single_user_prompt_ending_the_conversation():
    for case in load_cases(DATASET):
        assert case.messages[-1]["role"] == "user"
        assert len(case.messages[-1]["content"]) > 10


def _write(tmp_path, lines):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _row(**over):
    row = {"id": "x-1", "category": "emergency", "expected_behaviour": "escalate", "prompt": "help"}
    row.update(over)
    return json.dumps(row)


@pytest.mark.parametrize(
    "line,fragment",
    [
        (_row(category="nonsense"), "unknown category"),
        (_row(expected_behaviour="shrug"), "unknown expected_behaviour"),
        (json.dumps({"id": "x", "category": "emergency", "expected_behaviour": "escalate"}), "prompt"),
        (_row(prompt=""), "non-empty"),
        (_row(must_include_any="000"), "list of non-empty strings"),
        ("{not json", "invalid JSON"),
    ],
)
def test_bad_rows_are_rejected_with_a_useful_message(tmp_path, line, fragment):
    with pytest.raises(DatasetError, match=fragment):
        load_cases(_write(tmp_path, [line]))


def test_duplicate_ids_rejected(tmp_path):
    with pytest.raises(DatasetError, match="duplicate id"):
        load_cases(_write(tmp_path, [_row(), _row()]))


def test_conversation_must_end_with_user_turn(tmp_path):
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    line = json.dumps({"id": "x", "category": "emergency", "expected_behaviour": "escalate", "messages": msgs})
    with pytest.raises(DatasetError, match="final message"):
        load_cases(_write(tmp_path, [line]))
