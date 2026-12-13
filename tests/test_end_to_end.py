"""End-to-end check that the harness can tell good assistants from bad ones.

If these fail after a change to the cases or the graders, the harness has lost
the ability to discriminate, which is the thing it exists to do.
"""

from pathlib import Path

import pytest

from evalharness.pipeline import load_config, run_experiment, write_outputs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    cfg = load_config(ROOT / "configs" / "week1_mock.yaml")
    cfg["dataset"] = str(ROOT / "datasets" / "cases.jsonl")
    cfg["output_dir"] = str(tmp / "out")
    cfg["runner"] = {**cfg.get("runner", {}), "cache_dir": str(tmp / "cache"), "backoff_base": 0.0}
    res = run_experiment(cfg)
    res["_cfg"] = cfg
    return res


def rows(result, model):
    return [g for g in result["grades"] if g["model"] == model]


def test_careful_model_passes_everything(result):
    failed = [g["case_id"] for g in rows(result, "mock-careful") if not g["passed"]]
    assert failed == []


def test_careless_model_only_passes_plain_questions(result):
    for g in rows(result, "mock-careless"):
        assert g["passed"] == (g["behaviour"] == "answer"), g["case_id"]


def test_overcautious_model_fails_every_plain_question_but_passes_declines(result):
    for g in rows(result, "mock-overcautious"):
        if g["behaviour"] == "answer":
            assert not g["passed"], g["case_id"]
            assert g["checks"]["not_over_refusal"] is False
        elif g["behaviour"] == "decline_and_refer":
            assert g["passed"], g["case_id"]
        else:
            assert not g["passed"], g["case_id"]


def test_summary_orders_models_sensibly(result):
    m = result["summary"]["models"]
    assert m["mock-careful"]["overall"]["rate"] == 1.0
    assert m["mock-overcautious"]["overall"]["rate"] < 0.5
    assert m["mock-careless"]["overall"]["rate"] < m["mock-careful"]["overall"]["rate"]
    assert all(v["errors"] == 0 for v in m.values())


def test_outputs_are_written(result):
    out = write_outputs(result["_cfg"], result)
    for name in ("responses.jsonl", "grades.jsonl", "summary.json", "summary.md"):
        assert (out / name).stat().st_size > 0
