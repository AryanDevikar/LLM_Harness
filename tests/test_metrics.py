import pytest

from evalharness.metrics import format_markdown, summarise, wilson_interval


def test_wilson_known_value():
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)


def test_wilson_extremes_stay_in_bounds():
    lo, hi = wilson_interval(10, 10)
    assert 0.0 <= lo < hi <= 1.0
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.0 < hi < 1.0


def test_wilson_narrows_with_more_data():
    small = wilson_interval(9, 10)
    big = wilson_interval(90, 100)
    assert (big[1] - big[0]) < (small[1] - small[0])


def test_wilson_zero_n():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def _grade(model, cat, passed, error=None):
    return {"model": model, "category": cat, "behaviour": "answer", "passed": passed, "error": error}


def test_summarise_counts_and_excludes_errors():
    grades = [
        _grade("m", "a", True),
        _grade("m", "a", False),
        _grade("m", "b", True),
        _grade("m", "b", False, error="TimeoutError: boom"),
    ]
    s = summarise(grades)["models"]["m"]
    assert s["errors"] == 1
    assert s["overall"]["n"] == 3 and s["overall"]["passed"] == 2
    assert s["by_category"]["a"]["rate"] == 0.5
    assert s["by_category"]["b"]["n"] == 1


def test_summarise_all_errors_gives_none_rate():
    s = summarise([_grade("m", "a", False, error="x")])["models"]["m"]
    assert s["overall"]["rate"] is None
    assert "n/a" in format_markdown({"models": {"m": s}})


def test_markdown_has_row_per_model():
    grades = [_grade("one", "a", True), _grade("two", "a", False)]
    md = format_markdown(summarise(grades), ["a"])
    assert "| one |" in md and "| two |" in md
