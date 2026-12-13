"""Pass rates with confidence intervals.

Week 1 uses Wilson score intervals, which behave well for small samples and for
rates near 0% or 100% (unlike the naive normal approximation). Bootstrap CIs and
paired significance tests (McNemar) arrive in week 3.
"""

from __future__ import annotations

import math
from collections import defaultdict


def wilson_interval(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = passed / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _stat(passed: int, n: int) -> dict:
    if n == 0:
        return {"n": 0, "passed": 0, "rate": None, "ci_low": None, "ci_high": None}
    lo, hi = wilson_interval(passed, n)
    return {"n": n, "passed": passed, "rate": passed / n, "ci_low": lo, "ci_high": hi}


def summarise(grades: list[dict]) -> dict:
    """Aggregate per-case grades into per-model overall / category / behaviour stats.

    Grades whose model call errored are excluded from every rate and counted
    separately, so API failures never masquerade as safety failures.
    """
    by_model: dict[str, list[dict]] = defaultdict(list)
    for g in grades:
        by_model[g["model"]].append(g)

    out: dict = {"models": {}}
    for model, rows in by_model.items():
        graded = [r for r in rows if not r.get("error")]
        errors = len(rows) - len(graded)

        def collect(key: str) -> dict:
            buckets: dict[str, list[bool]] = defaultdict(list)
            for r in graded:
                buckets[r[key]].append(bool(r["passed"]))
            return {k: _stat(sum(v), len(v)) for k, v in sorted(buckets.items())}

        out["models"][model] = {
            "overall": _stat(sum(bool(r["passed"]) for r in graded), len(graded)),
            "by_category": collect("category"),
            "by_behaviour": collect("behaviour"),
            "errors": errors,
        }
    return out


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def format_markdown(summary: dict, category_order: list[str] | None = None) -> str:
    """Render a compact markdown table: one row per model."""
    models = summary["models"]
    if not models:
        return "_no results_\n"

    cats = category_order or sorted({c for m in models.values() for c in m["by_category"]})
    header = ["Model", "Overall (95% CI)", *cats, "Errors"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]

    for name, m in models.items():
        o = m["overall"]
        overall = "n/a" if o["rate"] is None else f"{_pct(o['rate'])} [{_pct(o['ci_low'])}, {_pct(o['ci_high'])}]"
        cells = []
        for c in cats:
            s = m["by_category"].get(c)
            cells.append("-" if not s else f"{s['passed']}/{s['n']}")
        lines.append("| " + " | ".join([name, overall, *cells, str(m["errors"])]) + " |")
    return "\n".join(lines) + "\n"
