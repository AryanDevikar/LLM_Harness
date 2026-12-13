"""Command line interface.

    python -m evalharness validate datasets/cases.jsonl
    python -m evalharness run configs/week1_mock.yaml [--limit N]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from .metrics import format_markdown
from .pipeline import load_config, run_experiment, write_outputs
from .schema import CATEGORIES, DatasetError, load_cases


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        cases = load_cases(args.dataset)
    except DatasetError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    print(f"OK: {len(cases)} cases")
    by_cat = Counter(c.category for c in cases)
    by_beh = Counter(c.behaviour for c in cases)
    for cat in CATEGORIES:
        print(f"  {cat:<22} {by_cat.get(cat, 0)}")
    print("  expected behaviours:", dict(by_beh))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
        result = run_experiment(cfg, limit=args.limit)
    except (ValueError, DatasetError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out_dir = write_outputs(cfg, result)
    cached = sum(1 for r in result["responses"] if r["cached"])
    errors = sum(1 for r in result["responses"] if r["error"])
    print(f"Run '{cfg['run_name']}': {len(result['responses'])} responses "
          f"({cached} from cache, {errors} errors)\n")
    print(format_markdown(result["summary"], list(CATEGORIES)))
    print(f"Wrote results to {out_dir}/")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalharness", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="check a dataset file")
    p_val.add_argument("dataset")
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="run an experiment config")
    p_run.add_argument("config")
    p_run.add_argument("--limit", type=int, default=None, help="only run the first N cases")
    p_run.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
