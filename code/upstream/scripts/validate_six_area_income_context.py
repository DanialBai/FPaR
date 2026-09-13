"""Independently validate a published six-area income-context run."""

from __future__ import annotations

import argparse
from pathlib import Path

from six_area_income_context.pipeline import validate_published_run
from six_area_income_context.qa import qa_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only validation of a six-area income-context run."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Trusted repository root containing the five canonical inputs.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checks = validate_published_run(
        args.run_dir,
        repo_root=args.repo_root,
    )
    summary = qa_summary(checks)
    for check in checks:
        print(
            f"{check.status:4s} {check.check_id}: "
            f"actual={check.actual}; expected={check.expected}"
        )
    print(
        f"Income-context QA PASS={summary['PASS']} "
        f"WARN={summary['WARN']} FAIL={summary['FAIL']}"
    )
    return 1 if summary["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
