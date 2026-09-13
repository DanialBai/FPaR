"""Read-only independent validation for a published Work Package 3 run."""

from __future__ import annotations

import argparse
from pathlib import Path

from six_area_required_cost.config import REPO_ROOT
from six_area_required_cost.independent import validate_published_required_cost_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independently validate a published six-area required-cost run."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checks = validate_published_required_cost_run(args.run_dir, REPO_ROOT)
    for check in checks:
        print(f"{check.status}\t{check.check_id}\t{check.actual}")
    fail = sum(check.status == "FAIL" for check in checks)
    warn = sum(check.status == "WARN" for check in checks)
    passed = sum(check.status == "PASS" for check in checks)
    print(f"Independent summary: PASS={passed} WARN={warn} FAIL={fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())

