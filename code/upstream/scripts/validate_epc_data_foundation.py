"""Read-only validator for a published EPC certificate foundation run."""

from __future__ import annotations

import argparse
from pathlib import Path

from epc_foundation.pipeline import validate_published_run
from epc_foundation.qa import qa_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Independently validate a published EPC certificate foundation; "
            "recommendations remain outside scope."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checks = validate_published_run(args.run_dir)
    summary = qa_summary(checks)
    for check in checks:
        print(
            f"{check.status:4s} {check.check_id}: "
            f"actual={check.actual}; expected={check.expected}"
        )
    print(
        f"Certificate QA PASS={summary['PASS']} WARN={summary['WARN']} "
        f"FAIL={summary['FAIL']}"
    )
    print("Recommendations processed: no")
    return 1 if summary["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
