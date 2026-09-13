"""Read-only validation CLI for a published six-area price-spine run."""

from __future__ import annotations

import argparse
from pathlib import Path

from six_area_price_spine.config import REPO_ROOT
from six_area_price_spine.independent import validate_published_price_spine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independently and read-only validate a published price spine."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--trusted-repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Trusted repository root containing accepted source bytes.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checks = validate_published_price_spine(
        args.run_dir, args.trusted_repo_root
    )
    for check in checks:
        print(
            f"{check.status:4s} {check.check_id}: "
            f"actual={check.actual}; expected={check.expected}"
        )
    pass_count = sum(check.status == "PASS" for check in checks)
    warn_count = sum(check.status == "WARN" for check in checks)
    fail_count = sum(check.status == "FAIL" for check in checks)
    print(
        f"Six-area price-spine QA PASS={pass_count} "
        f"WARN={warn_count} FAIL={fail_count}"
    )
    return 1 if fail_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
