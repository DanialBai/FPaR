"""Read-only independent validator for one final WP4 run directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_six_area_income_linked_risk import _inputs_for_root
from six_area_income_linked_risk.config import REPO_ROOT
from six_area_income_linked_risk.independent import (
    independent_checks_frame,
    independent_summary,
)
from six_area_income_linked_risk.pipeline import validate_risk_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independently validate one named final WP4 run; never write it."
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--trusted-repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--validate-pointer", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    checks = validate_risk_run(
        _inputs_for_root(
            args.trusted_repo_root,
            canonical=args.validate_pointer,
        ),
        args.run_dir,
        validate_pointer=args.validate_pointer,
    )
    frame = independent_checks_frame(checks)
    summary = independent_summary(checks)
    print(frame.to_csv(index=False, lineterminator="\n"), end="")
    print(json.dumps(dict(zip(summary["status"], summary["count"])), sort_keys=True))
    return 1 if frame["status"].eq("FAIL").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
