"""Read-only independent validator for one final WP5 run directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from six_area_hidden_fuel_price_exposure.config import REPO_ROOT
from six_area_hidden_fuel_price_exposure.independent import (
    checks_frame,
    validate_independently,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independently validate one named final WP5 run; never write it."
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--trusted-repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--allow-noncanonical-upstream",
        action="store_true",
        help="Validate pinned source hashes without requiring the WP4 canonical pointer.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    checks = validate_independently(
        args.run_dir,
        require_run_manifest=True,
        source_root=args.trusted_repo_root,
        require_wp4_pointer=not args.allow_noncanonical_upstream,
    )
    frame = checks_frame(checks)
    print(frame.to_csv(index=False, lineterminator="\n"), end="")
    counts = frame["status"].value_counts().sort_index().to_dict()
    print(json.dumps(counts, sort_keys=True))
    return 1 if frame["status"].eq("FAIL").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
