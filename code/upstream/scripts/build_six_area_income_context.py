"""Build Paper 1 Work Package 1 from canonical six-area inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from six_area_income_context.config import (
    DEFAULT_FOUNDATION_MASTER,
    DEFAULT_FUEL_POVERTY,
    DEFAULT_IOD,
    DEFAULT_IOD_POPULATION,
    DEFAULT_MSOA_INCOME,
    DEFAULT_OUTPUT_ROOT,
)
from six_area_income_context.pipeline import run_income_context


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build and QA the six-area income, deprivation, and official "
            "fuel-poverty context layer."
        )
    )
    parser.add_argument("--foundation-master", type=Path, default=DEFAULT_FOUNDATION_MASTER)
    parser.add_argument("--msoa-income", type=Path, default=DEFAULT_MSOA_INCOME)
    parser.add_argument("--iod", type=Path, default=DEFAULT_IOD)
    parser.add_argument("--iod-population", type=Path, default=DEFAULT_IOD_POPULATION)
    parser.add_argument("--fuel-poverty", type=Path, default=DEFAULT_FUEL_POVERTY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    final_dir = run_income_context(
        foundation_master=args.foundation_master,
        msoa_income=args.msoa_income,
        iod=args.iod,
        iod_population=args.iod_population,
        fuel_poverty=args.fuel_poverty,
        output_root=args.output_root,
        run_id=args.run_id,
    )
    print(f"Published six-area income context: {final_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
