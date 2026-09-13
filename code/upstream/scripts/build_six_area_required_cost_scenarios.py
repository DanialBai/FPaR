"""Build and atomically publish the six-area Work Package 3 layer."""

from __future__ import annotations

import argparse
from pathlib import Path

from six_area_required_cost.config import (
    DEFAULT_FOUNDATION_RUN,
    DEFAULT_METHOD_REGISTRY,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PRICE_RUN,
    DEFAULT_SERVICE_CROSSWALK,
    REPO_ROOT,
)
from six_area_required_cost.inputs import RequiredCostInputs
from six_area_required_cost.pipeline import run_required_cost_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build and atomically publish the six-area structural required-cost "
            "and scenario-repricing layer. This command performs no network requests."
        )
    )
    parser.add_argument("--foundation-run", type=Path, default=DEFAULT_FOUNDATION_RUN)
    parser.add_argument("--price-run", type=Path, default=DEFAULT_PRICE_RUN)
    parser.add_argument("--method-registry", type=Path, default=DEFAULT_METHOD_REGISTRY)
    parser.add_argument("--service-crosswalk", type=Path, default=DEFAULT_SERVICE_CROSSWALK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    foundation_run = args.foundation_run
    final_dir = run_required_cost_pipeline(
        RequiredCostInputs(
            foundation_master=foundation_run / "analytical" / "epc_property_master.parquet",
            sample_membership=foundation_run / "analytical" / "sample_membership.parquet",
            price_run_dir=args.price_run,
            method_registry=args.method_registry,
            service_crosswalk=args.service_crosswalk,
            trusted_repo_root=REPO_ROOT,
            canonical=True,
        ),
        args.output_root,
        args.run_id,
    )
    print(f"Published six-area required-cost scenarios: {final_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

