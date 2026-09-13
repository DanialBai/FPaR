"""Build and atomically publish the canonical six-area price spine."""

from __future__ import annotations

import argparse
from pathlib import Path

from six_area_price_spine.config import REPO_ROOT
from six_area_price_spine.pipeline import PriceSpineInputs, run_price_spine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the six-area price spine from already-acquired, accepted "
            "official sources. This command performs no network requests."
        )
    )
    parser.add_argument("--foundation-master", type=Path, required=True)
    parser.add_argument("--source-catalog", type=Path, required=True)
    parser.add_argument("--carrier-crosswalk", type=Path, required=True)
    parser.add_argument("--gsp-crosswalk", type=Path, required=True)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    final_dir = run_price_spine(
        PriceSpineInputs(
            foundation_master=args.foundation_master,
            source_catalog=args.source_catalog,
            carrier_crosswalk=args.carrier_crosswalk,
            gsp_crosswalk=args.gsp_crosswalk,
            external_root=args.external_root,
            trusted_repo_root=REPO_ROOT,
            canonical=True,
        ),
        args.output_root,
        args.run_id,
    )
    print(f"Published six-area price spine: {final_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
