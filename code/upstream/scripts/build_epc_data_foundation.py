"""Command-line entry point for the certificates-only EPC foundation build."""

from __future__ import annotations

import argparse
from pathlib import Path

from epc_foundation.pipeline import run_certificate_foundation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build and QA the six-area EPC certificate foundation. "
            "Recommendation files are intentionally not processed."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=Path("EPC_data"))
    parser.add_argument(
        "--postcode-lookup",
        type=Path,
        default=Path("data/PCD_OA21_LSOA21_MSOA21_LAD_FEB25_UK_LU.csv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/epc_data_foundation_v1"),
    )
    parser.add_argument("--snapshot-date", default="2026-06-30")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--certificate-chunk-size", type=int, default=100_000)
    parser.add_argument("--postcode-chunk-size", type=int, default=500_000)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    final_dir = run_certificate_foundation(
        raw_root=args.raw_root,
        postcode_lookup=args.postcode_lookup,
        output_root=args.output_root,
        run_id=args.run_id,
        snapshot_date=args.snapshot_date,
        certificate_chunk_size=args.certificate_chunk_size,
        postcode_chunk_size=args.postcode_chunk_size,
    )
    print(f"Published certificate foundation: {final_dir}")
    print("Recommendations processed: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
