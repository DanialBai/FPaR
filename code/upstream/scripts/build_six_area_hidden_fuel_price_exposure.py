"""Build a noncanonical WP5 candidate or run the outcome-blind preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from six_area_hidden_fuel_price_exposure.config import (
    DEFAULT_GEOMETRY_FILE,
    DEFAULT_OUTPUT_ROOT,
    REPO_ROOT,
)
from six_area_hidden_fuel_price_exposure.diagnostics import (
    run_hidden_exposure_preflight,
)
from six_area_hidden_fuel_price_exposure.inputs import HiddenExposureInputs
from six_area_hidden_fuel_price_exposure.pipeline import (
    run_hidden_exposure_pipeline,
)


def _inputs_for_root(
    root: Path,
    *,
    wp4_run: Path | None = None,
    wp1_run: Path | None = None,
) -> HiddenExposureInputs:
    root = Path(root)
    defaults = HiddenExposureInputs()

    def relocate(path: Path) -> Path:
        return root / Path(path).relative_to(REPO_ROOT)

    return HiddenExposureInputs(
        wp4_pointer=relocate(defaults.wp4_pointer),
        wp4_run_dir=Path(wp4_run) if wp4_run is not None else relocate(defaults.wp4_run_dir),
        wp1_run_dir=Path(wp1_run) if wp1_run is not None else relocate(defaults.wp1_run_dir),
        epc_run_dir=relocate(defaults.epc_run_dir),
        official_workbook=relocate(defaults.official_workbook),
        trusted_repo_root=root,
        expected_hashes=defaults.expected_hashes,
        expectations=defaults.expectations,
        canonical=False,
    )


def _relocated_default(path: Path, trusted_root: Path) -> Path:
    if Path(trusted_root).resolve(strict=False) == REPO_ROOT.resolve(strict=False):
        return path
    return Path(trusted_root) / path.relative_to(REPO_ROOT)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the six-area WP5 hidden-exposure candidate without moving "
            "the canonical pointer, or execute an outcome-blind preflight."
        )
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--trusted-repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--wp4-run",
        type=Path,
        default=None,
        help="Named, hash-pinned WP4 v2 candidate; canonical pointer is not required.",
    )
    parser.add_argument(
        "--wp1-run",
        type=Path,
        default=None,
        help="Named, hash-pinned income-context v2 candidate.",
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--without-geometry",
        action="store_true",
        help="Record the spatial branch as not built; intended for isolated tests only.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inputs = _inputs_for_root(
        args.trusted_repo_root,
        wp4_run=args.wp4_run,
        wp1_run=args.wp1_run,
    )
    output = args.output_root
    if (
        Path(args.trusted_repo_root).resolve(strict=False)
        != REPO_ROOT.resolve(strict=False)
        and output == DEFAULT_OUTPUT_ROOT
    ):
        output = _relocated_default(DEFAULT_OUTPUT_ROOT, args.trusted_repo_root)
    geometry_file = (
        None
        if args.without_geometry
        else _relocated_default(DEFAULT_GEOMETRY_FILE, args.trusted_repo_root)
    )
    if args.preflight_only:
        report = run_hidden_exposure_preflight(
            inputs,
            output,
            geometry_file=geometry_file,
        )
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
        return 0 if report.hard_gate_passed else 2
    final = run_hidden_exposure_pipeline(
        inputs,
        output,
        args.run_id,
        trusted_root=args.trusted_repo_root,
        geometry_file=geometry_file,
    )
    print(f"Built validated noncanonical WP5 candidate: {final}")
    print("Canonical pointer unchanged; promotion requires the separate command.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
