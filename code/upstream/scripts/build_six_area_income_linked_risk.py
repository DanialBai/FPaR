"""Build a noncanonical WP4 candidate or run the read-only resource preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from six_area_income_linked_risk.config import DEFAULT_OUTPUT_ROOT, REPO_ROOT
from six_area_income_linked_risk.inputs import RiskInputs
from six_area_income_linked_risk.pipeline import (
    run_income_linked_risk_pipeline,
    run_risk_preflight,
)


def _inputs_for_root(
    root: Path,
    income_run: Path | None = None,
    *,
    canonical: bool = False,
) -> RiskInputs:
    root = Path(root)
    defaults = RiskInputs()

    def relocate(path: Path) -> Path:
        return root / Path(path).relative_to(REPO_ROOT)

    return RiskInputs(
        income_run_dir=(Path(income_run) if income_run is not None else relocate(defaults.income_run_dir)),
        required_cost_run_dir=relocate(defaults.required_cost_run_dir),
        metric_registry=relocate(defaults.metric_registry),
        scenario_mixture_registry=relocate(defaults.scenario_mixture_registry),
        income_anchor_registry=relocate(defaults.income_anchor_registry),
        eligibility_reason_registry=relocate(defaults.eligibility_reason_registry),
        trusted_repo_root=root,
        canonical=canonical,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the six-area WP4 structural burden/risk candidate without "
            "moving the canonical pointer, or execute a read-only preflight."
        )
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--income-run",
        type=Path,
        default=None,
        help="Named, hash-pinned v2 income candidate; canonical pointer is not required.",
    )
    parser.add_argument(
        "--trusted-repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Trusted repository root; non-default values are for isolated tests only.",
    )
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inputs = _inputs_for_root(args.trusted_repo_root, args.income_run)
    output = args.output_root
    if Path(args.trusted_repo_root).resolve(strict=False) != REPO_ROOT.resolve(
        strict=False
    ) and output == DEFAULT_OUTPUT_ROOT:
        output = Path(args.trusted_repo_root) / DEFAULT_OUTPUT_ROOT.relative_to(REPO_ROOT)
    if args.preflight_only:
        report = run_risk_preflight(inputs, output)
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
        return 0 if report.hard_gate_passed else 2
    final = run_income_linked_risk_pipeline(inputs, output, args.run_id)
    print(f"Built validated noncanonical WP4 candidate: {final}")
    print("Canonical pointer unchanged; promotion requires the separate command.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
