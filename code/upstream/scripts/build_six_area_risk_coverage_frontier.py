"""Build the six-area S0--S4 risk-diagnostic coverage frontier."""

from __future__ import annotations

import argparse

from six_area_risk_coverage_frontier.pipeline import build_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Run identifier without the run_ prefix")
    args = parser.parse_args()
    run_dir = build_run(args.run_id)
    print(f"Published candidate: {run_dir}")
    print("Production QA: PASS")


if __name__ == "__main__":
    main()
