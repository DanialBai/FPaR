"""Summarise Dagum finite-variance numerical-buffer sensitivity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


QUANTILE_COLUMNS = tuple(f"fitted_p{x:02d}_gbp" for x in range(10, 100, 10))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--central", type=Path, required=True)
    parser.add_argument("--alternative", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    central = pd.read_csv(args.central, dtype={"lsoa21cd": "string"})
    rows: list[dict[str, object]] = []
    for path in args.alternative:
        alternative = pd.read_csv(path, dtype={"lsoa21cd": "string"})
        buffer_value = float(alternative["variance_constraint_buffer"].iloc[0])
        if alternative["variance_constraint_buffer"].nunique() != 1:
            raise ValueError(f"Multiple buffers in {path}")
        merged = central.merge(
            alternative,
            on="lsoa21cd",
            how="inner",
            validate="one_to_one",
            suffixes=("_central", "_alternative"),
        )
        mean_change = (
            merged["raw_mean_gbp_alternative"]
            / merged["raw_mean_gbp_central"]
            - 1.0
        ).abs() * 100.0
        quantile_changes: list[float] = []
        for column in QUANTILE_COLUMNS:
            quantile_changes.extend(
                (
                    (
                        merged[f"{column}_alternative"]
                        / merged[f"{column}_central"]
                        - 1.0
                    ).abs()
                    * 100.0
                ).tolist()
            )
        rows.append(
            {
                "variance_buffer": buffer_value,
                "lsoa_count": int(len(alternative)),
                "usable_fit_count": int(alternative["fit_usable"].sum()),
                "constraint_binding_count": int(
                    alternative["variance_constraint_binding"].sum()
                ),
                "median_mape_pct": float(alternative["lsoa_mape_pct"].median()),
                "max_mean_to_fitted_p50_ratio": float(
                    alternative["raw_mean_to_fitted_p50_ratio"].max()
                ),
                "median_abs_mean_change_vs_0_01_pct": float(mean_change.median()),
                "p95_abs_mean_change_vs_0_01_pct": float(mean_change.quantile(0.95)),
                "max_abs_mean_change_vs_0_01_pct": float(mean_change.max()),
                "lsoa_mean_change_over_1pct_count": int((mean_change > 1.0).sum()),
                "median_abs_quantile_change_vs_0_01_pct": float(
                    np.median(quantile_changes)
                ),
                "p95_abs_quantile_change_vs_0_01_pct": float(
                    np.quantile(quantile_changes, 0.95)
                ),
                "max_abs_quantile_change_vs_0_01_pct": float(
                    np.max(quantile_changes)
                ),
            }
        )
    output = pd.DataFrame(rows).sort_values("variance_buffer")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    summary = {
        "central_variance_buffer": 0.01,
        "alternative_count": int(len(output)),
        "max_abs_mean_change_pct_across_alternatives": float(
            output["max_abs_mean_change_vs_0_01_pct"].max()
        ),
        "max_abs_quantile_change_pct_across_alternatives": float(
            output["max_abs_quantile_change_vs_0_01_pct"].max()
        ),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(output.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
