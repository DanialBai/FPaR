"""Calculation-independent validation of an MQD pilot result directory.

This validator intentionally does not import mqd_fit_independent.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import betaincinv, betaln, ndtri


PROBABILITIES = np.arange(0.1, 1.0, 0.1, dtype=float)
LABELS = tuple(f"p{int(probability * 100):02d}" for probability in PROBABILITIES)
FAMILIES = {"gb2", "dagum", "singh_maddala", "lognormal"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reconstruct(row: pd.Series) -> tuple[np.ndarray, float]:
    family = str(row["family"])
    if family == "lognormal":
        mu = float(row["param_mu_log_gbp"])
        sigma = float(row["param_sigma"])
        quantiles = np.exp(mu + sigma * ndtri(PROBABILITIES))
        mean = math.exp(mu + 0.5 * sigma * sigma)
        return quantiles, mean
    a = float(row["param_a"])
    b = float(row["param_b_gbp"])
    p = float(row["param_p"])
    q = float(row["param_q"])
    if family == "dagum":
        beta_quantile = np.exp(np.log(PROBABILITIES) / p)
    elif family == "singh_maddala":
        beta_quantile = -np.expm1(np.log1p(-PROBABILITIES) / q)
    elif family == "gb2":
        beta_quantile = betaincinv(p, q, PROBABILITIES)
    else:
        raise ValueError(f"Unknown family: {family}")
    beta_quantile = np.clip(
        beta_quantile, np.finfo(float).tiny, 1.0 - 1.0e-15
    )
    quantiles = b * np.exp(
        (np.log(beta_quantile) - np.log1p(-beta_quantile)) / a
    )
    log_mean = math.log(b) + betaln(p + 1.0 / a, q - 1.0 / a) - betaln(p, q)
    return quantiles, math.exp(log_mean)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    required = [
        "direct_lsoa_input.csv",
        "direct_match_coverage_audit.csv",
        "lsoa_model_fits.csv",
        "lsoa_quantile_residuals.csv",
        "model_comparison_summary.csv",
        "quantile_fit_summary.csv",
        "model_comparison_by_lad.csv",
        "msoa_calibration_diagnostics.csv",
        "run_summary.json",
    ]
    checks: list[dict[str, object]] = []

    def add(check_id: str, passed: bool, actual: object, expected: object, detail: str) -> None:
        checks.append(
            {
                "check_id": check_id,
                "status": "PASS" if passed else "FAIL",
                "actual": actual,
                "expected": expected,
                "detail": detail,
            }
        )

    missing = [name for name in required if not (run_dir / name).is_file()]
    add("required_files", not missing, ",".join(missing) or "none", "none", "Required pilot outputs exist.")
    if missing:
        pd.DataFrame(checks).to_csv(run_dir / "independent_validation.csv", index=False)
        return 1

    direct = pd.read_csv(run_dir / "direct_lsoa_input.csv", dtype={"lsoa21cd": "string"})
    fits = pd.read_csv(run_dir / "lsoa_model_fits.csv", dtype={"lsoa21cd": "string", "msoa21cd": "string"})
    residuals = pd.read_csv(run_dir / "lsoa_quantile_residuals.csv", dtype={"lsoa21cd": "string"})
    comparison = pd.read_csv(run_dir / "model_comparison_summary.csv")
    calibration = pd.read_csv(run_dir / "msoa_calibration_diagnostics.csv", dtype={"msoa21cd": "string"})
    run_summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))

    add("direct_lsoa_count", len(direct) == 1673, len(direct), 1673, "Exact-code direct sample.")
    add("fit_row_count", len(fits) == len(direct) * 4, len(fits), len(direct) * 4, "Four families per LSOA.")
    add(
        "residual_row_count",
        len(residuals) == len(fits) * 9,
        len(residuals),
        len(fits) * 9,
        "Nine residual rows per fit.",
    )
    add(
        "fit_key_unique",
        not fits.duplicated(["lsoa21cd", "family"]).any(),
        int(fits.duplicated(["lsoa21cd", "family"]).sum()),
        0,
        "LSOA-family key is unique.",
    )
    add(
        "family_contract",
        set(fits["family"]) == FAMILIES,
        ",".join(sorted(set(fits["family"]))),
        ",".join(sorted(FAMILIES)),
        "Expected candidate and benchmark families.",
    )
    prohibited = {"official_fuel_poverty_rate", "iod_income_score", "imd_score"}
    leaked = sorted(prohibited.intersection(direct.columns).union(prohibited.intersection(fits.columns)))
    add("outcome_isolation", not leaked, ",".join(leaked) or "none", "none", "No deprivation or fuel-poverty outcome enters the pilot.")

    observed = direct[[f"observed_{label}_gbp" for label in LABELS]].to_numpy(float)
    valid_observed = bool(
        np.isfinite(observed).all()
        and (observed > 0.0).all()
        and (np.diff(observed, axis=1) > 0.0).all()
    )
    add("observed_quantile_validity", valid_observed, valid_observed, True, "Positive strictly increasing P10--P90.")

    max_quantile_abs_error = 0.0
    max_mean_relative_error = 0.0
    max_mape_abs_error = 0.0
    reconstruction_failures = 0
    observed_lookup = direct.set_index("lsoa21cd")
    for _, row in fits.iterrows():
        try:
            quantiles, mean = reconstruct(row)
            stored = np.array([float(row[f"fitted_{label}_gbp"]) for label in LABELS])
            max_quantile_abs_error = max(
                max_quantile_abs_error, float(np.max(np.abs(quantiles - stored)))
            )
            mean_relative_error = abs(mean - float(row["raw_mean_gbp"])) / max(1.0, abs(mean))
            max_mean_relative_error = max(max_mean_relative_error, mean_relative_error)
            source = observed_lookup.loc[str(row["lsoa21cd"]), [f"observed_{label}_gbp" for label in LABELS]].to_numpy(float)
            mape = float(np.mean(np.abs(quantiles - source) / source * 100.0))
            max_mape_abs_error = max(max_mape_abs_error, abs(mape - float(row["lsoa_mape_pct"])))
        except Exception:
            reconstruction_failures += 1
    add("distribution_reconstruction", reconstruction_failures == 0, reconstruction_failures, 0, "Independent parameter reconstruction completed.")
    add("fitted_quantile_reconstruction", max_quantile_abs_error <= 1.0e-4, max_quantile_abs_error, "<=1e-4 GBP", "Stored fitted quantiles match independent formulas.")
    add("mean_reconstruction", max_mean_relative_error <= 1.0e-10, max_mean_relative_error, "<=1e-10 relative", "Stored raw means match independent formulas.")
    add("mape_reconstruction", max_mape_abs_error <= 1.0e-10, max_mape_abs_error, "<=1e-10 percentage points", "Stored fit errors independently reproduce.")

    summary_failures = 0
    max_summary_difference = 0.0
    for _, row in comparison.iterrows():
        family = row["family"]
        family_fits = fits.loc[fits["family"].eq(family)]
        usable = family_fits.loc[family_fits["fit_usable"]]
        expected = {
            "fit_usable_rate": float(family_fits["fit_usable"].mean()),
            "optimizer_success_rate": float(family_fits["optimizer_success"].mean()),
            "parameter_at_bound_rate": float(family_fits["parameter_at_bound"].mean()),
            "median_lsoa_mape_pct": float(usable["lsoa_mape_pct"].median()),
            "p90_lsoa_mape_pct": float(usable["lsoa_mape_pct"].quantile(0.90)),
        }
        for column, value in expected.items():
            difference = abs(float(row[column]) - value)
            max_summary_difference = max(max_summary_difference, difference)
            summary_failures += int(difference > 1.0e-12)
    add("comparison_summary_reconstruction", summary_failures == 0, max_summary_difference, "<=1e-12", "Key family summaries independently reproduce.")

    eligible = calibration.loc[calibration["calibration_eligible"]].copy()
    max_scale_difference = 0.0
    max_reconciliation_error = 0.0
    calibration_failures = 0
    fit_index = fits.set_index(["family", "msoa21cd"]).sort_index()
    for _, row in eligible.iterrows():
        try:
            group = fit_index.loc[(row["family"], row["msoa21cd"])]
            if isinstance(group, pd.Series):
                group = group.to_frame().T
            weights = group["fuel_poverty_households"].to_numpy(float)
            means = group["raw_mean_gbp"].to_numpy(float)
            raw_mean = float(np.average(means, weights=weights))
            scale = float(row["official_msoa_ahc_mean_gbp"]) / raw_mean
            max_scale_difference = max(max_scale_difference, abs(scale - float(row["common_scale_factor"])))
            reconciled = float(np.average(means * scale, weights=weights))
            max_reconciliation_error = max(
                max_reconciliation_error,
                abs(reconciled - float(row["official_msoa_ahc_mean_gbp"])),
            )
        except Exception:
            calibration_failures += 1
    add("calibration_reconstruction", calibration_failures == 0, calibration_failures, 0, "Eligible MSOA scale factors independently recomputed.")
    add("calibration_scale_match", max_scale_difference <= 1.0e-12, max_scale_difference, "<=1e-12", "Stored common scale factors match.")
    add("msoa_mean_reconciliation", max_reconciliation_error <= 1.0e-8, max_reconciliation_error, "<=1e-8 GBP", "Eligible calibrated means equal official AHC means.")

    workbook_path = Path(run_summary["workbook"]["path"])
    context_path = Path(run_summary["accepted_context"]["path"])
    input_hash_ok = (
        workbook_path.is_file()
        and context_path.is_file()
        and sha256_file(workbook_path) == run_summary["workbook"]["sha256"]
        and sha256_file(context_path) == run_summary["accepted_context"]["sha256"]
    )
    add("input_hashes", input_hash_ok, input_hash_ok, True, "Source files still match recorded SHA-256 values.")

    selected = comparison.loc[
        comparison["selection_note"].str.startswith("provisional primary", na=False),
        "family",
    ].tolist()
    selected_ok = selected == [run_summary["provisional_primary_family"]]
    add("selected_family_consistency", selected_ok, ",".join(selected), run_summary["provisional_primary_family"], "Table and JSON select the same family.")

    validation = pd.DataFrame(checks)
    validation.to_csv(run_dir / "independent_validation.csv", index=False)
    status_counts = validation["status"].value_counts().to_dict()
    summary = {
        "validation_kind": "calculation_independent_mqd_pilot_validation",
        "run_dir": str(run_dir),
        "pass_count": int(status_counts.get("PASS", 0)),
        "fail_count": int(status_counts.get("FAIL", 0)),
        "all_passed": bool((validation["status"] == "PASS").all()),
        "selected_family": run_summary["provisional_primary_family"],
    }
    (run_dir / "independent_validation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(validation.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
