"""Calculation-independent validation of the full-coverage MQD income run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


PROBABILITIES = np.arange(0.1, 1.0, 0.1)
LABELS = tuple(f"p{int(probability * 100):02d}" for probability in PROBABILITIES)


def dagum_quantile(probability: float, a: float, b: float, p: float) -> float:
    z = math.exp(math.log(probability) / p)
    return math.exp(math.log(b) + (math.log(z) - math.log1p(-z)) / a)


def dagum_cdf(value: float, a: float, b: float, p: float) -> float:
    if value <= 0:
        return 0.0
    log_ratio = a * (math.log(value) - math.log(b))
    if log_ratio >= 0:
        z = 1.0 / (1.0 + math.exp(-log_ratio))
    else:
        ratio = math.exp(log_ratio)
        z = ratio / (1.0 + ratio)
    return z**p


def add_check(
    rows: list[dict[str, object]], name: str, condition: bool, detail: str
) -> None:
    rows.append(
        {"check": name, "status": "PASS" if bool(condition) else "FAIL", "detail": detail}
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run = args.run.resolve()
    fits = pd.read_csv(run / "lsoa11_mqd_dagum_fits.csv", dtype={"source_lsoa11cd": "string"})
    residuals = pd.read_csv(run / "lsoa11_quantile_residuals.csv", dtype={"source_lsoa11cd": "string"})
    targets = pd.read_csv(run / "lsoa21_income_distributions.csv", dtype={"lsoa21cd": "string", "msoa21cd": "string"})
    components = pd.read_csv(run / "lsoa21_distribution_components.csv", dtype={"lsoa21cd": "string", "source_lsoa11cd": "string", "msoa21cd": "string"})
    calibration = pd.read_csv(run / "msoa_common_mean_calibration.csv", dtype={"msoa21cd": "string"})
    crosswalk = pd.read_csv(run / "ons_crosswalk_six_area_subset.csv", dtype="string")
    context = pd.read_csv(args.context, dtype={"lsoa21cd": "string", "msoa21cd": "string"})
    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    add_check(checks, "target_row_count", len(targets) == 1781, f"rows={len(targets)}")
    add_check(checks, "target_code_unique", targets["lsoa21cd"].is_unique, "LSOA21 codes unique")
    add_check(
        checks,
        "target_context_coverage",
        set(targets["lsoa21cd"]) == set(context["lsoa21cd"]),
        f"target={targets['lsoa21cd'].nunique()}, context={context['lsoa21cd'].nunique()}",
    )
    add_check(checks, "msoa_count", targets["msoa21cd"].nunique() == 362, f"count={targets['msoa21cd'].nunique()}")
    add_check(checks, "lad_count", targets["ladcd"].nunique() == 6, f"count={targets['ladcd'].nunique()}")
    add_check(checks, "source_fit_row_count", len(fits) == 1744, f"rows={len(fits)}")
    add_check(checks, "source_fit_code_unique", fits["source_lsoa11cd"].is_unique, "LSOA11 codes unique")
    add_check(checks, "all_fits_usable", fits["fit_usable"].astype(bool).all(), f"usable={int(fits['fit_usable'].sum())}")
    add_check(checks, "finite_variance", (fits["param_a"] >= 2.01 - 1.0e-10).all(), f"min_a={fits['param_a'].min():.12g}")
    add_check(checks, "no_nuisance_bounds", not fits["nuisance_parameter_bound"].astype(bool).any(), f"count={int(fits['nuisance_parameter_bound'].sum())}")

    computed_log_mean = (
        np.log(fits["param_b_gbp"].to_numpy(float))
        + gammaln(fits["param_p"].to_numpy(float) + 1.0 / fits["param_a"].to_numpy(float))
        + gammaln(1.0 - 1.0 / fits["param_a"].to_numpy(float))
        - gammaln(fits["param_p"].to_numpy(float))
    )
    computed_mean = np.exp(computed_log_mean)
    mean_error = np.max(np.abs(computed_mean - fits["raw_mean_gbp"].to_numpy(float)))
    add_check(checks, "source_mean_formula", mean_error < 1.0e-7, f"max_abs_error={mean_error:.3e}")

    max_quantile_relative_error = 0.0
    for probability, label in zip(PROBABILITIES, LABELS):
        computed = np.array(
            [
                dagum_quantile(probability, float(a), float(b), float(p))
                for a, b, p in zip(fits["param_a"], fits["param_b_gbp"], fits["param_p"])
            ]
        )
        stored = fits[f"fitted_{label}_gbp"].to_numpy(float)
        max_quantile_relative_error = max(
            max_quantile_relative_error,
            float(np.max(np.abs(computed - stored) / stored)),
        )
    add_check(
        checks,
        "source_quantile_formula",
        max_quantile_relative_error < 1.0e-11,
        f"max_relative_error={max_quantile_relative_error:.3e}",
    )

    expected_residual_rows = len(fits) * len(PROBABILITIES)
    residual_identity_error = float(
        np.max(
            np.abs(
                residuals["residual_gbp"].to_numpy(float)
                - (
                    residuals["fitted_gbp"].to_numpy(float)
                    - residuals["observed_gbp"].to_numpy(float)
                )
            )
        )
    )
    add_check(checks, "residual_row_count", len(residuals) == expected_residual_rows, f"rows={len(residuals)}")
    add_check(checks, "residual_identity", residual_identity_error < 1.0e-9, f"max_abs_error={residual_identity_error:.3e}")

    mapping_counts = targets["mapping_method"].value_counts().to_dict()
    expected_mapping = {
        "direct_unchanged": 1673,
        "split_parent_inherited": 96,
        "merge_household_weighted_mixture": 12,
    }
    add_check(checks, "mapping_counts", mapping_counts == expected_mapping, str(mapping_counts))
    add_check(checks, "crosswalk_row_count", len(crosswalk) == 1793, f"rows={len(crosswalk)}")
    add_check(checks, "no_irregular_crosswalk", not crosswalk["change_indicator"].eq("X").any(), str(crosswalk["change_indicator"].value_counts().to_dict()))
    component_weight_error = float(
        (components.groupby("lsoa21cd")["component_weight"].sum() - 1.0).abs().max()
    )
    add_check(checks, "component_weights_sum_one", component_weight_error < 1.0e-12, f"max_abs_error={component_weight_error:.3e}")

    merge_components = components.loc[components["change_indicator"].eq("M")].copy()
    merge_components["independent_raw_weight"] = (
        merge_components["census2011_households"]
        * merge_components["abis_income_coverage_pct"]
        / 100.0
    )
    merge_components["independent_component_weight"] = merge_components[
        "independent_raw_weight"
    ] / merge_components.groupby("lsoa21cd")["independent_raw_weight"].transform("sum")
    merge_weight_error = float(
        np.max(
            np.abs(
                merge_components["independent_component_weight"]
                - merge_components["component_weight"]
            )
        )
    )
    add_check(checks, "merge_weight_formula", merge_weight_error < 1.0e-12, f"max_abs_error={merge_weight_error:.3e}")

    source_counts = components.groupby("lsoa21cd")["source_lsoa11cd"].nunique()
    target_methods = targets.set_index("lsoa21cd")["mapping_method"]
    source_structure_ok = bool(
        source_counts[target_methods.eq("direct_unchanged")].eq(1).all()
        and source_counts[target_methods.eq("split_parent_inherited")].eq(1).all()
        and source_counts[target_methods.eq("merge_household_weighted_mixture")].eq(2).all()
    )
    add_check(checks, "source_target_structure", source_structure_ok, str(source_counts.value_counts().to_dict()))

    target_index = targets.set_index("lsoa21cd")
    target_mean_errors: list[float] = []
    mixture_cdf_errors: list[float] = []
    single_quantile_errors: list[float] = []
    for lsoa21cd, group in components.groupby("lsoa21cd", sort=False):
        target = target_index.loc[lsoa21cd]
        independent_mean = float(np.average(group["raw_mean_gbp"], weights=group["component_weight"]))
        target_mean_errors.append(abs(independent_mean - float(target["raw_mean_gbp"])))
        for probability, label in zip(PROBABILITIES, LABELS):
            stored_quantile = float(target[f"raw_{label}_gbp"])
            if len(group) == 1:
                component = group.iloc[0]
                expected_quantile = dagum_quantile(
                    probability,
                    float(component["param_a"]),
                    float(component["param_b_gbp"]),
                    float(component["param_p"]),
                )
                single_quantile_errors.append(abs(expected_quantile - stored_quantile))
            else:
                cdf = sum(
                    float(component.component_weight)
                    * dagum_cdf(
                        stored_quantile,
                        float(component.param_a),
                        float(component.param_b_gbp),
                        float(component.param_p),
                    )
                    for component in group.itertuples(index=False)
                )
                mixture_cdf_errors.append(abs(cdf - probability))
    add_check(checks, "target_mixture_mean", max(target_mean_errors) < 1.0e-8, f"max_abs_error={max(target_mean_errors):.3e}")
    add_check(checks, "single_target_quantiles", max(single_quantile_errors) < 1.0e-7, f"max_abs_error={max(single_quantile_errors):.3e}")
    add_check(checks, "mixture_target_quantile_cdf", max(mixture_cdf_errors) < 1.0e-10, f"max_probability_error={max(mixture_cdf_errors):.3e}")

    scale_quantile_errors: list[float] = []
    for label in LABELS:
        expected_quantile = (
            targets[f"raw_{label}_gbp"] * targets["common_scale_factor"]
        )
        scale_quantile_errors.extend(
            np.abs(expected_quantile - targets[f"calibrated_{label}_gbp"]).tolist()
        )
    scale_mean_error = float(
        np.max(
            np.abs(
                targets["raw_mean_gbp"] * targets["common_scale_factor"]
                - targets["calibrated_mean_gbp"]
            )
        )
    )
    add_check(checks, "target_quantile_scale_identity", max(scale_quantile_errors) < 1.0e-8, f"max_abs_error={max(scale_quantile_errors):.3e}")
    add_check(checks, "target_mean_scale_identity", scale_mean_error < 1.0e-8, f"max_abs_error={scale_mean_error:.3e}")

    component_b_error = float(
        np.max(
            np.abs(
                components["param_b_gbp"] * components["common_scale_factor"]
                - components["calibrated_param_b_gbp"]
            )
        )
    )
    component_mean_error = float(
        np.max(
            np.abs(
                components["raw_mean_gbp"] * components["common_scale_factor"]
                - components["calibrated_component_mean_gbp"]
            )
        )
    )
    add_check(checks, "component_scale_parameter", component_b_error < 1.0e-8, f"max_abs_error={component_b_error:.3e}")
    add_check(checks, "component_mean_scale", component_mean_error < 1.0e-8, f"max_abs_error={component_mean_error:.3e}")

    calibration_index = calibration.set_index("msoa21cd")
    raw_mean_errors: list[float] = []
    scale_errors: list[float] = []
    reconciled_errors: list[float] = []
    one_scale_ok = True
    for msoa21cd, group in targets.groupby("msoa21cd"):
        row = calibration_index.loc[msoa21cd]
        raw_weighted_mean = float(
            np.average(group["raw_mean_gbp"], weights=group["household_weight"])
        )
        official_mean = float(row["official_fye2023_msoa_ahc_mean_gbp"])
        independent_scale = official_mean / raw_weighted_mean
        calibrated_weighted_mean = float(
            np.average(
                group["calibrated_mean_gbp"], weights=group["household_weight"]
            )
        )
        raw_mean_errors.append(
            abs(raw_weighted_mean - float(row["raw_household_weighted_mean_gbp"]))
        )
        scale_errors.append(abs(independent_scale - float(row["common_scale_factor"])))
        reconciled_errors.append(abs(calibrated_weighted_mean - official_mean))
        one_scale_ok = one_scale_ok and group["common_scale_factor"].nunique() == 1
    add_check(checks, "one_scale_per_msoa", one_scale_ok, "all target rows share one MSOA factor")
    add_check(checks, "raw_msoa_weighted_mean", max(raw_mean_errors) < 1.0e-8, f"max_abs_error={max(raw_mean_errors):.3e}")
    add_check(checks, "msoa_scale_formula", max(scale_errors) < 1.0e-12, f"max_abs_error={max(scale_errors):.3e}")
    add_check(checks, "msoa_mean_reconciliation", max(reconciled_errors) < 1.0e-8, f"max_abs_error={max(reconciled_errors):.3e}")

    context_weights = context.loc[:, ["lsoa21cd", "fuel_poverty_households"]].copy()
    joined_weights = targets.loc[:, ["lsoa21cd", "household_weight"]].merge(
        context_weights, on="lsoa21cd", how="outer", validate="one_to_one"
    )
    household_weight_error = float(
        np.max(
            np.abs(
                joined_weights["household_weight"]
                - joined_weights["fuel_poverty_households"]
            )
        )
    )
    add_check(checks, "official_household_weight_join", household_weight_error < 1.0e-12, f"max_abs_error={household_weight_error:.3e}")
    add_check(
        checks,
        "fit_input_isolation",
        not any(
            "iod" in column.lower()
            or "fuel_poverty_rate" in column.lower()
            or "income_score" in column.lower()
            for column in fits.columns
        ),
        "no IoD score or fuel-poverty rate in fitted-source artifact",
    )
    calibrated_quantiles = targets.loc[
        :, [f"calibrated_{label}_gbp" for label in LABELS]
    ].to_numpy(float)
    add_check(
        checks,
        "calibrated_quantiles_positive_monotone",
        bool(
            np.isfinite(calibrated_quantiles).all()
            and (calibrated_quantiles > 0.0).all()
            and (np.diff(calibrated_quantiles, axis=1) > 0.0).all()
        ),
        f"rows={len(targets)}",
    )
    add_check(
        checks,
        "run_summary_contract",
        bool(
            summary["target_lsoa21_count"] == len(targets)
            and summary["source_lsoa11_fit_count"] == len(fits)
            and summary["msoa_count"] == len(calibration)
            and summary["canonical_outputs_modified"] is False
        ),
        "summary counts and isolation flag agree with artifacts",
    )

    validation = pd.DataFrame(checks)
    pass_count = int(validation["status"].eq("PASS").sum())
    fail_count = int(validation["status"].eq("FAIL").sum())
    validation.to_csv(run / "independent_validation.csv", index=False)
    validation_summary = {
        "validator": "calculation_independent_full_coverage_income",
        "pass_count": pass_count,
        "fail_count": fail_count,
        "status": "PASS" if fail_count == 0 else "FAIL",
    }
    (run / "independent_validation_summary.json").write_text(
        json.dumps(validation_summary, indent=2), encoding="utf-8"
    )
    print(validation.to_string(index=False))
    print(json.dumps(validation_summary, indent=2))
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
