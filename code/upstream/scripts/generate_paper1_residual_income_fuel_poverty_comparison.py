"""Build the residual-income/fuel-poverty comparison and publish SI assets.

For property i in LSOA l, the diagnostic is

    I(EPC_i in D--G) * Pr(Y_l - C_i < 18,015),

where Y_l follows the accepted central Dagum income distribution and C_i is
the SAP-reference structural required-cost index. A--C properties contribute
zero while remaining in the coverage denominator. The LSOA statistic is the
unweighted mean across coverage properties. It is compared descriptively
with the official 2024 LSOA fuel-poverty rate; it is not a recreation of the
official LILEE indicator.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr, spearmanr, t as student_t
import statsmodels.api as sm

from income_distribution_mqd import component_arrays, mixture_cdf


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WRITING_ROOT = ANALYSIS_ROOT.parent / "Household Fuel Price Risk Paper"
OUTPUT_ROOT = (
    ANALYSIS_ROOT
    / "outputs"
    / "six_area_residual_income_fuel_poverty_comparison_v2"
)
INCOME_ROOT = ANALYSIS_ROOT / "outputs" / "six_area_income_context_v2"
RISK_ROOT = ANALYSIS_ROOT / "outputs" / "six_area_income_linked_risk_v2"

EPC_RUN = ANALYSIS_ROOT / "outputs" / "epc_data_foundation_v1" / "run_20260717_03"
RESIDUAL_INCOME_LINE_GBP = 18_015.0
LOW_EFFICIENCY_BANDS = {"D", "E", "F", "G"}
FIGURE_SIZE_INCHES = (7.20, 3.55)
EXPECTED_PROPERTY_COUNT = 1_033_255
EXPECTED_LSOA_COUNT = 1_781
EXPECTED_MSOA_COUNT = 362

LAD_ORDER = [
    "Bristol, City of",
    "Manchester",
    "Liverpool",
    "Birmingham",
    "Solihull",
    "Westminster",
]
LAD_SHORT = {"Bristol, City of": "Bristol"}
LAD_COLOURS = {
    "Bristol, City of": "#0072B2",
    "Manchester": "#D55E00",
    "Liverpool": "#009E73",
    "Birmingham": "#CC79A7",
    "Solihull": "#E69F00",
    "Westminster": "#6A3D9A",
}
LAD_MARKERS = {
    "Bristol, City of": "o",
    "Manchester": "s",
    "Liverpool": "^",
    "Birmingham": "D",
    "Solihull": "P",
    "Westminster": "X",
}

BASELINE_COLUMNS = [
    "property_id",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    "sample_coverage",
    "structural_required_cost_index_s0",
    "structural_cost_basis",
    "income_anchor",
    "income_distribution_family",
    "income_distribution_representation",
    "income_component_count",
    *[
        f"income_component_{slot}_{field}"
        for slot in (1, 2)
        for field in ("weight", "a", "b_gbp", "p")
    ],
]

EPC_COLUMNS = ["property_id", "current_energy_rating", "current_energy_efficiency"]
PROPERTY_COLUMNS = [*BASELINE_COLUMNS, *EPC_COLUMNS[1:]]

CONTEXT_COLUMNS = [
    "lsoa21cd",
    "lsoa21nm",
    "msoa21cd",
    "ladcd",
    "ladnm",
    "coverage_property_count",
    "fuel_poverty_households",
    "fuel_poverty_households_in_fuel_poverty",
    "official_fuel_poverty_rate",
]


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_columns(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def resolve_canonical_run(root: Path) -> tuple[dict, Path, Path]:
    pointer_path = root / "canonical_run.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("qa_status") != "PASS":
        raise RuntimeError(f"canonical pointer is not PASS: {pointer_path}")
    run_dir = root / str(pointer["relative_path"])
    manifest_candidates = (
        run_dir / "qa" / "run_manifest.json",
        run_dir / "manifest" / "run_manifest.json",
    )
    manifest_path = next(
        (candidate for candidate in manifest_candidates if candidate.exists()), None
    )
    if manifest_path is None:
        raise RuntimeError(
            "canonical manifest is missing from both supported locations: "
            + ", ".join(str(candidate) for candidate in manifest_candidates)
        )
    observed = sha256_file(manifest_path)
    if observed != pointer.get("run_manifest_sha256"):
        raise RuntimeError(f"canonical manifest hash differs: {manifest_path}")
    return pointer, run_dir, manifest_path


def low_efficiency_mask(properties: pd.DataFrame) -> np.ndarray:
    """Use observed EPC D--G, with score agreement checked before publication."""
    _require_columns(properties, EPC_COLUMNS[1:], "EPC frame")
    bands = properties["current_energy_rating"].astype(str).str.strip().str.upper()
    if not bands.isin(list("ABCDEFG")).all():
        raise ValueError("EPC bands must be complete and in A--G")
    scores = pd.to_numeric(properties["current_energy_efficiency"], errors="coerce")
    if not np.isfinite(scores).all() or not scores.between(0, 100).all():
        raise ValueError("EPC efficiency scores must be finite and in [0, 100]")
    mask = bands.isin(LOW_EFFICIENCY_BANDS).to_numpy()
    if not np.array_equal(mask, scores.lt(69).to_numpy()):
        raise ValueError("EPC D--G gate disagrees with the below-69 score gate")
    return mask


def calculate_property_shortfall_probability(
    properties: pd.DataFrame,
    *,
    residual_line_gbp: float = RESIDUAL_INCOME_LINE_GBP,
) -> np.ndarray:
    """Evaluate I(EPC D--G) F_l(residual line + cost) for every property."""
    _require_columns(properties, PROPERTY_COLUMNS, "property frame")
    line = float(residual_line_gbp)
    if not np.isfinite(line) or line <= 0:
        raise ValueError("residual income line must be positive and finite")
    if set(properties["income_anchor"].dropna().astype(str)) != {"msoa_mean"}:
        raise ValueError("comparison requires the accepted central msoa_mean anchor")
    if set(properties["income_distribution_family"].dropna().astype(str)) != {
        "dagum"
    }:
        raise ValueError("comparison requires the accepted Dagum income family")
    cost = pd.to_numeric(
        properties["structural_required_cost_index_s0"], errors="coerce"
    ).to_numpy(float)
    if np.any(~np.isfinite(cost)) or np.any(cost < 0):
        raise ValueError("structural required cost must be finite and non-negative")
    weights, a, b, p = component_arrays(properties)
    probability = np.asarray(mixture_cdf(line + cost, weights, a, b, p), dtype=float)
    probability *= low_efficiency_mask(properties)
    if np.any(~np.isfinite(probability)) or np.any(
        (probability < 0) | (probability > 1)
    ):
        raise ValueError("residual-income shortfall probability is outside [0, 1]")
    return probability


def calculate_property_shortfall_probability_independent(
    properties: pd.DataFrame,
    *,
    residual_line_gbp: float = RESIDUAL_INCOME_LINE_GBP,
) -> np.ndarray:
    """Independently evaluate the one- or two-component Dagum mixture."""
    line = float(residual_line_gbp)
    cost = pd.to_numeric(
        properties["structural_required_cost_index_s0"], errors="coerce"
    ).to_numpy(float)
    threshold = line + cost
    result = np.zeros(len(properties), dtype=float)
    total_weight = np.zeros(len(properties), dtype=float)
    for slot in (1, 2):
        weight = pd.to_numeric(
            properties[f"income_component_{slot}_weight"], errors="coerce"
        ).to_numpy(float)
        a = pd.to_numeric(
            properties[f"income_component_{slot}_a"], errors="coerce"
        ).to_numpy(float)
        b = pd.to_numeric(
            properties[f"income_component_{slot}_b_gbp"], errors="coerce"
        ).to_numpy(float)
        p = pd.to_numeric(
            properties[f"income_component_{slot}_p"], errors="coerce"
        ).to_numpy(float)
        active = np.isfinite(weight) & (weight > 0)
        if np.any(active):
            if np.any(~np.isfinite(a[active])) or np.any(a[active] <= 0):
                raise ValueError("active Dagum a must be positive and finite")
            if np.any(~np.isfinite(b[active])) or np.any(b[active] <= 0):
                raise ValueError("active Dagum b must be positive and finite")
            if np.any(~np.isfinite(p[active])) or np.any(p[active] <= 0):
                raise ValueError("active Dagum p must be positive and finite")
            log_power = -a[active] * (
                np.log(threshold[active]) - np.log(b[active])
            )
            powered = np.exp(np.clip(log_power, -745.0, 709.0))
            component_cdf = np.exp(-p[active] * np.log1p(powered))
            result[active] += weight[active] * component_cdf
            total_weight[active] += weight[active]
    if np.any(~np.isclose(total_weight, 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("active Dagum component weights must sum to one")
    score_gate = properties["current_energy_efficiency"].to_numpy(float) < 69
    return np.clip(result, 0.0, 1.0) * score_gate


def aggregate_lsoa_comparison(
    properties: pd.DataFrame,
    context: pd.DataFrame,
    probability: np.ndarray,
) -> pd.DataFrame:
    """Average property probabilities within LSOA and attach official context."""
    _require_columns(context, CONTEXT_COLUMNS, "LSOA context")
    if len(probability) != len(properties):
        raise ValueError("probability vector length differs from property rows")
    working = properties.loc[
        :, ["property_id", "lsoa21cd", "msoa21cd", "ladcd", "ladnm",
            "structural_required_cost_index_s0"]
    ].copy()
    working["property_residual_income_shortfall_probability"] = probability
    working["epc_dg_property"] = low_efficiency_mask(properties).astype(int)
    grouped = (
        working.groupby(
            ["lsoa21cd", "msoa21cd", "ladcd", "ladnm"],
            as_index=False,
            observed=True,
        )
        .agg(
            analytical_property_count=("property_id", "size"),
            epc_dg_property_count=("epc_dg_property", "sum"),
            mean_structural_required_cost_index_gbp=(
                "structural_required_cost_index_s0",
                "mean",
            ),
            median_structural_required_cost_index_gbp=(
                "structural_required_cost_index_s0",
                "median",
            ),
            mean_residual_income_shortfall_probability=(
                "property_residual_income_shortfall_probability",
                "mean",
            ),
            sd_property_shortfall_probability=(
                "property_residual_income_shortfall_probability",
                lambda values: float(np.std(values.to_numpy(float), ddof=0)),
            ),
        )
    )
    selected_context = context.loc[:, CONTEXT_COLUMNS].copy()
    if selected_context["lsoa21cd"].isna().any() or not selected_context[
        "lsoa21cd"
    ].is_unique:
        raise ValueError("LSOA context keys must be complete and unique")
    result = grouped.merge(
        selected_context,
        on=["lsoa21cd", "msoa21cd", "ladcd", "ladnm"],
        how="left",
        validate="one_to_one",
    )
    if result[CONTEXT_COLUMNS].isna().any().any():
        raise ValueError("one or more modelled LSOAs lack official context")
    result["official_fuel_poverty_percent"] = (
        100.0 * result["official_fuel_poverty_rate"]
    )
    result["mean_residual_income_shortfall_percent"] = (
        100.0 * result["mean_residual_income_shortfall_probability"]
    )
    result["modelled_minus_official_percentage_points"] = (
        result["mean_residual_income_shortfall_percent"]
        - result["official_fuel_poverty_percent"]
    )
    result["residual_income_line_gbp"] = RESIDUAL_INCOME_LINE_GBP
    result["low_efficiency_gate"] = "EPC_D_G"
    result["reference_threshold_year"] = 2024
    result["epc_dg_property_share"] = (
        result["epc_dg_property_count"] / result["analytical_property_count"]
    )
    order = {name: index for index, name in enumerate(LAD_ORDER)}
    result["_lad_order"] = result["ladnm"].map(order)
    if result["_lad_order"].isna().any():
        raise ValueError("unexpected LAD in LSOA comparison")
    return (
        result.sort_values(["_lad_order", "lsoa21cd"])
        .drop(columns="_lad_order")
        .reset_index(drop=True)
    )


def _fit_linear_model(
    frame: pd.DataFrame,
    *,
    weight_col: str | None = None,
    lad_fixed_effects: bool = False,
) -> tuple[object, object, pd.DataFrame, int]:
    x = pd.DataFrame(
        {
            "official_fuel_poverty_rate": pd.to_numeric(
                frame["official_fuel_poverty_rate"], errors="raise"
            )
        },
        index=frame.index,
    )
    if lad_fixed_effects:
        dummies = pd.get_dummies(
            frame["ladcd"].astype(str), prefix="lad", drop_first=True, dtype=float
        )
        dummies.index = frame.index
        x = pd.concat([x, dummies], axis=1)
    design = sm.add_constant(x, has_constant="add")
    y = pd.to_numeric(
        frame["mean_residual_income_shortfall_probability"], errors="raise"
    )
    if weight_col is None:
        fitted = sm.OLS(y, design).fit()
    else:
        weights = pd.to_numeric(frame[weight_col], errors="raise")
        if (weights <= 0).any() or (~np.isfinite(weights)).any():
            raise ValueError(f"regression weights must be positive: {weight_col}")
        fitted = sm.WLS(y, design, weights=weights).fit()
    groups = frame["msoa21cd"].astype(str)
    cluster_count = groups.nunique()
    if cluster_count < 2:
        robust = fitted.get_robustcov_results(cov_type="HC3", use_t=True)
    else:
        robust = fitted.get_robustcov_results(
            cov_type="cluster",
            use_t=True,
            groups=groups,
            use_correction=True,
            df_correction=True,
        )
    slope_index = list(design.columns).index("official_fuel_poverty_rate")
    return fitted, robust, design, slope_index


def _weighted_average(values: np.ndarray, weights: np.ndarray | None) -> float:
    if weights is None:
        return float(np.mean(values))
    return float(np.average(values, weights=weights))


def _model_summary_row(
    frame: pd.DataFrame,
    *,
    model_id: str,
    display_label: str,
    scope_type: str,
    scope_level: str,
    weight_col: str | None = None,
    lad_fixed_effects: bool = False,
) -> dict[str, object]:
    fitted, robust, design, slope_index = _fit_linear_model(
        frame, weight_col=weight_col, lad_fixed_effects=lad_fixed_effects
    )
    interval = np.asarray(robust.conf_int(), dtype=float)[slope_index]
    y = frame["mean_residual_income_shortfall_probability"].to_numpy(float)
    x = frame["official_fuel_poverty_rate"].to_numpy(float)
    weights = (
        None if weight_col is None else frame[weight_col].to_numpy(float)
    )
    residual = y - np.asarray(fitted.fittedvalues, dtype=float)
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    partial_r_squared = np.nan
    if lad_fixed_effects:
        reduced = design.drop(columns="official_fuel_poverty_rate")
        if weight_col is None:
            reduced_fit = sm.OLS(y, reduced).fit()
        else:
            reduced_fit = sm.WLS(y, reduced, weights=weights).fit()
        partial_r_squared = float(
            (reduced_fit.ssr - fitted.ssr) / reduced_fit.ssr
        )
    covariance_type = "MSOA-clustered" if frame["msoa21cd"].nunique() >= 2 else "HC3"
    return {
        "model_id": model_id,
        "display_label": display_label,
        "scope_type": scope_type,
        "scope_level": scope_level,
        "weighting": "equal_LSOA" if weight_col is None else weight_col,
        "lad_fixed_effects": bool(lad_fixed_effects),
        "n_lsoa": int(len(frame)),
        "n_properties": int(frame["analytical_property_count"].sum()),
        "n_lads": int(frame["ladcd"].nunique()),
        "n_msoa_clusters": int(frame["msoa21cd"].nunique()),
        "covariance_type": covariance_type,
        "intercept": float(fitted.params.iloc[0]),
        "slope_official_fuel_poverty": float(np.asarray(robust.params)[slope_index]),
        "slope_standard_error": float(np.asarray(robust.bse)[slope_index]),
        "slope_ci95_low": float(interval[0]),
        "slope_ci95_high": float(interval[1]),
        "slope_p_value": float(np.asarray(robust.pvalues)[slope_index]),
        "r_squared": float(fitted.rsquared),
        "adjusted_r_squared": float(fitted.rsquared_adj),
        "partial_r_squared_official_fuel_poverty": partial_r_squared,
        "pearson_r": float(pearson.statistic),
        "pearson_p_value": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p_value": float(spearman.pvalue),
        "mean_modelled_probability": _weighted_average(y, weights),
        "mean_official_fuel_poverty_rate": _weighted_average(x, weights),
        "mean_modelled_minus_official_percentage_points": 100.0
        * _weighted_average(y - x, weights),
        "rmse_percentage_points": 100.0
        * math.sqrt(_weighted_average(residual**2, weights)),
        "mae_percentage_points": 100.0
        * _weighted_average(np.abs(residual), weights),
    }


def fit_association_models(lsoa: pd.DataFrame) -> pd.DataFrame:
    """Fit primary, weighted, fixed-effect, LAD and leave-one-LAD-out models."""
    rows = [
        _model_summary_row(
            lsoa,
            model_id="pooled_equal_lsoa_ols",
            display_label="Pooled",
            scope_type="pooled",
            scope_level="all_six_lads",
        ),
        _model_summary_row(
            lsoa,
            model_id="pooled_property_count_wls",
            display_label="Property-count WLS",
            scope_type="sensitivity",
            scope_level="all_six_lads",
            weight_col="analytical_property_count",
        ),
        _model_summary_row(
            lsoa,
            model_id="pooled_official_household_count_wls",
            display_label="Official-household WLS",
            scope_type="sensitivity",
            scope_level="all_six_lads",
            weight_col="fuel_poverty_households",
        ),
        _model_summary_row(
            lsoa,
            model_id="pooled_equal_lsoa_lad_fixed_effects",
            display_label="LAD fixed effects",
            scope_type="sensitivity",
            scope_level="all_six_lads",
            lad_fixed_effects=True,
        ),
    ]
    for lad in LAD_ORDER:
        subset = lsoa.loc[lsoa["ladnm"].eq(lad)].copy()
        rows.append(
            _model_summary_row(
                subset,
                model_id="lad_equal_lsoa_ols_" + re.sub(
                    r"[^a-z0-9]+", "_", LAD_SHORT.get(lad, lad).lower()
                ).strip("_"),
                display_label=LAD_SHORT.get(lad, lad),
                scope_type="lad",
                scope_level=lad,
            )
        )
    for lad in LAD_ORDER:
        subset = lsoa.loc[~lsoa["ladnm"].eq(lad)].copy()
        row = _model_summary_row(
            subset,
            model_id="leave_one_lad_out_" + re.sub(
                r"[^a-z0-9]+", "_", LAD_SHORT.get(lad, lad).lower()
            ).strip("_"),
            display_label="Without " + LAD_SHORT.get(lad, lad),
            scope_type="leave_one_lad_out",
            scope_level=lad,
        )
        row["excluded_lad"] = lad
        rows.append(row)
    result = pd.DataFrame(rows)
    result["excluded_lad"] = result["excluded_lad"].fillna("")
    primary = result.loc[result["model_id"].eq("pooled_equal_lsoa_ols")].iloc[0]
    result["delta_pearson_r_from_all_six"] = result["pearson_r"] - primary["pearson_r"]
    result["delta_r_squared_from_all_six"] = result["r_squared"] - primary["r_squared"]
    return result


def _qa_row(check_id: str, passed: bool, observed: object, expected: object) -> dict:
    return {
        "check_id": check_id,
        "status": "PASS" if bool(passed) else "FAIL",
        "observed": observed,
        "expected": expected,
    }


def validate_analysis(
    properties: pd.DataFrame,
    context: pd.DataFrame,
    probability: np.ndarray,
    independent_probability: np.ndarray,
    lsoa: pd.DataFrame,
    models: pd.DataFrame,
    income_pointer: dict,
    risk_pointer: dict,
) -> pd.DataFrame:
    official_reconstruction = (
        lsoa["fuel_poverty_households_in_fuel_poverty"]
        / lsoa["fuel_poverty_households"]
    )
    primary = models.loc[models["model_id"].eq("pooled_equal_lsoa_ols")].iloc[0]
    max_independent_difference = float(
        np.max(np.abs(probability - independent_probability))
    )
    unsafe_tokens = (
        "property_id",
        "address",
        "postcode",
        "uprn",
        "certificate",
        "latitude",
        "longitude",
    )
    public_columns = [column.lower() for column in lsoa.columns]
    privacy_violations = sorted(
        column
        for column in public_columns
        if any(token in column for token in unsafe_tokens)
    )
    checks = [
        _qa_row("income_pointer_pass", income_pointer.get("qa_status") == "PASS", income_pointer.get("qa_status"), "PASS"),
        _qa_row("risk_pointer_pass", risk_pointer.get("qa_status") == "PASS", risk_pointer.get("qa_status"), "PASS"),
        _qa_row("property_count", len(properties) == EXPECTED_PROPERTY_COUNT, len(properties), EXPECTED_PROPERTY_COUNT),
        _qa_row("property_ids_unique", properties["property_id"].notna().all() and properties["property_id"].is_unique, int(properties["property_id"].nunique()), EXPECTED_PROPERTY_COUNT),
        _qa_row("coverage_sample_only", bool(properties["sample_coverage"].eq(True).all()), int(properties["sample_coverage"].eq(True).sum()), EXPECTED_PROPERTY_COUNT),
        _qa_row("central_income_anchor_only", set(properties["income_anchor"].astype(str)) == {"msoa_mean"}, sorted(properties["income_anchor"].astype(str).unique().tolist()), ["msoa_mean"]),
        _qa_row("structural_cost_finite_nonnegative", bool(np.isfinite(properties["structural_required_cost_index_s0"]).all() and (properties["structural_required_cost_index_s0"] >= 0).all()), float(properties["structural_required_cost_index_s0"].min()), ">=0 and finite"),
        _qa_row("probability_in_unit_interval", bool(np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()), [float(probability.min()), float(probability.max())], "[0,1]"),
        _qa_row("independent_formula_reconstruction", max_independent_difference <= 1e-12, max_independent_difference, "<=1e-12"),
        _qa_row("lsoa_count", len(lsoa) == EXPECTED_LSOA_COUNT, len(lsoa), EXPECTED_LSOA_COUNT),
        _qa_row("msoa_count", lsoa["msoa21cd"].nunique() == EXPECTED_MSOA_COUNT, int(lsoa["msoa21cd"].nunique()), EXPECTED_MSOA_COUNT),
        _qa_row("lad_count", lsoa["ladcd"].nunique() == 6, int(lsoa["ladcd"].nunique()), 6),
        _qa_row("lsoa_property_counts_sum", int(lsoa["analytical_property_count"].sum()) == EXPECTED_PROPERTY_COUNT, int(lsoa["analytical_property_count"].sum()), EXPECTED_PROPERTY_COUNT),
        _qa_row("lsoa_coverage_counts_match_context", bool((lsoa["analytical_property_count"] == lsoa["coverage_property_count"]).all()), int((lsoa["analytical_property_count"] != lsoa["coverage_property_count"]).sum()), 0),
        _qa_row("official_rate_reconstructs", bool(np.allclose(official_reconstruction, lsoa["official_fuel_poverty_rate"], rtol=0, atol=1e-12)), float(np.max(np.abs(official_reconstruction - lsoa["official_fuel_poverty_rate"]))), "<=1e-12"),
        _qa_row("modelled_lsoa_probability_complete", bool(lsoa["mean_residual_income_shortfall_probability"].notna().all() and lsoa["mean_residual_income_shortfall_probability"].between(0, 1).all()), int(lsoa["mean_residual_income_shortfall_probability"].notna().sum()), EXPECTED_LSOA_COUNT),
        _qa_row("primary_r2_equals_pearson_squared", bool(np.isclose(primary["r_squared"], primary["pearson_r"] ** 2, rtol=0, atol=1e-12)), float(primary["r_squared"] - primary["pearson_r"] ** 2), "0 within 1e-12"),
        _qa_row("association_model_count", len(models) == 16, len(models), 16),
        _qa_row("lad_model_count", int(models["scope_type"].eq("lad").sum()) == 6, int(models["scope_type"].eq("lad").sum()), 6),
        _qa_row("regression_statistics_finite", bool(np.isfinite(models[["slope_official_fuel_poverty", "slope_ci95_low", "slope_ci95_high", "r_squared"]].to_numpy(float)).all()), "finite", "finite"),
        _qa_row("public_lsoa_output_privacy_safe", not privacy_violations, privacy_violations, []),
    ]
    gate = low_efficiency_mask(properties)
    checks.extend([
        _qa_row("threshold_matches_2024", RESIDUAL_INCOME_LINE_GBP == 18015.0, RESIDUAL_INCOME_LINE_GBP, 18015.0),
        _qa_row("epc_bands_complete_score_gate_agrees", len(gate) == len(properties), len(gate), len(properties)),
        _qa_row("epc_a_c_zero_contribution", bool((probability[~gate] == 0).all()), float(np.max(probability[~gate])) if (~gate).any() else 0.0, 0.0),
        _qa_row("epc_d_g_counts_reconcile", int(lsoa["epc_dg_property_count"].sum()) == int(gate.sum()), int(lsoa["epc_dg_property_count"].sum()), int(gate.sum())),
        _qa_row("gated_probability_bounded_by_d_g_share", bool((lsoa["mean_residual_income_shortfall_probability"] <= lsoa["epc_dg_property_share"] + 1e-12).all()), "all LSOAs", "probability <= D--G share"),
    ])
    omitted = models.loc[models["scope_type"].eq("leave_one_lad_out")]
    checks.append(_qa_row("all_six_leave_one_lad_out_cases", set(omitted["excluded_lad"]) == set(LAD_ORDER) and len(omitted) == 6, len(omitted), 6))
    for row in omitted.itertuples(index=False):
        subset = lsoa.loc[~lsoa["ladnm"].eq(row.excluded_lad)]
        x = subset["official_fuel_poverty_rate"].to_numpy(float)
        y = subset["mean_residual_income_shortfall_probability"].to_numpy(float)
        xc, yc = x - x.mean(), y - y.mean()
        independent_r = float(np.dot(xc, yc) / np.sqrt(np.dot(xc, xc) * np.dot(yc, yc)))
        independent_fit = y.mean() + np.dot(xc, yc) / np.dot(xc, xc) * xc
        independent_r2 = 1.0 - float(np.sum((y - independent_fit) ** 2) / np.sum(yc ** 2))
        checks.append(_qa_row(
            row.model_id + "_independent_reconstruction",
            row.n_lsoa == len(subset) and row.n_lads == 5
            and row.n_properties == int(subset["analytical_property_count"].sum())
            and np.isclose(row.pearson_r, independent_r, atol=1e-12, rtol=0)
            and np.isclose(row.r_squared, independent_r2, atol=1e-12, rtol=0),
            [row.n_lsoa, row.n_lads, row.pearson_r, row.r_squared],
            [len(subset), 5, independent_r, independent_r2],
        ))
    qa = pd.DataFrame(checks)
    if not qa["status"].eq("PASS").all():
        raise RuntimeError("analysis QA failed:\n" + qa.loc[qa["status"].eq("FAIL")].to_string(index=False))
    return qa


def _write_analysis_notes(path: Path, lsoa: pd.DataFrame, models: pd.DataFrame) -> None:
    primary = models.loc[models["model_id"].eq("pooled_equal_lsoa_ols")].iloc[0]
    westminster = models.loc[
        models["model_id"].eq("lad_equal_lsoa_ols_westminster")
    ].iloc[0]
    text = f"""# Residual-income and official fuel-poverty comparison

For every coverage property, this diagnostic evaluates
`I(EPC_i in D--G) * F_l(GBP 18,015 + C_i)` using the accepted
central Dagum income distribution and SAP-reference structural required-cost
index. It averages over all coverage properties in each LSOA, including
A--C properties with zero contribution. The GBP 18,015 line matches 2024.

The equal-LSOA pooled association covers {len(lsoa):,} LSOAs.  Pearson r is
{primary['pearson_r']:.6f}, Spearman rho is {primary['spearman_rho']:.6f}, and
OLS R-squared is {primary['r_squared']:.6f}.  The slope is
{primary['slope_official_fuel_poverty']:.6f} (MSOA-clustered 95% CI
{primary['slope_ci95_low']:.6f} to {primary['slope_ci95_high']:.6f}).
Six leave-one-LAD-out fits retain Pearson r between
{models.loc[models.scope_type.eq('leave_one_lad_out'), 'pearson_r'].min():.6f}
and {models.loc[models.scope_type.eq('leave_one_lad_out'), 'pearson_r'].max():.6f},
with R-squared between
{models.loc[models.scope_type.eq('leave_one_lad_out'), 'r_squared'].min():.6f}
and {models.loc[models.scope_type.eq('leave_one_lad_out'), 'r_squared'].max():.6f}.
These are sample-composition checks, not out-of-sample predictions.
Westminster differs from the pooled pattern: its slope is
{westminster['slope_official_fuel_poverty']:.6f} and R-squared is
{westminster['r_squared']:.6f}.

This is a construct comparison, not an official LILEE reconstruction or an
outcome validation. EPC D--G approximates the official FPEER low-efficiency
condition. The income source uses person-weighted equivalised occupied-address
quantiles and an MSOA household-mean anchor; household-specific equivalisation,
composition and occupancy are not reconstructed. The structural cost index is
not a complete 2024 nominal required-energy bill. Income, housing snapshot and
cost references remain distinct from the 2024 comparator year.
"""
    path.write_text(text, encoding="utf-8")


def build_analysis_run(run_id: str) -> Path:
    if not re.fullmatch(r"[0-9]{8}_[0-9]{2}", run_id):
        raise ValueError("run ID must match YYYYMMDD_NN")
    final_dir = OUTPUT_ROOT / f"run_{run_id}"
    if final_dir.exists():
        raise FileExistsError(f"analysis run already exists: {final_dir}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    temporary_dir = OUTPUT_ROOT / f".tmp_run_{run_id}"
    if temporary_dir.exists():
        raise FileExistsError(f"temporary analysis run already exists: {temporary_dir}")
    analytical_dir = temporary_dir / "analytical"
    qa_dir = temporary_dir / "qa"
    notes_dir = temporary_dir / "notes"
    for directory in (analytical_dir, qa_dir, notes_dir):
        directory.mkdir(parents=True, exist_ok=False)

    income_pointer, income_run, income_manifest = resolve_canonical_run(INCOME_ROOT)
    risk_pointer, risk_run, risk_manifest = resolve_canonical_run(RISK_ROOT)
    property_path = risk_run / "analytical" / "property_baseline_burden_metrics.parquet"
    context_path = income_run / "analytical" / "lsoa_income_context.parquet"
    properties = pd.read_parquet(property_path, columns=BASELINE_COLUMNS, use_threads=False)
    epc_path = EPC_RUN / "analytical" / "epc_property_master.parquet"
    epc = pd.read_parquet(epc_path, columns=EPC_COLUMNS, use_threads=False)
    properties = properties.merge(epc, on="property_id", how="left", validate="one_to_one")
    context = pd.read_parquet(context_path, columns=CONTEXT_COLUMNS, use_threads=False)
    probability = calculate_property_shortfall_probability(properties)
    independent_probability = calculate_property_shortfall_probability_independent(properties)
    lsoa = aggregate_lsoa_comparison(properties, context, probability)
    models = fit_association_models(lsoa)
    qa = validate_analysis(
        properties,
        context,
        probability,
        independent_probability,
        lsoa,
        models,
        income_pointer,
        risk_pointer,
    )

    lsoa_csv = analytical_dir / "lsoa_residual_income_fuel_poverty_comparison.csv"
    lsoa_parquet = analytical_dir / "lsoa_residual_income_fuel_poverty_comparison.parquet"
    models_csv = analytical_dir / "association_model_summary.csv"
    qa_csv = qa_dir / "qa_checks.csv"
    notes_path = notes_dir / "interpretation.md"
    lsoa.to_csv(lsoa_csv, index=False, float_format="%.12g")
    lsoa.to_parquet(lsoa_parquet, index=False, compression="zstd")
    models.to_csv(models_csv, index=False, float_format="%.12g")
    qa.to_csv(qa_csv, index=False)
    _write_analysis_notes(notes_path, lsoa, models)

    artifacts = [lsoa_csv, lsoa_parquet, models_csv, qa_csv, notes_path]
    manifest = {
        "run_id": run_id,
        "package": "six_area_residual_income_fuel_poverty_comparison_v2",
        "qa_status": "PASS",
        "formula": "I(EPC_i in D--G) * F_l(18015 + C_i)",
        "low_efficiency_gate": "observed EPC D--G; score below 69 cross-check",
        "reference_threshold_year": 2024,
        "residual_income_line_gbp": RESIDUAL_INCOME_LINE_GBP,
        "property_aggregation": "unweighted mean over coverage properties within LSOA",
        "primary_association": "equal-LSOA OLS with MSOA-clustered 95% confidence intervals",
        "interpretation": "construct comparison, not official LILEE reconstruction or outcome validation",
        "inputs": {
            "epc_foundation": {
                "run_id": EPC_RUN.name.removeprefix("run_"),
                "property_master_path": epc_path.relative_to(ANALYSIS_ROOT).as_posix(),
                "property_master_sha256": sha256_file(epc_path),
            },
            "income_context": {
                "pointer_run_id": income_pointer["run_id"],
                "pointer_manifest_sha256": income_pointer["run_manifest_sha256"],
                "manifest_path": income_manifest.relative_to(ANALYSIS_ROOT).as_posix(),
                "property_context_path": context_path.relative_to(ANALYSIS_ROOT).as_posix(),
                "property_context_sha256": sha256_file(context_path),
            },
            "income_linked_risk": {
                "pointer_run_id": risk_pointer["run_id"],
                "pointer_manifest_sha256": risk_pointer["run_manifest_sha256"],
                "manifest_path": risk_manifest.relative_to(ANALYSIS_ROOT).as_posix(),
                "property_baseline_path": property_path.relative_to(ANALYSIS_ROOT).as_posix(),
                "property_baseline_sha256": sha256_file(property_path),
            },
        },
        "counts": {
            "properties": int(len(properties)),
            "lsoas": int(len(lsoa)),
            "msoas": int(lsoa["msoa21cd"].nunique()),
            "lads": int(lsoa["ladcd"].nunique()),
            "epc_dg_properties": int(lsoa["epc_dg_property_count"].sum()),
            "leave_one_lad_out_cases": 6,
        },
        "qa": {
            "pass": int(qa["status"].eq("PASS").sum()),
            "fail": int(qa["status"].eq("FAIL").sum()),
        },
        "artifacts": {
            path.relative_to(temporary_dir).as_posix(): {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in artifacts
        },
    }
    manifest_path = qa_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_dir, final_dir)
    return final_dir


def verify_analysis_run(run_dir: Path) -> dict:
    manifest_path = run_dir / "qa" / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("qa_status") != "PASS":
        raise RuntimeError("analysis run is not PASS")
    if manifest.get("formula") != "I(EPC_i in D--G) * F_l(18015 + C_i)":
        raise RuntimeError("analysis run does not match the current 2024 EPC-gated specification")
    mismatches = []
    for relative, record in manifest["artifacts"].items():
        path = run_dir / relative
        if not path.exists() or sha256_file(path) != record["sha256"]:
            mismatches.append(relative)
    if mismatches:
        raise RuntimeError(f"analysis artifact hash mismatch: {mismatches}")
    return manifest


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 5.9,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#272727",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _panel_label(ax: mpl.axes.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.035,
        label,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        va="bottom",
    )


def _clean_axis(ax: mpl.axes.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#D9D9D9", linewidth=0.45, alpha=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.4, width=0.55)


def _primary_prediction_band(
    lsoa: pd.DataFrame, x_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, robust, _, _ = _fit_linear_model(lsoa)
    design = np.column_stack([np.ones(len(x_grid)), x_grid])
    params = np.asarray(robust.params, dtype=float)
    covariance = np.asarray(robust.cov_params(), dtype=float)
    prediction = design @ params
    variance = np.einsum("ij,jk,ik->i", design, covariance, design)
    se = np.sqrt(np.maximum(variance, 0.0))
    critical = float(student_t.ppf(0.975, lsoa["msoa21cd"].nunique() - 1))
    return prediction, prediction - critical * se, prediction + critical * se


def make_figure(
    lsoa: pd.DataFrame,
    models: pd.DataFrame,
    figure_dir: Path,
) -> list[Path]:
    """Pair the all-LSOA association with six symmetric area-omission checks."""
    configure_style()
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=FIGURE_SIZE_INCHES)
    ax_a = fig.add_axes([0.09, 0.22, 0.405, 0.68])
    ax_r = fig.add_axes([0.665, 0.285, 0.110, 0.525])
    ax_r2 = fig.add_axes([0.855, 0.285, 0.115, 0.525], sharey=ax_r)

    for lad in LAD_ORDER:
        subset = lsoa.loc[lsoa["ladnm"].eq(lad)]
        ax_a.scatter(
            subset["official_fuel_poverty_rate"],
            subset["mean_residual_income_shortfall_probability"],
            s=11, marker=LAD_MARKERS[lad], color=LAD_COLOURS[lad],
            alpha=0.58, linewidths=0, rasterized=False,
            label=LAD_SHORT.get(lad, lad),
        )
    x_min = max(0.0, float(lsoa["official_fuel_poverty_rate"].min()) - 0.008)
    x_max = min(1.0, float(lsoa["official_fuel_poverty_rate"].max()) + 0.015)
    y_max = math.ceil(float(lsoa["mean_residual_income_shortfall_probability"].max()) * 10) / 10
    x_grid = np.linspace(x_min, x_max, 240)
    prediction, lower, upper = _primary_prediction_band(lsoa, x_grid)
    ax_a.fill_between(x_grid, lower, upper, color="#4D4D4D", alpha=0.14, linewidth=0)
    ax_a.plot(x_grid, prediction, color="#272727", linewidth=1.35)
    ax_a.plot(
        [x_min, x_max], [x_min, x_max], color="#8C8C8C",
        linewidth=0.8, linestyle=(0, (3, 2)),
    )
    primary = models.loc[models["model_id"].eq("pooled_equal_lsoa_ols")].iloc[0]
    ax_a.text(
        0.035, 0.965,
        "Equal-LSOA OLS\n"
        + rf"$r={primary['pearson_r']:.3f}$; $R^2={primary['r_squared']:.3f}$"
        + "\n"
        + rf"slope $={primary['slope_official_fuel_poverty']:.2f}$ "
        + rf"[{primary['slope_ci95_low']:.2f}, {primary['slope_ci95_high']:.2f}]",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=6.4,
        linespacing=1.25,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.87, "pad": 1.8},
    )
    eq_x = x_min + 0.80 * (x_max - x_min)
    ax_a.annotate("1:1", (eq_x, eq_x), xytext=(1, -10),
                  textcoords="offset points", color="#777777", fontsize=6.0)
    ax_a.set_xlim(x_min, x_max)
    ax_a.set_ylim(0.0, y_max)
    ax_a.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_a.set_xlabel("Official 2024 fuel-poverty rate")
    ax_a.set_ylabel("EPC-gated residual-income probability")
    ax_a.set_title("Relationship across 1,781 LSOAs", loc="left", fontweight="bold")
    _clean_axis(ax_a)
    _panel_label(ax_a, "a")

    omitted = (
        models.loc[models["scope_type"].eq("leave_one_lad_out")]
        .set_index("excluded_lad").loc[LAD_ORDER].reset_index()
    )
    positions = np.arange(len(omitted), dtype=float)
    for ax, metric, symbol, limits, ticks, marker in (
        (ax_r, "pearson_r", r"Pearson $r$", (0.66, 0.84), [0.70, 0.75, 0.80], "o"),
        (ax_r2, "r_squared", r"$R^2$", (0.43, 0.69), [0.45, 0.55, 0.65], "s"),
    ):
        baseline = float(primary[metric])
        ax.axvline(baseline, color="#777777", linewidth=0.85,
                   linestyle=(0, (3, 2)), zorder=1)
        for index, row in omitted.iterrows():
            value = float(row[metric])
            colour = LAD_COLOURS[str(row["excluded_lad"])]
            ax.plot([baseline, value], [index, index], color=colour,
                    alpha=0.55, linewidth=1.1, zorder=2)
            ax.scatter(value, index, s=23, marker=marker, color=colour,
                       edgecolor="white", linewidth=0.4, zorder=3)
            ax.annotate(f"{value:.3f}", (value, index), xytext=(3.5, 3.5),
                        textcoords="offset points", fontsize=6.1, color="#272727")
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_ylim(5.65, -0.60)
        ax.set_yticks(positions)
        ax.set_title(symbol, fontsize=7.4, pad=7)
        _clean_axis(ax)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="y", length=0)
    ax_r.set_yticklabels([LAD_SHORT.get(lad, lad) for lad in LAD_ORDER], fontsize=6.4)
    ax_r2.tick_params(axis="y", labelleft=False)
    fig.text(0.570, 0.923, "b", fontsize=9, fontweight="bold")
    fig.text(0.600, 0.923, "Leave-one-area-out robustness",
             fontsize=8, fontweight="bold")
    fig.text(0.650, 0.842, "Omitted area", fontsize=6.3, ha="right")
    fig.text(
        0.610, 0.178,
        rf"Dashed: all six areas ($r={primary['pearson_r']:.3f}$; "
        + rf"$R^2={primary['r_squared']:.3f}$)",
        fontsize=6.0, color="#555555",
    )
    fig.text(0.610, 0.143, "Each point omits one complete LAD.",
             fontsize=6.0, color="#555555")

    legend_handles = [
        Line2D([0], [0], marker=LAD_MARKERS[lad], color="none",
               markerfacecolor=LAD_COLOURS[lad], markeredgecolor="none",
               markersize=4.5, label=LAD_SHORT.get(lad, lad))
        for lad in LAD_ORDER
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.50, 0.015),
        ncol=6, frameon=False, columnspacing=1.2, handletextpad=0.35,
    )
    stem = figure_dir / "fig_s09_residual_income_fuel_poverty_comparison"
    outputs: list[Path] = []
    for suffix in (".svg", ".pdf", ".png"):
        path = stem.with_suffix(suffix)
        fig.savefig(path, **({"dpi": 600} if suffix == ".png" else {}))
        if suffix == ".svg":
            svg_text = "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n"
            path.write_text(svg_text, encoding="utf-8")
        outputs.append(path)
    plt.close(fig)
    tiff_path = stem.with_suffix(".tiff")
    with Image.open(stem.with_suffix(".png")) as image:
        image.convert("RGB").save(tiff_path, format="TIFF", compression="raw", dpi=(600, 600))
    outputs.append(tiff_path)
    return outputs


def _format_p_value(value: float) -> str:
    if value < 0.001:
        return r"$<0.001$"
    return f"{value:.3f}"


def write_latex_table(models: pd.DataFrame, table_dir: Path) -> Path:
    table_dir.mkdir(parents=True, exist_ok=True)
    order = [
        "pooled_equal_lsoa_ols",
        *[
            "lad_equal_lsoa_ols_"
            + re.sub(r"[^a-z0-9]+", "_", LAD_SHORT.get(lad, lad).lower()).strip("_")
            for lad in LAD_ORDER
        ],
        *[
            "leave_one_lad_out_"
            + re.sub(r"[^a-z0-9]+", "_", LAD_SHORT.get(lad, lad).lower()).strip("_")
            for lad in LAD_ORDER
        ],
        "pooled_property_count_wls",
        "pooled_official_household_count_wls",
        "pooled_equal_lsoa_lad_fixed_effects",
    ]
    selected = models.set_index("model_id").loc[order].reset_index()
    lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{EPC-gated residual-income probability, official fuel poverty and leave-one-area-out robustness.}",
        r"\label{tab:supp-residual-income-fp-comparison}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Specification & LSOAs & Slope [95\% CI] & $R^2$ & Pearson $r$ & Spearman $\rho$ \\",
        r"\midrule",
    ]
    for row in selected.itertuples(index=False):
        label = str(row.display_label)
        if row.model_id == "pooled_property_count_wls":
            label = "Pooled, analytical-property weighted"
        elif row.model_id == "pooled_official_household_count_wls":
            label = "Pooled, official-household weighted"
        elif row.model_id == "pooled_equal_lsoa_lad_fixed_effects":
            label = "Pooled, LAD fixed effects"
        correlation_cells = (
            r"-- & --"
            if row.scope_type == "sensitivity"
            else f"{row.pearson_r:.3f} & {row.spearman_rho:.3f}"
        )
        lines.append(
            f"{label} & {int(row.n_lsoa):,} & "
            f"{row.slope_official_fuel_poverty:.2f} "
            f"[{row.slope_ci95_low:.2f}--{row.slope_ci95_high:.2f}] & "
            f"{row.r_squared:.3f} & {correlation_cells} " + r"\\"
        )
    fe = selected.loc[
        selected["model_id"].eq("pooled_equal_lsoa_lad_fixed_effects")
    ].iloc[0]
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} The dependent variable is the all-coverage LSOA mean of $\mathbf{1}\{\mathrm{EPC}_i\in D\text{--}G\}F_l(18{,}015+C_{i0})$ and the predictor is the official 2024 fuel-poverty rate. EPC A--C properties contribute zero and remain in the denominator. Slopes are percentage-point changes per percentage point. The primary and leave-one-area-out fits weight LSOAs equally; each omission removes all LSOAs in the named LAD and refits on the remaining five. These are composition sensitivities, not held-out predictions. Confidence intervals and $p$ values (in Source Data) use MSOA-clustered covariance. Weighted $R^2$ is reported for WLS. The fixed-effects row reports full-model $R^2$; the partial $R^2$ of official fuel poverty conditional on LAD is "
            + f"{fe['partial_r_squared_official_fuel_poverty']:.3f}. "
            + r"EPC D--G approximates FPEER; the fitted income and structural cost index do not reconstruct household-specific equivalisation or complete 2024 required expenditure. The comparison therefore provides external benchmark agreement rather than an exact LILEE reconstruction.\end{minipage}",
            r"\end{table}",
        ]
    )
    path = table_dir / "residual_income_fuel_poverty_comparison.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def publish_si_assets(
    run_dir: Path,
    writing_root: Path,
) -> tuple[list[Path], list[Path], Path, Path, Path]:
    analysis_manifest = verify_analysis_run(run_dir)
    lsoa_path = run_dir / "analytical" / "lsoa_residual_income_fuel_poverty_comparison.csv"
    models_path = run_dir / "analytical" / "association_model_summary.csv"
    lsoa = pd.read_csv(lsoa_path)
    models = pd.read_csv(models_path)

    figure_dir = writing_root / "paper1" / "figures"
    source_dir = writing_root / "paper1" / "supplementary" / "source_data"
    table_dir = writing_root / "paper1" / "supplementary" / "sections" / "tables"
    supplement_dir = writing_root / "paper1" / "supplementary"
    source_dir.mkdir(parents=True, exist_ok=True)
    figure_outputs = make_figure(lsoa, models, figure_dir)

    source_a = source_dir / "fig_s09a_lsoa_residual_income_fuel_poverty.csv"
    source_b = source_dir / "fig_s09b_association_models.csv"
    source_table = source_dir / "table_residual_income_fuel_poverty_models.csv"
    lsoa.to_csv(source_a, index=False, float_format="%.12g")
    robustness_rows = pd.concat(
        [
            models.loc[models["model_id"].eq("pooled_equal_lsoa_ols")],
            models.loc[models["scope_type"].eq("leave_one_lad_out")],
        ],
        ignore_index=True,
    )
    robustness_rows.to_csv(source_b, index=False, float_format="%.12g")
    models.to_csv(source_table, index=False, float_format="%.12g")
    source_outputs = [source_a, source_b, source_table]
    table_output = write_latex_table(models, table_dir)

    png = next(path for path in figure_outputs if path.suffix == ".png")
    with Image.open(png) as image:
        png_size = image.size
    svg = next(path for path in figure_outputs if path.suffix == ".svg")
    svg_text = svg.read_text(encoding="utf-8")
    svg_text_editable = "<text" in svg_text and bool(
        re.search(r"font(?:-family)?\s*:", svg_text)
    )
    unsafe_tokens = ("property_id", "address", "postcode", "uprn", "certificate")
    source_columns = [column.lower() for column in lsoa.columns]
    privacy_violations = [
        column
        for column in source_columns
        if any(token in column for token in unsafe_tokens)
    ]
    checks = [
        _qa_row("analysis_run_pass", analysis_manifest.get("qa_status") == "PASS", analysis_manifest.get("qa_status"), "PASS"),
        _qa_row("figure_export_count", len(figure_outputs) == 4, len(figure_outputs), 4),
        _qa_row("source_data_count", len(source_outputs) == 3, len(source_outputs), 3),
        _qa_row("lsoa_source_rows", len(lsoa) == EXPECTED_LSOA_COUNT, len(lsoa), EXPECTED_LSOA_COUNT),
        _qa_row("association_source_rows", len(models) == 16, len(models), 16),
        _qa_row("panel_b_source_rows", len(robustness_rows) == 7, len(robustness_rows), 7),
        _qa_row("panel_b_omits_every_lad_once", set(robustness_rows["excluded_lad"].dropna().loc[lambda values: values.ne("")]) == set(LAD_ORDER), 6, 6),
        _qa_row("panel_b_metrics_match_figure", all(token in svg_text for token in ("Pearson", "Omitted area", "Dashed: all six areas")), "metric titles, omissions and baseline", "present"),
        _qa_row("all_publication_outputs_nonempty", all(path.exists() and path.stat().st_size > 0 for path in [*figure_outputs, *source_outputs, table_output]), len([*figure_outputs, *source_outputs, table_output]), 8),
        _qa_row("editable_svg_text", svg_text_editable, "text elements and CSS font declaration present" if svg_text_editable else "missing", "editable SVG text"),
        _qa_row("png_dimensions_600dpi", png_size == (4320, 2130), png_size, (4320, 2130)),
        _qa_row("public_source_privacy_safe", not privacy_violations, privacy_violations, []),
        _qa_row("latex_table_nonempty", table_output.exists() and table_output.stat().st_size > 0, table_output.stat().st_size if table_output.exists() else 0, ">0 bytes"),
    ]
    qa = pd.DataFrame(checks)
    qa_path = supplement_dir / "residual_income_fuel_poverty_qa.csv"
    qa.to_csv(qa_path, index=False)
    if not qa["status"].eq("PASS").all():
        raise RuntimeError("publication QA failed:\n" + qa.loc[qa["status"].eq("FAIL")].to_string(index=False))

    manifest = {
        "publication_role": "Paper 1 Supplementary Figure S9 and association table",
        "analysis_run": run_dir.relative_to(ANALYSIS_ROOT).as_posix(),
        "analysis_run_manifest_sha256": sha256_file(run_dir / "qa" / "run_manifest.json"),
        "figure_contract": {
            "core_conclusion": "The 2024 EPC-gated residual-income diagnostic is positively associated with official fuel poverty, and the pooled association persists when any one LAD is omitted.",
            "archetype": "quantitative grid",
            "backend": "Python/matplotlib only",
            "final_size_inches": [7.2, 3.55],
            "panel_a": "all-LSOA relationship with pooled equal-LSOA OLS, MSOA-clustered confidence band and equality reference",
            "panel_b": "paired Pearson r and OLS R-squared point plots for six leave-one-LAD-out refits, with dashed all-six-area reference lines and connectors showing changes",
            "panel_b_intervals": "none; area-omission point estimates describe sample-composition sensitivity, not confidence intervals or held-out prediction",
            "formula": "I(EPC_i in D--G) * F_l(18015 + C_i), averaged over all coverage properties",
            "denominator": "all 1,033,255 coverage properties; EPC A--C retained with zero contribution",
        },
        "figure_outputs": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in figure_outputs
        },
        "source_data": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in source_outputs
        },
        "latex_table": {
            table_output.name: {
                "sha256": sha256_file(table_output),
                "bytes": table_output.stat().st_size,
            }
        },
        "qa": {
            "pass": int(qa["status"].eq("PASS").sum()),
            "fail": int(qa["status"].eq("FAIL").sum()),
        },
        "interpretation_limits": [
            "the comparison is between small-area constructs, not an official LILEE reconstruction",
            "EPC D--G is a proxy for the official FPEER low-efficiency condition",
            "person-weighted equivalised occupied-address quantiles and an MSOA household-mean anchor do not reconstruct household-specific income-cost equivalisation, composition or occupancy",
            "the SAP-reference structural cost index is not complete 2024 nominal required-energy expenditure",
            "the 2024 threshold and official comparator agree in year, but the fitted-income anchor, housing snapshot and structural cost refer to distinct periods",
            "leave-one-LAD-out results are refitted associations on the retained areas, not out-of-sample predictions",
            "pooled association does not imply uniform within-LAD association or causal validation",
        ],
    }
    manifest_path = supplement_dir / "residual_income_fuel_poverty_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return figure_outputs, source_outputs, table_output, qa_path, manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Immutable analysis run ID: YYYYMMDD_NN")
    parser.add_argument(
        "--reuse-run",
        action="store_true",
        help="Reuse a verified existing analysis run and regenerate publication assets only",
    )
    parser.add_argument(
        "--writing-root",
        type=Path,
        default=DEFAULT_WRITING_ROOT,
        help="Household Fuel Price Risk Paper repository root",
    )
    args = parser.parse_args()
    run_dir = OUTPUT_ROOT / f"run_{args.run_id}"
    if args.reuse_run:
        verify_analysis_run(run_dir)
    else:
        run_dir = build_analysis_run(args.run_id)
    outputs = publish_si_assets(run_dir, args.writing_root.resolve())
    manifest = verify_analysis_run(run_dir)
    primary = pd.read_csv(
        run_dir / "analytical" / "association_model_summary.csv"
    ).loc[lambda frame: frame["model_id"].eq("pooled_equal_lsoa_ols")].iloc[0]
    print(f"Built residual-income comparison run: {run_dir}")
    print(
        "Primary equal-LSOA association: "
        f"R2={primary['r_squared']:.6f}, "
        f"Pearson r={primary['pearson_r']:.6f}, "
        f"Spearman rho={primary['spearman_rho']:.6f}"
    )
    print(f"Analysis QA: {manifest['qa']['pass']} PASS / {manifest['qa']['fail']} FAIL")
    print(f"Publication assets: {sum(len(item) if isinstance(item, list) else 1 for item in outputs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
