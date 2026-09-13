"""Deterministic LSOA/LAD handoffs and sparse sensitivity diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd

from .config import (
    DOMINANT_METHOD,
    DOMINANT_METHOD_MIN_LSOA_SUPPORT,
    METRIC_INTERPRETATION,
    RANK_CORRELATION_WARN,
    RISK_METRIC_COST_BASIS,
    SAMPLE_FLAGS,
    STRUCTURAL_COST_BASIS,
    TOP_DECILE_OVERLAP_WARN,
)


@dataclass(frozen=True)
class AggregateBundle:
    lsoa_core_risk_handoff: pd.DataFrame
    lsoa_oil_risk_handoff: pd.DataFrame
    lad_risk_eligibility_summary: pd.DataFrame
    risk_sensitivity_summary: pd.DataFrame
    method_risk_diagnostics: pd.DataFrame
    scenario_mechanism_summary: pd.DataFrame


def _central(core_risk: pd.DataFrame) -> pd.DataFrame:
    result = core_risk.loc[
        core_risk["price_geography"].eq("actual_region")
        & core_risk["payment_method"].eq("Direct Debit")
        & core_risk["income_anchor"].eq("msoa_mean")
    ].copy()
    if result["property_id"].duplicated().any():
        raise ValueError("central core risk contains duplicate properties")
    return result


def _status_counts(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    counts = (
        frame.groupby(groups + ["risk_estimability_status"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    mapping = {
        "core_risk_estimable": "core_risk_eligible_count",
        "oil_risk_estimable": "oil_risk_eligible_count",
        "partial_diagnostic_available_not_in_risk": "partial_diagnostic_available_count",
        "unsupported_or_unpriced_not_estimable": "unsupported_or_unpriced_not_estimable_count",
        "baseline_or_income_ineligible": "baseline_or_income_ineligible_count",
    }
    for status, output in mapping.items():
        counts[output] = counts[status] if status in counts else 0
    return counts.loc[:, list(mapping.values())].reset_index()


def _geography_authority(eligibility: pd.DataFrame, group: str) -> pd.DataFrame:
    columns = [group, "ladcd", "ladnm"] if group == "lsoa21cd" else [group, "ladnm"]
    authority = eligibility.loc[:, columns].drop_duplicates()
    if authority[group].duplicated().any():
        raise ValueError(f"{group} maps to multiple LAD identities")
    return authority.sort_values(group, kind="mergesort").reset_index(drop=True)


def build_lsoa_core_risk_handoff(
    eligibility: pd.DataFrame,
    baseline_burden: pd.DataFrame,
    core_risk: pd.DataFrame,
) -> pd.DataFrame:
    authority = _geography_authority(eligibility, "lsoa21cd")
    counts = eligibility.groupby("lsoa21cd", observed=True).size().rename(
        "coverage_property_count"
    ).reset_index()
    statuses = _status_counts(eligibility, ["lsoa21cd"])
    baseline = (
        baseline_burden.groupby("lsoa21cd", observed=True)["baseline_burden_P90"]
        .agg(
            coverage_mean_property_baseline_burden_P90="mean",
            baseline_burden_eligible_count="count",
        )
        .reset_index()
    )
    central = _central(core_risk)
    grouped = central.groupby("lsoa21cd", observed=True)
    metrics = grouped.agg(
        core_mean_property_baseline_burden_P90=("baseline_burden_P90", "mean"),
        mean_property_FPaR_P90_core_eligible=("FPaR_P90", "mean"),
        median_property_FPaR_P90_core_eligible=("FPaR_P90", "median"),
        mean_property_BurdenUpliftAtRisk_P90_core_eligible=(
            "BurdenUpliftAtRisk_P90", "mean"
        ),
        mean_property_threshold_crossing_risk_gt_10_core_eligible=(
            "threshold_crossing_risk_gt_10", "mean"
        ),
        mean_property_new_threshold_crossing_prob_gt_10_core_eligible=(
            "new_threshold_crossing_prob_gt_10", "mean"
        ),
        mean_property_AGaR_P90_core_eligible=("AGaR_P90", "mean"),
        core_metric_property_count=("property_id", "count"),
    ).reset_index()
    p90 = grouped["FPaR_P90"].quantile(0.90, interpolation="linear").rename(
        "P90_across_property_FPaR_P90_core_eligible"
    ).reset_index()
    output = authority.merge(counts, on="lsoa21cd", validate="one_to_one")
    for frame in (statuses, baseline, metrics, p90):
        output = output.merge(frame, on="lsoa21cd", how="left", validate="one_to_one")
    count_columns = [column for column in output if column.endswith("_count")]
    output[count_columns] = output[count_columns].fillna(0).astype("int64")
    output["core_eligible_share_of_coverage"] = (
        output["core_risk_eligible_count"] / output["coverage_property_count"]
    )
    output["oil_eligible_share_of_coverage"] = (
        output["oil_risk_eligible_count"] / output["coverage_property_count"]
    )
    output["not_estimable_share_of_coverage"] = (
        output["partial_diagnostic_available_count"]
        + output["unsupported_or_unpriced_not_estimable_count"]
        + output["baseline_or_income_ineligible_count"]
    ) / output["coverage_property_count"]
    output["structural_cost_basis"] = STRUCTURAL_COST_BASIS
    output["risk_metric_cost_basis"] = RISK_METRIC_COST_BASIS
    output["metric_interpretation"] = METRIC_INTERPRETATION
    output["method_scope"] = "all_inferred_methods"
    return output.sort_values("lsoa21cd", kind="mergesort").reset_index(drop=True)


def build_lsoa_oil_risk_handoff(
    eligibility: pd.DataFrame, oil_risk: pd.DataFrame
) -> pd.DataFrame:
    authority = _geography_authority(eligibility, "lsoa21cd")
    oil_counts = (
        eligibility.loc[eligibility["risk_estimability_status"].eq("oil_risk_estimable")]
        .groupby("lsoa21cd", observed=True)
        .size()
        .rename("oil_risk_eligible_count")
        .reset_index()
    )
    metric_columns = [
        column
        for column in oil_risk.columns
        if column.startswith("oil_") and pd.api.types.is_numeric_dtype(oil_risk[column])
    ]
    if oil_risk.empty:
        metrics = pd.DataFrame(columns=["lsoa21cd", *[f"mean_property_{c}" for c in metric_columns]])
    else:
        metrics = (
            oil_risk.groupby("lsoa21cd", observed=True)[metric_columns]
            .mean()
            .rename(columns={column: f"mean_property_{column}" for column in metric_columns})
            .reset_index()
        )
    output = authority.merge(oil_counts, on="lsoa21cd", how="left", validate="one_to_one")
    output = output.merge(metrics, on="lsoa21cd", how="left", validate="one_to_one")
    output["oil_risk_eligible_count"] = output["oil_risk_eligible_count"].fillna(0).astype("int64")
    output["structural_cost_basis"] = STRUCTURAL_COST_BASIS
    output["risk_metric_cost_basis"] = RISK_METRIC_COST_BASIS
    output["metric_interpretation"] = METRIC_INTERPRETATION
    output["method_scope"] = "all_inferred_methods"
    return output.sort_values("lsoa21cd", kind="mergesort").reset_index(drop=True)


def build_lad_risk_eligibility_summary(eligibility: pd.DataFrame) -> pd.DataFrame:
    authority = _geography_authority(eligibility, "ladcd")
    coverage = eligibility.groupby("ladcd", observed=True).size().rename(
        "coverage_property_count"
    ).reset_index()
    statuses = _status_counts(eligibility, ["ladcd"])
    output = authority.merge(coverage, on="ladcd", validate="one_to_one").merge(
        statuses, on="ladcd", validate="one_to_one"
    )
    output["core_eligible_share_of_coverage"] = output["core_risk_eligible_count"] / output[
        "coverage_property_count"
    ]
    output["oil_eligible_share_of_coverage"] = output["oil_risk_eligible_count"] / output[
        "coverage_property_count"
    ]
    output["not_estimable_share_of_coverage"] = (
        output["partial_diagnostic_available_count"]
        + output["unsupported_or_unpriced_not_estimable_count"]
        + output["baseline_or_income_ineligible_count"]
    ) / output["coverage_property_count"]
    return output.sort_values("ladcd", kind="mergesort").reset_index(drop=True)


def deterministic_rank_stability(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    reference_metric: str,
    comparison_metric: str | None = None,
) -> dict[str, object]:
    comparison_metric = comparison_metric or reference_metric
    left = reference.loc[:, ["lsoa21cd", reference_metric]].rename(
        columns={reference_metric: "reference_value"}
    )
    right = comparison.loc[:, ["lsoa21cd", comparison_metric]].rename(
        columns={comparison_metric: "comparison_value"}
    )
    paired = left.merge(right, on="lsoa21cd", validate="one_to_one").dropna()
    paired = paired.loc[
        np.isfinite(paired["reference_value"].to_numpy(float))
        & np.isfinite(paired["comparison_value"].to_numpy(float))
    ].copy()
    n = len(paired)
    if n == 0:
        raise ValueError("rank stability has no paired finite LSOAs")
    reference_rank = paired["reference_value"].rank(method="average")
    comparison_rank = paired["comparison_value"].rank(method="average")
    spearman = (
        float(reference_rank.corr(comparison_rank, method="pearson")) if n > 1 else np.nan
    )
    top_size = max(1, int(ceil(0.10 * n)))
    reference_top = (
        paired.sort_values(
            ["reference_value", "lsoa21cd"], ascending=[False, True], kind="mergesort"
        )
        .head(top_size)["lsoa21cd"]
        .astype(str)
        .tolist()
    )
    comparison_top = (
        paired.sort_values(
            ["comparison_value", "lsoa21cd"], ascending=[False, True], kind="mergesort"
        )
        .head(top_size)["lsoa21cd"]
        .astype(str)
        .tolist()
    )
    overlap = len(set(reference_top) & set(comparison_top)) / top_size
    return {
        "paired_lsoa_count": n,
        "spearman_correlation": spearman,
        "top_set_size": top_size,
        "top_decile_overlap": float(overlap),
        "reference_top_codes": "|".join(reference_top),
        "comparison_top_codes": "|".join(comparison_top),
        "mean_comparison_minus_reference": float(
            (paired["comparison_value"] - paired["reference_value"]).mean()
        ),
    }


def _lsoa_metric(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby("lsoa21cd", observed=True)["FPaR_P90"]
        .mean()
        .rename("metric")
        .reset_index()
    )


def _sensitivity_row(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    family: str,
    sensitivity_id: str,
    *,
    excluded_lsoa_count: int = 0,
) -> dict[str, object]:
    stability = deterministic_rank_stability(
        _lsoa_metric(reference), _lsoa_metric(comparison), "metric"
    )
    unstable = (
        (np.isfinite(stability["spearman_correlation"]) and stability["spearman_correlation"] < RANK_CORRELATION_WARN)
        or stability["top_decile_overlap"] < TOP_DECILE_OVERLAP_WARN
    )
    return {
        "sensitivity_family": family,
        "sensitivity_id": sensitivity_id,
        "reference_property_count": len(reference),
        "comparison_property_count": len(comparison),
        "excluded_lsoa_count": excluded_lsoa_count,
        **stability,
        "qa_status": "WARN" if unstable else "PASS",
    }


def build_risk_sensitivity_summary(
    core_risk: pd.DataFrame,
    income_sensitivity: pd.DataFrame,
    payment_sensitivity: pd.DataFrame,
    *,
    dominant_method_min_support: int,
) -> pd.DataFrame:
    central = _central(core_risk)
    rows = []
    common = core_risk.loc[
        core_risk["price_geography"].eq("six_lad_common_reference")
        & core_risk["payment_method"].eq("Direct Debit")
        & core_risk["income_anchor"].eq("msoa_mean")
    ]
    rows.append(_sensitivity_row(central, common, "price_geography", "six_lad_common_reference"))
    for anchor in ("msoa_upper", "msoa_lower"):
        rows.append(
            _sensitivity_row(
                central,
                income_sensitivity.loc[income_sensitivity["income_anchor"].eq(anchor)],
                "income_anchor",
                anchor,
            )
        )
    for payment in ("Standard Credit", "Prepayment"):
        rows.append(
            _sensitivity_row(
                central,
                payment_sensitivity.loc[payment_sensitivity["payment_method"].eq(payment)],
                "payment_method",
                payment,
            )
        )
    for flag in SAMPLE_FLAGS[1:]:
        rows.append(
            _sensitivity_row(
                central,
                central.loc[central[flag].fillna(False)],
                "sample",
                flag,
            )
        )
    dominant = central.loc[central["inferred_method_class"].eq(DOMINANT_METHOD)]
    support = dominant.groupby("lsoa21cd", observed=True).size()
    retained = set(support.loc[support >= dominant_method_min_support].index.astype(str))
    reference_restricted = central.loc[central["lsoa21cd"].astype(str).isin(retained)]
    comparison_restricted = dominant.loc[dominant["lsoa21cd"].astype(str).isin(retained)]
    if not comparison_restricted.empty:
        rows.append(
            _sensitivity_row(
                reference_restricted,
                comparison_restricted,
                "method",
                DOMINANT_METHOD,
                excluded_lsoa_count=central["lsoa21cd"].nunique() - len(retained),
            )
        )
    score_excluded = central.loc[~central["sap_zero_cost_flag"].fillna(False)]
    rows.append(_sensitivity_row(central, score_excluded, "score_100", "exclude_score_100"))
    return pd.DataFrame(rows).sort_values(
        ["sensitivity_family", "sensitivity_id"], kind="mergesort"
    ).reset_index(drop=True)


def build_method_risk_diagnostics(core_risk: pd.DataFrame) -> pd.DataFrame:
    central = _central(core_risk)
    rows = []
    specifications = (
        ("lsoa_method", ["ladcd", "lsoa21cd", "inferred_method_class"]),
        ("lad_method", ["ladcd", "inferred_method_class"]),
    )
    for scope, groups in specifications:
        grouped = central.groupby(groups, observed=True).agg(
            property_count=("property_id", "count"),
            mean_property_FPaR_P90=("FPaR_P90", "mean"),
        ).reset_index()
        grouped["diagnostic_scope"] = scope
        grouped["group_value"] = grouped["inferred_method_class"]
        rows.append(grouped)
    transition = central.groupby(
        ["ladcd", "sap_version_transition_uncertain"], observed=True
    ).agg(
        property_count=("property_id", "count"),
        mean_property_FPaR_P90=("FPaR_P90", "mean"),
    ).reset_index()
    transition["diagnostic_scope"] = "transition_flag"
    transition["group_value"] = transition["sap_version_transition_uncertain"].astype(str)
    transition["lsoa21cd"] = pd.NA
    transition["inferred_method_class"] = pd.NA
    rows.append(transition)
    score = central.groupby(["ladcd", "sap_zero_cost_flag"], observed=True).agg(
        property_count=("property_id", "count"),
        mean_property_FPaR_P90=("FPaR_P90", "mean"),
    ).reset_index()
    score["diagnostic_scope"] = "score_100_flag"
    score["group_value"] = score["sap_zero_cost_flag"].astype(str)
    score["lsoa21cd"] = pd.NA
    score["inferred_method_class"] = pd.NA
    rows.append(score)
    output = pd.concat(rows, ignore_index=True, sort=False)
    for column in ("lsoa21cd", "inferred_method_class"):
        if column not in output:
            output[column] = pd.NA
    output["structural_cost_basis"] = STRUCTURAL_COST_BASIS
    output["risk_metric_cost_basis"] = RISK_METRIC_COST_BASIS
    output["metric_interpretation"] = METRIC_INTERPRETATION
    columns = (
        "diagnostic_scope", "ladcd", "lsoa21cd", "inferred_method_class",
        "group_value", "property_count", "mean_property_FPaR_P90",
        "structural_cost_basis", "risk_metric_cost_basis", "metric_interpretation",
    )
    return output.loc[:, columns].sort_values(
        ["diagnostic_scope", "ladcd", "lsoa21cd", "group_value"],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)


def build_scenario_mechanism_summary(scenario_burdens: pd.DataFrame) -> pd.DataFrame:
    mechanism_columns = (
        "unit_electricity_burden_contribution",
        "unit_gas_burden_contribution",
        "unit_oil_burden_contribution",
        "standing_total_burden_contribution",
        "zero_floor_burden_contribution",
        "total_uplift_burden_contribution",
    )
    aggregations = {
        "property_count": ("property_id", "count"),
        "mean_scenario_burden_at_mean_income": ("scenario_burden_at_mean_income", "mean"),
        "mean_scenario_threshold_prob_gt_10": ("scenario_threshold_prob_gt_10", "mean"),
        "mean_scenario_AGaR_P90": ("scenario_AGaR_P90", "mean"),
        **{f"mean_{column}": (column, "mean") for column in mechanism_columns},
    }
    scenario = scenario_burdens.groupby(
        ["ladcd", "scenario_id", "scenario_role"], observed=True
    ).agg(**aggregations).reset_index()
    scenario["summary_type"] = "scenario_level"
    scenario["mean_S3_minus_S4_cost"] = np.nan
    scenario["mean_S3_minus_S4_burden_at_mean_income"] = np.nan
    scenario["mean_S3_minus_S4_threshold_probability"] = np.nan
    scenario["mean_S3_minus_S4_AGaR_P90"] = np.nan
    selected = scenario_burdens.loc[scenario_burdens["scenario_id"].isin(["S3", "S4"])]
    values = (
        selected.pivot(
            index=["property_id", "ladcd"],
            columns="scenario_id",
            values=[
                "scenario_structural_required_cost_index",
                "scenario_burden_at_mean_income",
                "scenario_threshold_prob_gt_10",
                "scenario_AGaR_P90",
            ],
        )
    )
    difference = pd.DataFrame(index=values.index)
    difference["cost"] = (
        values["scenario_structural_required_cost_index"]["S3"]
        - values["scenario_structural_required_cost_index"]["S4"]
    )
    difference["burden"] = values["scenario_burden_at_mean_income"]["S3"] - values[
        "scenario_burden_at_mean_income"
    ]["S4"]
    difference["threshold"] = values["scenario_threshold_prob_gt_10"]["S3"] - values[
        "scenario_threshold_prob_gt_10"
    ]["S4"]
    difference["gap"] = values["scenario_AGaR_P90"]["S3"] - values[
        "scenario_AGaR_P90"
    ]["S4"]
    buffering = difference.groupby(level="ladcd").agg(
        property_count=("cost", "count"),
        mean_S3_minus_S4_cost=("cost", "mean"),
        mean_S3_minus_S4_burden_at_mean_income=("burden", "mean"),
        mean_S3_minus_S4_threshold_probability=("threshold", "mean"),
        mean_S3_minus_S4_AGaR_P90=("gap", "mean"),
    ).reset_index()
    buffering["scenario_id"] = "S3_minus_S4"
    buffering["scenario_role"] = "historical tariff-price buffering"
    buffering["summary_type"] = "S3_minus_S4"
    for column in scenario.columns:
        if column not in buffering:
            buffering[column] = np.nan
    output = pd.concat([scenario, buffering.loc[:, scenario.columns]], ignore_index=True)
    output["structural_cost_basis"] = STRUCTURAL_COST_BASIS
    output["risk_metric_cost_basis"] = RISK_METRIC_COST_BASIS
    output["metric_interpretation"] = METRIC_INTERPRETATION
    return output.sort_values(["ladcd", "summary_type", "scenario_id"], kind="mergesort").reset_index(drop=True)


def build_aggregate_bundle(
    *,
    eligibility: pd.DataFrame,
    baseline_burden: pd.DataFrame,
    core_risk: pd.DataFrame,
    income_sensitivity: pd.DataFrame,
    payment_sensitivity: pd.DataFrame,
    price_comparison: pd.DataFrame,
    oil_risk: pd.DataFrame,
    scenario_burdens: pd.DataFrame,
    dominant_method_min_support: int = DOMINANT_METHOD_MIN_LSOA_SUPPORT,
) -> AggregateBundle:
    del price_comparison  # Property differences are validated separately; rank uses full paths.
    return AggregateBundle(
        lsoa_core_risk_handoff=build_lsoa_core_risk_handoff(
            eligibility, baseline_burden, core_risk
        ),
        lsoa_oil_risk_handoff=build_lsoa_oil_risk_handoff(eligibility, oil_risk),
        lad_risk_eligibility_summary=build_lad_risk_eligibility_summary(eligibility),
        risk_sensitivity_summary=build_risk_sensitivity_summary(
            core_risk,
            income_sensitivity,
            payment_sensitivity,
            dominant_method_min_support=dominant_method_min_support,
        ),
        method_risk_diagnostics=build_method_risk_diagnostics(core_risk),
        scenario_mechanism_summary=build_scenario_mechanism_summary(scenario_burdens),
    )

