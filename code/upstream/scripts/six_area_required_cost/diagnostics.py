"""Construct, eligibility, scenario, and predeclared sensitivity diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from .config import SAMPLE_FLAGS
from .repricing import PriceTables


COMPONENT_DIAGNOSTIC_COLUMNS = (
    "grouping_dimension",
    "group_value",
    "property_count",
    "finite_pair_count",
    "zero_baseline_count",
    "ratio_denominator_count",
    "pearson",
    "spearman",
    "ratio_p10",
    "ratio_p50",
    "ratio_p90",
    "component_gt_baseline_share",
    "top_decile_overlap",
    "top_quintile_overlap",
    "diagnostic_status",
)
ELIGIBILITY_SUMMARY_COLUMNS = (
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "coverage_count",
    "baseline_ineligible_count",
    "core_eligible_count",
    "oil_eligible_count",
    "partial_only_count",
    "unsupported_only_count",
    "core_eligible_share",
    "oil_eligible_share",
    "partial_or_unsupported_share",
)
METHOD_SUMMARY_COLUMNS = (
    "ladcd",
    "ladnm",
    "inferred_method_class",
    "property_count",
    "property_share_within_lad",
    "transition_uncertain_count",
    "score_100_count",
    "mean_structural_baseline",
    "median_structural_baseline",
)
SERVICE_SUMMARY_COLUMNS = (
    "ladcd",
    "ladnm",
    "canonical_price_carrier",
    "service_mapping_status",
    "property_count",
    "property_share_within_lad",
    "mean_weight_mains_gas",
    "mean_weight_electricity",
    "mean_weight_heating_oil",
    "mean_weight_unsupported",
    "secondary_heating_unallocated_count",
    "other_regulated_service_unallocated_count",
)
SCENARIO_DIAGNOSTIC_COLUMNS = (
    "scenario_id",
    "price_geography",
    "payment_method",
    "ladcd",
    "inferred_method_class",
    "row_count",
    "mean_baseline_cost",
    "min_baseline_cost",
    "max_baseline_cost",
    "mean_scenario_cost",
    "min_scenario_cost",
    "max_scenario_cost",
    "mean_absolute_change",
    "mean_relative_change",
    "zero_floor_count",
    "max_decomposition_error",
    "max_s0_identity_error",
)
SENSITIVITY_COLUMNS = (
    "sensitivity_id",
    "denominator_rule",
    "eligible_count",
    "comparison_count",
    "mean_baseline_cost",
    "mean_scenario_cost",
    "mean_cost_change",
    "median_cost_change",
    "spearman_rank_correlation",
    "top_decile_overlap",
    "status",
    "notes",
)


@dataclass(frozen=True)
class DiagnosticBundle:
    lad_eligibility_summary: pd.DataFrame
    lsoa_eligibility_summary: pd.DataFrame
    method_version_summary: pd.DataFrame
    service_mapping_summary: pd.DataFrame
    component_bridge_diagnostics: pd.DataFrame
    scenario_engine_diagnostics: pd.DataFrame
    sample_sensitivity_summary: pd.DataFrame


def _top_ids(frame: pd.DataFrame, value: str, share: float) -> set[str]:
    if not 0 < share <= 1:
        raise ValueError("top-share fraction must lie in (0, 1]")
    ordered = frame.sort_values(
        [value, "property_id"], ascending=[False, True], kind="mergesort"
    )
    count = max(1, math.ceil(len(ordered) * share))
    return set(ordered.iloc[:count]["property_id"].astype(str))


def stable_top_overlap(frame: pd.DataFrame, share: float) -> float:
    if frame.empty:
        return float("nan")
    left = _top_ids(frame, "structural_required_cost_index_s0", share)
    right = _top_ids(frame, "component_cost_total", share)
    return len(left & right) / len(left)


def _diagnostic_row(dimension: str, value: str, frame: pd.DataFrame) -> dict:
    numeric = frame.loc[
        :, ["property_id", "structural_required_cost_index_s0", "component_cost_total"]
    ].copy()
    numeric["structural_required_cost_index_s0"] = pd.to_numeric(
        numeric["structural_required_cost_index_s0"], errors="coerce"
    )
    numeric["component_cost_total"] = pd.to_numeric(
        numeric["component_cost_total"], errors="coerce"
    )
    finite = numeric.loc[
        np.isfinite(numeric["structural_required_cost_index_s0"])
        & np.isfinite(numeric["component_cost_total"])
    ]
    positive = finite.loc[finite["structural_required_cost_index_s0"].gt(0)].copy()
    ratio = positive["component_cost_total"] / positive["structural_required_cost_index_s0"]
    enough = len(finite) >= 2 and finite["structural_required_cost_index_s0"].nunique() > 1 and finite["component_cost_total"].nunique() > 1
    pearson = finite["structural_required_cost_index_s0"].corr(finite["component_cost_total"]) if enough else np.nan
    spearman = float(spearmanr(finite["structural_required_cost_index_s0"], finite["component_cost_total"]).statistic) if enough else np.nan
    return {
        "grouping_dimension": dimension,
        "group_value": value,
        "property_count": len(frame),
        "finite_pair_count": len(finite),
        "zero_baseline_count": int(finite["structural_required_cost_index_s0"].eq(0).sum()),
        "ratio_denominator_count": len(positive),
        "pearson": pearson,
        "spearman": spearman,
        "ratio_p10": ratio.quantile(0.10) if not ratio.empty else np.nan,
        "ratio_p50": ratio.quantile(0.50) if not ratio.empty else np.nan,
        "ratio_p90": ratio.quantile(0.90) if not ratio.empty else np.nan,
        "component_gt_baseline_share": float((positive["component_cost_total"] > positive["structural_required_cost_index_s0"]).mean()) if not positive.empty else np.nan,
        "top_decile_overlap": stable_top_overlap(finite, 0.10) if enough else np.nan,
        "top_quintile_overlap": stable_top_overlap(finite, 0.20) if enough else np.nan,
        "diagnostic_status": "ok" if enough else "insufficient_n",
    }


def build_component_bridge_diagnostics(properties: pd.DataFrame) -> pd.DataFrame:
    required = {
        "property_id",
        "ladcd",
        "inferred_method_class",
        "effective_lodgement_date",
        "structural_required_cost_index_s0",
        "component_cost_total",
    }
    missing = sorted(required - set(properties.columns))
    if missing:
        raise ValueError(f"component diagnostics lack columns: {missing}")
    work = properties.loc[:, sorted(required)].copy()
    work["certificate_year"] = pd.to_datetime(
        work["effective_lodgement_date"], errors="coerce"
    ).dt.year.astype("Int64").astype("string")
    rows = [_diagnostic_row("overall", "all", work)]
    groupings = [
        ("lad", ["ladcd"]),
        ("method", ["inferred_method_class"]),
        ("certificate_year", ["certificate_year"]),
        ("lad_by_method", ["ladcd", "inferred_method_class"]),
        ("lad_by_year", ["ladcd", "certificate_year"]),
    ]
    for dimension, columns in groupings:
        grouper = columns[0] if len(columns) == 1 else columns
        for key, group in work.groupby(grouper, dropna=False, sort=True):
            values = key if isinstance(key, tuple) else (key,)
            rows.append(
                _diagnostic_row(
                    dimension, "|".join(str(value) for value in values), group
                )
            )
    return pd.DataFrame(rows).loc[:, COMPONENT_DIAGNOSTIC_COLUMNS]


def _eligibility_summary(properties: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    groups = properties.groupby(group_columns, dropna=False, sort=True)
    rows = []
    for key, group in groups:
        keys = key if isinstance(key, tuple) else (key,)
        values = dict(zip(group_columns, keys))
        counts = group["eligibility_partition"].value_counts()
        coverage = len(group)
        row = {
            "ladcd": values.get("ladcd", pd.NA),
            "ladnm": group["ladnm"].iloc[0],
            "lsoa21cd": values.get("lsoa21cd", pd.NA),
            "coverage_count": coverage,
            "baseline_ineligible_count": int(counts.get("baseline_ineligible", 0)),
            "core_eligible_count": int(counts.get("core_eligible", 0)),
            "oil_eligible_count": int(counts.get("oil_eligible", 0)),
            "partial_only_count": int(counts.get("partial_only", 0)),
            "unsupported_only_count": int(counts.get("unsupported_only", 0)),
        }
        row["core_eligible_share"] = row["core_eligible_count"] / coverage
        row["oil_eligible_share"] = row["oil_eligible_count"] / coverage
        row["partial_or_unsupported_share"] = (
            row["partial_only_count"] + row["unsupported_only_count"]
        ) / coverage
        rows.append(row)
    return pd.DataFrame(rows).loc[:, ELIGIBILITY_SUMMARY_COLUMNS]


def build_eligibility_summaries(properties: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lad = _eligibility_summary(properties, ["ladcd"])
    lsoa = _eligibility_summary(properties, ["ladcd", "lsoa21cd"])
    return lad, lsoa


def build_method_version_summary(properties: pd.DataFrame) -> pd.DataFrame:
    rows = []
    lad_counts = properties.groupby("ladcd").size()
    for (ladcd, ladnm, method), group in properties.groupby(
        ["ladcd", "ladnm", "inferred_method_class"], sort=True, dropna=False
    ):
        rows.append(
            {
                "ladcd": ladcd,
                "ladnm": ladnm,
                "inferred_method_class": method,
                "property_count": len(group),
                "property_share_within_lad": len(group) / int(lad_counts.loc[ladcd]),
                "transition_uncertain_count": int(group["sap_version_transition_uncertain"].sum()),
                "score_100_count": int(group["sap_zero_cost_flag"].sum()),
                "mean_structural_baseline": group["structural_required_cost_index_s0"].mean(),
                "median_structural_baseline": group["structural_required_cost_index_s0"].median(),
            }
        )
    return pd.DataFrame(rows).loc[:, METHOD_SUMMARY_COLUMNS]


def build_service_mapping_summary(properties: pd.DataFrame) -> pd.DataFrame:
    rows = []
    lad_counts = properties.groupby("ladcd").size()
    for (ladcd, ladnm, carrier, status), group in properties.groupby(
        ["ladcd", "ladnm", "canonical_price_carrier", "service_mapping_status"],
        sort=True,
        dropna=False,
    ):
        rows.append(
            {
                "ladcd": ladcd,
                "ladnm": ladnm,
                "canonical_price_carrier": carrier,
                "service_mapping_status": status,
                "property_count": len(group),
                "property_share_within_lad": len(group) / int(lad_counts.loc[ladcd]),
                "mean_weight_mains_gas": group["weight_mains_gas"].mean(),
                "mean_weight_electricity": group["weight_electricity"].mean(),
                "mean_weight_heating_oil": group["weight_heating_oil"].mean(),
                "mean_weight_unsupported": group["weight_unsupported"].mean(),
                "secondary_heating_unallocated_count": int(group["secondary_heating_unallocated"].sum()),
                "other_regulated_service_unallocated_count": int(group["other_regulated_service_unallocated_flag"].sum()),
            }
        )
    return pd.DataFrame(rows).loc[:, SERVICE_SUMMARY_COLUMNS]


def build_scenario_engine_diagnostics(core_scenario_path: Path) -> pd.DataFrame:
    columns = [
        "scenario_id",
        "price_geography",
        "payment_method",
        "ladcd",
        "inferred_method_class",
        "structural_required_cost_index_s0",
        "scenario_structural_required_cost_index",
        "scenario_absolute_change",
        "scenario_relative_change",
        "delta_unit_total",
        "delta_standing_total",
        "zero_floor_adjustment",
        "zero_floor_applied_flag",
    ]
    accumulators: dict[tuple, dict] = {}
    parquet = pq.ParquetFile(core_scenario_path)
    keys = ["scenario_id", "price_geography", "payment_method", "ladcd", "inferred_method_class"]
    for batch in parquet.iter_batches(batch_size=500_000, columns=columns):
        frame = batch.to_pandas()
        frame["decomp_error"] = (
            frame["scenario_structural_required_cost_index"]
            - (
                frame["structural_required_cost_index_s0"]
                + frame["delta_unit_total"]
                + frame["delta_standing_total"]
                + frame["zero_floor_adjustment"]
            )
        ).abs()
        frame["s0_error"] = np.where(
            frame["scenario_id"].eq("S0"),
            (frame["scenario_structural_required_cost_index"] - frame["structural_required_cost_index_s0"]).abs(),
            0.0,
        )
        for key, group in frame.groupby(keys, dropna=False, sort=False):
            state = accumulators.setdefault(
                tuple(key),
                {
                    "row_count": 0,
                    "baseline_sum": 0.0,
                    "baseline_min": np.inf,
                    "baseline_max": -np.inf,
                    "scenario_sum": 0.0,
                    "scenario_min": np.inf,
                    "scenario_max": -np.inf,
                    "absolute_sum": 0.0,
                    "relative_sum": 0.0,
                    "relative_count": 0,
                    "zero_floor_count": 0,
                    "max_decomposition_error": 0.0,
                    "max_s0_identity_error": 0.0,
                },
            )
            baseline = group["structural_required_cost_index_s0"]
            scenario = group["scenario_structural_required_cost_index"]
            relative = group["scenario_relative_change"].dropna()
            state["row_count"] += len(group)
            state["baseline_sum"] += float(baseline.sum())
            state["baseline_min"] = min(state["baseline_min"], float(baseline.min()))
            state["baseline_max"] = max(state["baseline_max"], float(baseline.max()))
            state["scenario_sum"] += float(scenario.sum())
            state["scenario_min"] = min(state["scenario_min"], float(scenario.min()))
            state["scenario_max"] = max(state["scenario_max"], float(scenario.max()))
            state["absolute_sum"] += float(group["scenario_absolute_change"].sum())
            state["relative_sum"] += float(relative.sum())
            state["relative_count"] += len(relative)
            state["zero_floor_count"] += int(group["zero_floor_applied_flag"].sum())
            state["max_decomposition_error"] = max(state["max_decomposition_error"], float(group["decomp_error"].max()))
            state["max_s0_identity_error"] = max(state["max_s0_identity_error"], float(group["s0_error"].max()))
    rows = []
    for key, state in sorted(accumulators.items()):
        count = state["row_count"]
        rows.append(
            {
                **dict(zip(keys, key)),
                "row_count": count,
                "mean_baseline_cost": state["baseline_sum"] / count,
                "min_baseline_cost": state["baseline_min"],
                "max_baseline_cost": state["baseline_max"],
                "mean_scenario_cost": state["scenario_sum"] / count,
                "min_scenario_cost": state["scenario_min"],
                "max_scenario_cost": state["scenario_max"],
                "mean_absolute_change": state["absolute_sum"] / count,
                "mean_relative_change": state["relative_sum"] / state["relative_count"] if state["relative_count"] else np.nan,
                "zero_floor_count": state["zero_floor_count"],
                "max_decomposition_error": state["max_decomposition_error"],
                "max_s0_identity_error": state["max_s0_identity_error"],
            }
        )
    return pd.DataFrame(rows).loc[:, SCENARIO_DIAGNOSTIC_COLUMNS]


def _comparison_metrics(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    merged = left.merge(right, on="property_id", suffixes=("_left", "_right"), validate="one_to_one")
    if merged.empty:
        return {"comparison_count": 0, "mean_cost_change": np.nan, "median_cost_change": np.nan, "spearman_rank_correlation": np.nan, "top_decile_overlap": np.nan, "status": "insufficient_n"}
    change = merged["value_right"] - merged["value_left"]
    enough = len(merged) >= 2 and merged["value_left"].nunique() > 1 and merged["value_right"].nunique() > 1
    rank = float(spearmanr(merged["value_left"], merged["value_right"]).statistic) if enough else np.nan
    overlap_frame = merged.rename(columns={"value_left": "structural_required_cost_index_s0", "value_right": "component_cost_total"})
    return {
        "comparison_count": len(merged),
        "mean_cost_change": float(change.mean()),
        "median_cost_change": float(change.median()),
        "spearman_rank_correlation": rank,
        "top_decile_overlap": stable_top_overlap(overlap_frame, 0.10) if enough else np.nan,
        "status": "ok" if enough else "insufficient_n",
    }


def _extract_s3_paths(path: Path) -> dict[str, pd.DataFrame]:
    wanted = {
        "central": ("actual_region", "Direct Debit"),
        "common_price": ("six_lad_common_reference", "Direct Debit"),
        "standard_credit_path": ("actual_region", "Standard Credit"),
        "prepayment_path": ("actual_region", "Prepayment"),
    }
    pieces: dict[str, list[pd.DataFrame]] = {key: [] for key in wanted}
    columns = ["property_id", "scenario_id", "price_geography", "payment_method", "scenario_structural_required_cost_index", *SAMPLE_FLAGS]
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=500_000, columns=columns):
        frame = batch.to_pandas()
        frame = frame.loc[frame["scenario_id"].eq("S3")]
        if frame.empty:
            continue
        for name, (geography, payment) in wanted.items():
            selected = frame.loc[
                frame["price_geography"].eq(geography)
                & frame["payment_method"].eq(payment),
                ["property_id", "scenario_structural_required_cost_index", *SAMPLE_FLAGS],
            ]
            if not selected.empty:
                pieces[name].append(selected)
    return {
        name: pd.concat(frames, ignore_index=True).rename(
            columns={"scenario_structural_required_cost_index": "value"}
        )
        for name, frames in pieces.items()
    }


def build_sample_sensitivity_summary(
    central_properties: pd.DataFrame,
    core_scenario_path: Path,
    price_tables: PriceTables,
    *,
    transition_properties: pd.DataFrame,
    mapping_sensitivity_properties: pd.DataFrame,
) -> pd.DataFrame:
    del price_tables
    central_eligible = central_properties.loc[central_properties["core_scenario_eligible"]].copy()
    paths = _extract_s3_paths(core_scenario_path)
    central_path = paths["central"]
    rows = []
    sample_specs = [
        ("coverage_central", "sample_coverage"),
        ("valid10", "sample_valid10"),
        ("strict_uprn", "sample_strict_uprn"),
        ("valid10_strict_uprn", "sample_valid10_strict_uprn"),
    ]
    for sensitivity_id, flag in sample_specs:
        properties = central_eligible.loc[central_eligible[flag]]
        scenario = central_path.loc[central_path[flag]]
        rows.append(
            {
                "sensitivity_id": sensitivity_id,
                "denominator_rule": flag,
                "eligible_count": len(properties),
                "comparison_count": len(scenario),
                "mean_baseline_cost": properties["structural_required_cost_index_s0"].mean(),
                "mean_scenario_cost": scenario["value"].mean(),
                "mean_cost_change": (scenario["value"].mean() - properties["structural_required_cost_index_s0"].mean()),
                "median_cost_change": np.nan,
                "spearman_rank_correlation": np.nan,
                "top_decile_overlap": np.nan,
                "status": "ok",
                "notes": "Existing property sample flag; no duplicate fact construction.",
            }
        )
    score = central_eligible.loc[~central_eligible["sap_zero_cost_flag"]]
    rows.append({"sensitivity_id": "exclude_score_100", "denominator_rule": "core eligible and sap_zero_cost_flag=false", "eligible_count": len(score), "comparison_count": len(score), "mean_baseline_cost": score["structural_required_cost_index_s0"].mean(), "mean_scenario_cost": np.nan, "mean_cost_change": np.nan, "median_cost_change": np.nan, "spearman_rank_correlation": np.nan, "top_decile_overlap": np.nan, "status": "ok", "notes": "Predeclared zero-baseline exclusion sensitivity."})
    for sensitivity_id in ("common_price", "standard_credit_path", "prepayment_path"):
        metrics = _comparison_metrics(
            central_path[["property_id", "value"]], paths[sensitivity_id][["property_id", "value"]]
        )
        rows.append({"sensitivity_id": sensitivity_id, "denominator_rule": "paired S3 core-eligible properties", "eligible_count": len(central_path), "mean_baseline_cost": central_path["value"].mean(), "mean_scenario_cost": paths[sensitivity_id]["value"].mean(), **metrics, "notes": "Paired property comparison holding eligibility fixed."})
    transition_left = central_properties.loc[
        central_properties["sap_version_transition_uncertain"],
        ["property_id", "structural_required_cost_index_s0"],
    ].rename(columns={"structural_required_cost_index_s0": "value"})
    transition_right = transition_properties.loc[
        transition_properties["sap_version_transition_uncertain"],
        ["property_id", "structural_required_cost_index_s0"],
    ].rename(columns={"structural_required_cost_index_s0": "value"})
    metrics = _comparison_metrics(transition_left, transition_right)
    rows.append({"sensitivity_id": "full_sap_transition_sap2012", "denominator_rule": "flagged Full SAP transition-window properties", "eligible_count": len(transition_right), "mean_baseline_cost": transition_left["value"].mean(), "mean_scenario_cost": transition_right["value"].mean(), **metrics, "notes": "Baseline structural-index comparison; scenario direction follows the same repricing algebra."})
    central_map = central_properties.loc[:, ["property_id", "core_scenario_eligible"]].rename(columns={"core_scenario_eligible": "central"})
    alt_map = mapping_sensitivity_properties.loc[:, ["property_id", "core_scenario_eligible"]].rename(columns={"core_scenario_eligible": "alternative"})
    mapping = central_map.merge(alt_map, on="property_id", validate="one_to_one")
    intersection = mapping["central"] & mapping["alternative"]
    rows.append({"sensitivity_id": "hot_water_main_carrier_only", "denominator_rule": "intersection eligible under both service mappings", "eligible_count": int(mapping["alternative"].sum()), "comparison_count": int(intersection.sum()), "mean_baseline_cost": np.nan, "mean_scenario_cost": np.nan, "mean_cost_change": np.nan, "median_cost_change": np.nan, "spearman_rank_correlation": np.nan, "top_decile_overlap": np.nan, "status": "ok", "notes": "Eligibility and service-weight sensitivity; no alternative headline facts published."})
    rows.append({"sensitivity_id": "method_composition", "denominator_rule": "core eligible stratified by inferred method class", "eligible_count": len(central_eligible), "comparison_count": central_eligible["inferred_method_class"].nunique(), "mean_baseline_cost": central_eligible["structural_required_cost_index_s0"].mean(), "mean_scenario_cost": np.nan, "mean_cost_change": np.nan, "median_cost_change": np.nan, "spearman_rank_correlation": np.nan, "top_decile_overlap": np.nan, "status": "ok", "notes": "Detailed counts and costs are in method_version_summary."})
    return pd.DataFrame(rows).loc[:, SENSITIVITY_COLUMNS]


def build_diagnostic_bundle(
    central_properties: pd.DataFrame,
    core_scenario_path: Path,
    price_tables: PriceTables,
    *,
    transition_properties: pd.DataFrame,
    mapping_sensitivity_properties: pd.DataFrame,
) -> DiagnosticBundle:
    lad, lsoa = build_eligibility_summaries(central_properties)
    return DiagnosticBundle(
        lad_eligibility_summary=lad,
        lsoa_eligibility_summary=lsoa,
        method_version_summary=build_method_version_summary(central_properties),
        service_mapping_summary=build_service_mapping_summary(central_properties),
        component_bridge_diagnostics=build_component_bridge_diagnostics(central_properties),
        scenario_engine_diagnostics=build_scenario_engine_diagnostics(core_scenario_path),
        sample_sensitivity_summary=build_sample_sensitivity_summary(
            central_properties,
            core_scenario_path,
            price_tables,
            transition_properties=transition_properties,
            mapping_sensitivity_properties=mapping_sensitivity_properties,
        ),
    )
