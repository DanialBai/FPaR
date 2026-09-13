"""Aggregate-only publication pipeline for dynamic stress-response diagnostics."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
from typing import Iterable
import uuid

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

from income_distribution_mqd import component_arrays

from .config import (
    BASELINE_BAND_ORDER,
    BURDEN_THRESHOLD,
    CORE_COUNT,
    DESIGN_PATH,
    DESIGN_SHA256,
    DISPLAY_SCENARIOS,
    EXPECTED_FIRST_CROSSING_COUNTS,
    EXPECTED_HIDDEN_COUNTS,
    FIRST_CROSSING_ORDER,
    INTERPRETATION_LIMITS,
    OUTPUT_ROOT,
    PACKAGE_VERSION,
    PLAN_PATH,
    PLAN_SHA256,
    STANDING_GRID_GBP,
    UNIT_PRICE_GRID,
)
from .engine import (
    assign_baseline_bands,
    assign_equal_count_quintiles,
    burden_metrics,
    first_crossing_stage,
    headroom_category,
    price_headroom,
)
from .inputs import DynamicInputs, load_core_inputs, resolve_inputs, sha256_file


PUBLIC_ARTIFACTS = (
    "headline_summary",
    "scenario_response_by_group",
    "first_crossing_by_group",
    "baseline_to_s3_transition",
    "rank_persistence",
    "lsoa_crisis_reach",
    "lsoa_crisis_reach_summary",
    "hidden_pathway_decomposition",
    "classified_area_population_context",
    "unit_price_response_by_group",
    "standing_charge_response_by_group",
    "structural_headroom_by_group",
    "structural_headroom_distribution",
)


def _ensure_unique(frame: pd.DataFrame, keys: list[str], name: str) -> None:
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{name} keys are incomplete or duplicated: {keys}")


def _epc_band(values: pd.Series) -> pd.Categorical:
    normal = values.astype("string").str.upper()
    labels = np.select(
        [normal.isin(["A", "B"]), normal.eq("C"), normal.eq("D"), normal.isin(["E", "F", "G"])],
        ["A-B", "C", "D", "E-G"],
        default="Unknown",
    )
    return pd.Categorical(labels, categories=["A-B", "C", "D", "E-G", "Unknown"], ordered=True)


def _factor_aggregate(series: pd.Series, metrics: dict[str, np.ndarray]) -> pd.DataFrame:
    categorical = series.astype("string")
    codes, levels = pd.factorize(categorical, sort=False)
    valid = codes >= 0
    if not np.any(valid):
        return pd.DataFrame(columns=["group_level", "property_count", *metrics])
    count = np.bincount(codes[valid], minlength=len(levels)).astype(np.int64)
    output: dict[str, object] = {"group_level": levels.astype(str), "property_count": count}
    for name, values in metrics.items():
        array = np.asarray(values, dtype=float)
        if len(array) != len(series) or np.any(~np.isfinite(array[valid])):
            raise ValueError(f"invalid aggregation array: {name}")
        total = np.bincount(codes[valid], weights=array[valid], minlength=len(levels))
        output[name] = total / count
    return pd.DataFrame(output)


def _aggregate_over_specs(
    base: pd.DataFrame,
    specs: dict[str, pd.Series],
    metrics: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for dimension, series in specs.items():
        summary = _factor_aggregate(series, metrics)
        summary.insert(0, "group_dimension", dimension)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def _top_mask(values: np.ndarray, property_ids: pd.Series, fraction: float) -> np.ndarray:
    frame = pd.DataFrame({"value": values, "property_id": property_ids.astype("string")})
    order = frame.sort_values(["value", "property_id"], ascending=[False, True], kind="mergesort").index
    mask = np.zeros(len(frame), dtype=bool)
    mask[order[: int(np.ceil(len(frame) * fraction))]] = True
    return mask


def prepare_property_panel(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    risk = data["risk"].copy()
    _ensure_unique(risk, ["property_id"], "primary risk")
    if len(risk) != CORE_COUNT:
        raise ValueError(f"unexpected primary core count: {len(risk)}")

    scenario = data["scenario"].copy()
    _ensure_unique(scenario, ["property_id", "scenario_id"], "scenario burden")
    scenario_counts = scenario.groupby("property_id", sort=False)["scenario_id"].nunique()
    if len(scenario_counts) != CORE_COUNT or not scenario_counts.eq(len(DISPLAY_SCENARIOS)).all():
        raise ValueError("scenario panel is not five complete S0--S4 rows per core property")
    pivots = {
        metric: scenario.pivot(index="property_id", columns="scenario_id", values=metric)
        .reindex(columns=list(DISPLAY_SCENARIOS))
        .sort_index()
        for metric in (
            "scenario_structural_required_cost_index",
            "scenario_burden_P90",
            "scenario_threshold_prob_gt_10",
            "scenario_AGaR_P90",
        )
    }

    base = risk.merge(data["baseline_cost"].drop(columns="core_scenario_eligible"), on="property_id", validate="one_to_one")
    base = base.merge(data["weights"], on="property_id", validate="one_to_one")
    base = base.merge(data["epc"], on="property_id", validate="one_to_one")
    base = base.merge(data["hidden"], on=["lsoa21cd", "ladnm"], how="left", validate="many_to_one")
    base = base.sort_values("property_id", kind="mergesort").reset_index(drop=True)
    for name, pivot in pivots.items():
        pivots[name] = pivot.reindex(base["property_id"]).reset_index(drop=True)
        if pivots[name].isna().any().any():
            raise ValueError(f"{name} pivot failed to align to the core population")

    c0 = base["structural_required_cost_index_s0"].to_numpy(float)
    q10 = base["income_q10"].to_numpy(float)
    if not np.allclose(c0 / q10, base["baseline_burden_P90"], rtol=0, atol=2e-12):
        raise ValueError("baseline cost and accepted P90 burden do not reconcile")
    if not np.allclose(
        pivots["scenario_structural_required_cost_index"]["S0"], c0, rtol=0, atol=1e-10
    ):
        raise ValueError("S0 scenario cost and accepted baseline cost do not reconcile")
    supported_weight = base["weight_mains_gas"].fillna(0).to_numpy(float) + base["weight_electricity"].fillna(0).to_numpy(float)
    if not np.allclose(supported_weight, 1.0, rtol=0, atol=1e-12):
        raise ValueError("core service weights do not sum to one")
    if not np.allclose(base["weight_unsupported"].fillna(0), 0.0, rtol=0, atol=1e-12):
        raise ValueError("core population contains unsupported service weight")

    base["baseline_burden_band"] = assign_baseline_bands(base["baseline_burden_P90"])
    base["baseline_burden_quintile"] = assign_equal_count_quintiles(
        base["baseline_burden_P90"], base["property_id"]
    )
    base["epc_band"] = _epc_band(base["current_energy_rating"])
    base["property_type_group"] = base["property_type_group"].astype("string").fillna("Unknown")
    base["tenure_proxy"] = base["tenure_group"].astype("string").fillna("Unknown")
    assessable = base["hidden_exposure_assessability_status"].ne("hidden_exposure_not_assessable")
    official = base["official_fuel_poverty_rate_2024"]
    base["official_fuel_poverty_band"] = pd.Series(pd.NA, index=base.index, dtype="string")
    base.loc[assessable, "official_fuel_poverty_band"] = "Middle local band"
    base.loc[assessable & (official <= base["official_FP_P25_threshold"]), "official_fuel_poverty_band"] = "Locally low (<=P25)"
    base.loc[assessable & (official >= base["official_FP_P75_threshold"]), "official_fuel_poverty_band"] = "Locally high (>=P75)"
    base["first_crossing_stage"] = first_crossing_stage(pivots["scenario_burden_P90"])
    base["s3_burden_band"] = assign_baseline_bands(pivots["scenario_burden_P90"]["S3"])
    return base, pivots


def group_specs(base: pd.DataFrame, *, extended: bool = True) -> dict[str, pd.Series]:
    specs = {
        "all_core": pd.Series("All core", index=base.index, dtype="string"),
        "lad": base["ladnm"],
        "baseline_burden_quintile": base["baseline_burden_quintile"],
        "baseline_burden_band": base["baseline_burden_band"],
        "official_fuel_poverty_band": base["official_fuel_poverty_band"],
        "price_carrier": base["canonical_price_carrier"],
    }
    if extended:
        specs.update(
            {
                "epc_band": base["epc_band"],
                "tenure_proxy": base["tenure_proxy"],
                "property_type": base["property_type_group"],
            }
        )
    return specs


def build_scenario_response(base: pd.DataFrame, pivots: dict[str, pd.DataFrame]) -> pd.DataFrame:
    specs = group_specs(base, extended=True)
    b0 = pivots["scenario_burden_P90"]["S0"].to_numpy(float)
    p0 = pivots["scenario_threshold_prob_gt_10"]["S0"].to_numpy(float)
    rows: list[pd.DataFrame] = []
    for scenario in DISPLAY_SCENARIOS:
        burden = pivots["scenario_burden_P90"][scenario].to_numpy(float)
        probability = pivots["scenario_threshold_prob_gt_10"][scenario].to_numpy(float)
        summary = _aggregate_over_specs(
            base,
            specs,
            {
                "mean_burden_p90": burden,
                "mean_threshold_probability": probability,
                "share_property_p90_ge_10": burden >= BURDEN_THRESHOLD,
                "mean_agar_p90_gbp": pivots["scenario_AGaR_P90"][scenario].to_numpy(float),
                "mean_burden_change_pp_vs_s0": 100.0 * (burden - b0),
                "mean_threshold_probability_change_pp_vs_s0": 100.0 * (probability - p0),
            },
        )
        summary.insert(0, "scenario_id", scenario)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def build_first_crossing(base: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dimension, series in group_specs(base, extended=False).items():
        frame = pd.DataFrame({"group_level": series.astype("string"), "stage": base["first_crossing_stage"]})
        frame = frame.dropna(subset=["group_level"])
        totals = frame.groupby("group_level", observed=True).size()
        counts = frame.groupby(["group_level", "stage"], observed=False).size()
        for (level, stage), count in counts.items():
            total = int(totals.loc[level])
            rows.append(
                {
                    "group_dimension": dimension,
                    "group_level": str(level),
                    "first_crossing_stage": str(stage),
                    "property_count": int(count),
                    "within_group_share": float(count / total),
                }
            )
    return pd.DataFrame(rows)


def build_transition(base: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    scopes = [("all_core", "All core", np.ones(len(base), dtype=bool))]
    scopes.extend(("lad", str(lad), base["ladnm"].eq(lad).to_numpy()) for lad in base["ladnm"].drop_duplicates())
    for dimension, level, mask in scopes:
        frame = base.loc[mask, ["baseline_burden_band", "s3_burden_band"]]
        counts = frame.groupby(["baseline_burden_band", "s3_burden_band"], observed=False).size()
        origin_totals = frame.groupby("baseline_burden_band", observed=False).size()
        for (origin, destination), count in counts.items():
            rows.append(
                {
                    "scope_dimension": dimension,
                    "scope_level": level,
                    "s0_burden_band": str(origin),
                    "s3_burden_band": str(destination),
                    "property_count": int(count),
                    "origin_band_share": float(count / origin_totals.loc[origin]) if origin_totals.loc[origin] else np.nan,
                    "scope_share": float(count / len(frame)),
                }
            )
    return pd.DataFrame(rows)


def build_rank_persistence(base: pd.DataFrame, pivots: dict[str, pd.DataFrame]) -> pd.DataFrame:
    baseline = pivots["scenario_burden_P90"]["S0"].to_numpy(float)
    q0 = pd.Series(base["baseline_burden_quintile"]).cat.codes.to_numpy()
    top20_0 = _top_mask(baseline, base["property_id"], 0.20)
    top10_0 = _top_mask(baseline, base["property_id"], 0.10)
    targets = {scenario: pivots["scenario_burden_P90"][scenario].to_numpy(float) for scenario in DISPLAY_SCENARIOS[1:]}
    targets["FPaR_P90"] = base["FPaR_P90"].to_numpy(float)
    rows = []
    for target_id, values in targets.items():
        qt = pd.Series(assign_equal_count_quintiles(pd.Series(values), base["property_id"])).cat.codes.to_numpy()
        top20 = _top_mask(values, base["property_id"], 0.20)
        top10 = _top_mask(values, base["property_id"], 0.10)
        shift = np.abs(qt - q0)
        rows.append(
            {
                "baseline_metric": "S0 scenario burden P90",
                "target_metric": target_id,
                "property_count": len(base),
                "spearman_rho": float(spearmanr(baseline, values).statistic),
                "kendall_tau": float(kendalltau(baseline, values).statistic),
                "pearson_r": float(pearsonr(baseline, values).statistic),
                "top_quintile_retention": float((top20_0 & top20).sum() / top20_0.sum()),
                "top_decile_retention": float((top10_0 & top10).sum() / top10_0.sum()),
                "share_changing_quintile": float((shift > 0).mean()),
                "share_moving_two_or_more_quintiles": float((shift >= 2).mean()),
            }
        )
    return pd.DataFrame(rows)


def build_lsoa_reach(
    base: pd.DataFrame, pivots: dict[str, pd.DataFrame], hidden: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = base[["lsoa21cd", "ladnm"]].copy()
    for scenario in DISPLAY_SCENARIOS:
        frame[f"mean_burden_p90_{scenario}"] = pivots["scenario_burden_P90"][scenario].to_numpy(float)
    lsoa = frame.groupby(["lsoa21cd", "ladnm"], as_index=False).mean(numeric_only=True)
    lsoa = lsoa.merge(hidden, on=["lsoa21cd", "ladnm"], validate="one_to_one")
    lsoa["first_crossing_stage"] = first_crossing_stage(
        lsoa.rename(columns={f"mean_burden_p90_{scenario}": scenario for scenario in DISPLAY_SCENARIOS})
    )
    rows: list[dict[str, object]] = []
    scopes = [("all_lsoas", "All LSOAs", np.ones(len(lsoa), dtype=bool))]
    scopes.extend(("lad", str(lad), lsoa["ladnm"].eq(lad).to_numpy()) for lad in lsoa["ladnm"].drop_duplicates())
    for dimension, level, mask in scopes:
        subset = lsoa.loc[mask]
        for scenario in DISPLAY_SCENARIOS:
            values = subset[f"mean_burden_p90_{scenario}"]
            rows.append(
                {
                    "scope_dimension": dimension,
                    "scope_level": level,
                    "scenario_id": scenario,
                    "lsoa_count": len(subset),
                    "lsoa_mean_p90_ge_10_count": int((values >= 0.10).sum()),
                    "lsoa_mean_p90_ge_20_count": int((values >= 0.20).sum()),
                    "lsoa_mean_p90_ge_10_share": float((values >= 0.10).mean()),
                }
            )
    public_columns = [
        "lsoa21cd", "ladnm", *[f"mean_burden_p90_{s}" for s in DISPLAY_SCENARIOS],
        "first_crossing_stage", "hidden_exposure_assessability_status",
        "official_fuel_poverty_rate_2024", "high_future_risk",
        "hidden_fuel_price_exposure_broad", "hidden_fuel_price_exposure_strict",
    ]
    return lsoa.loc[:, public_columns], pd.DataFrame(rows)


def build_hidden_summaries(hidden: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    broad = hidden[hidden["hidden_fuel_price_exposure_broad"].eq(True)].copy()
    pathways = (
        broad.groupby(
            ["high_baseline_component", "high_shock_uplift_component", "high_new_crossing_component"],
            dropna=False,
        )
        .size()
        .rename("lsoa_count")
        .reset_index()
    )
    pathways["share_of_broad_hidden"] = pathways["lsoa_count"] / len(broad)
    pathways["pathway_label"] = pathways.apply(
        lambda row: " + ".join(
            label
            for label, active in (
                ("high baseline", row["high_baseline_component"]),
                ("high uplift", row["high_shock_uplift_component"]),
                ("high new crossing", row["high_new_crossing_component"]),
            )
            if bool(active)
        ) or "none",
        axis=1,
    )

    masks = {
        "all_assessable": hidden["hidden_exposure_assessability_status"].ne("hidden_exposure_not_assessable"),
        "high_future_risk": hidden["high_future_risk"].eq(True),
        "broad_hidden_exposure": hidden["hidden_fuel_price_exposure_broad"].eq(True),
        "strict_hidden_exposure": hidden["hidden_fuel_price_exposure_strict"].eq(True),
    }
    population_rows = []
    for class_id, mask in masks.items():
        subset = hidden.loc[mask]
        population_rows.append(
            {
                "class_id": class_id,
                "lsoa_count": len(subset),
                "official_households_located_in_classified_lsoas": int(subset["official_fuel_poverty_households_2024"].sum()),
                "official_fuel_poor_households_located_in_classified_lsoas": int(subset["official_fuel_poor_households_2024"].sum()),
                "coverage_properties_located_in_classified_lsoas": int(subset["coverage_property_count"].sum()),
                "core_properties_located_in_classified_lsoas": int(subset["core_risk_eligible_count"].sum()),
                "interpretation": "location total only; not a count of diagnosed high-risk households",
            }
        )
    return pathways, pd.DataFrame(population_rows)


def _add_grid_deltas(frame: pd.DataFrame, value_column: str) -> pd.DataFrame:
    keys = ["perturbation_id", "group_dimension", "group_level"]
    frame = frame.sort_values([*keys, value_column], kind="mergesort").reset_index(drop=True)
    for metric, output in (
        ("mean_burden_p90", "mean_burden_increment_pp_from_previous_grid_step"),
        ("mean_threshold_probability", "mean_threshold_probability_increment_pp_from_previous_grid_step"),
    ):
        frame[output] = 100.0 * frame.groupby(keys, sort=False)[metric].diff().fillna(0.0)
        baseline = frame.groupby(keys, sort=False)[metric].transform("first")
        frame[f"{metric}_change_pp_vs_zero"] = 100.0 * (frame[metric] - baseline)
    return frame


def build_price_grids(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    c0 = base["structural_required_cost_index_s0"].to_numpy(float)
    q10 = base["income_q10"].to_numpy(float)
    component_weights, component_a, component_b, component_p = component_arrays(base)
    w_g = base["weight_mains_gas"].fillna(0).to_numpy(float)
    w_e = base["weight_electricity"].fillna(0).to_numpy(float)
    meter_e = base["electricity_meter_exposure_flag"].astype(bool).to_numpy(float)
    meter_g = base["gas_meter_exposure_flag"].astype(bool).to_numpy(float)
    specs = group_specs(base, extended=False)

    unit_rows: list[pd.DataFrame] = []
    for perturbation_id, weight in (
        ("combined_supported_unit_prices", w_e + w_g),
        ("gas_unit_price_only", w_g),
        ("electricity_unit_price_only", w_e),
    ):
        for increase in UNIT_PRICE_GRID:
            metrics = burden_metrics(
                c0 + c0 * weight * increase,
                q10,
                component_weights,
                component_a,
                component_b,
                component_p,
            )
            summary = _aggregate_over_specs(
                base,
                specs,
                {
                    "mean_burden_p90": metrics["burden_p90"],
                    "mean_threshold_probability": metrics["threshold_probability"],
                    "share_property_p90_ge_10": metrics["share_indicator_p90_ge_10"],
                    "mean_agar_p90_gbp": metrics["agar_p90_gbp"],
                },
            )
            summary.insert(0, "unit_price_increase_percent", 100.0 * increase)
            summary.insert(0, "unit_price_increase_fraction", increase)
            summary.insert(0, "perturbation_id", perturbation_id)
            unit_rows.append(summary)
    unit = _add_grid_deltas(pd.concat(unit_rows, ignore_index=True), "unit_price_increase_fraction")

    standing_rows: list[pd.DataFrame] = []
    for perturbation_id, meter_count in (
        ("all_active_regulated_meters", meter_e + meter_g),
        ("gas_meter_only", meter_g),
        ("electricity_meter_only", meter_e),
    ):
        for increment in STANDING_GRID_GBP:
            metrics = burden_metrics(
                c0 + increment * meter_count,
                q10,
                component_weights,
                component_a,
                component_b,
                component_p,
            )
            summary = _aggregate_over_specs(
                base,
                specs,
                {
                    "mean_burden_p90": metrics["burden_p90"],
                    "mean_threshold_probability": metrics["threshold_probability"],
                    "share_property_p90_ge_10": metrics["share_indicator_p90_ge_10"],
                    "mean_agar_p90_gbp": metrics["agar_p90_gbp"],
                },
            )
            summary.insert(0, "annual_increment_per_exposed_meter_gbp", increment)
            summary.insert(0, "perturbation_id", perturbation_id)
            standing_rows.append(summary)
    standing = _add_grid_deltas(
        pd.concat(standing_rows, ignore_index=True), "annual_increment_per_exposed_meter_gbp"
    )
    return unit, standing


def build_headroom(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    c0 = base["structural_required_cost_index_s0"].to_numpy(float)
    q10 = base["income_q10"].to_numpy(float)
    w_g = base["weight_mains_gas"].fillna(0).to_numpy(float)
    w_e = base["weight_electricity"].fillna(0).to_numpy(float)
    headrooms = {
        "combined_supported_unit_prices": price_headroom(c0, q10, w_e + w_g),
        "gas_unit_price_only": price_headroom(c0, q10, w_g),
        "electricity_unit_price_only": price_headroom(c0, q10, w_e),
    }
    specs = group_specs(base, extended=False)
    summary_rows: list[dict[str, object]] = []
    distribution_rows: list[dict[str, object]] = []
    for perturbation_id, values in headrooms.items():
        category = pd.Series(headroom_category(values), index=base.index)
        for dimension, groups in specs.items():
            working = pd.DataFrame({"group": groups.astype("string"), "headroom": values, "category": category})
            working = working.dropna(subset=["group"])
            for level, subset in working.groupby("group", sort=False, observed=True):
                v = subset["headroom"].to_numpy(float)
                finite = v[np.isfinite(v)]
                positive = finite[finite > 0]
                summary_rows.append(
                    {
                        "perturbation_id": perturbation_id,
                        "group_dimension": dimension,
                        "group_level": str(level),
                        "property_count": len(subset),
                        "share_already_at_or_above_10": float((v <= 0).mean()),
                        "share_crossing_by_plus_10_percent": float((v <= 0.10).mean()),
                        "share_crossing_by_plus_50_percent": float((v <= 0.50).mean()),
                        "share_crossing_by_plus_100_percent": float((v <= 1.00).mean()),
                        "share_crossing_by_plus_200_percent": float((v <= 2.00).mean()),
                        "median_positive_headroom_fraction": float(np.median(positive)) if len(positive) else np.nan,
                        "p25_positive_headroom_fraction": float(np.quantile(positive, 0.25)) if len(positive) else np.nan,
                        "p75_positive_headroom_fraction": float(np.quantile(positive, 0.75)) if len(positive) else np.nan,
                        "unexposed_or_zero_cost_share": float((~np.isfinite(v)).mean()),
                    }
                )
                counts = subset.groupby("category", observed=False).size()
                for headroom_band, count in counts.items():
                    distribution_rows.append(
                        {
                            "perturbation_id": perturbation_id,
                            "group_dimension": dimension,
                            "group_level": str(level),
                            "headroom_band": str(headroom_band),
                            "property_count": int(count),
                            "within_group_share": float(count / len(subset)),
                        }
                    )
    return pd.DataFrame(summary_rows), pd.DataFrame(distribution_rows)


def build_headline(
    base: pd.DataFrame,
    first: pd.DataFrame,
    transition: pd.DataFrame,
    rank: pd.DataFrame,
    hidden: pd.DataFrame,
) -> pd.DataFrame:
    all_first = first[first["group_dimension"].eq("all_core")].set_index("first_crossing_stage")
    all_transition = transition[transition["scope_dimension"].eq("all_core")]
    below10_to_s3 = int(
        all_transition[
            all_transition["s0_burden_band"].isin(["<5%", "5-<10%"])
            & all_transition["s3_burden_band"].isin(["10-<20%", ">=20%"])
        ]["property_count"].sum()
    )
    below10 = int(base["baseline_burden_P90"].lt(0.10).sum())
    s3_rank = rank.set_index("target_metric").loc["S3"]
    high_count = int(hidden["high_future_risk"].eq(True).sum())
    broad_count = int(hidden["hidden_fuel_price_exposure_broad"].eq(True).sum())
    return pd.DataFrame(
        [
            {
                "core_property_income_opportunities": len(base),
                "already_at_or_above_10_at_s0": int(all_first.loc["already_at_S0", "property_count"]),
                "first_crossing_at_s1": int(all_first.loc["first_at_S1", "property_count"]),
                "first_crossing_at_s2": int(all_first.loc["first_at_S2", "property_count"]),
                "first_crossing_at_s3": int(all_first.loc["first_at_S3", "property_count"]),
                "below_threshold_through_s3": int(all_first.loc["below_through_S3", "property_count"]),
                "baseline_below_10_count": below10,
                "baseline_below_10_crossing_by_s3_count": below10_to_s3,
                "baseline_below_10_crossing_by_s3_share": below10_to_s3 / below10,
                "s0_s3_spearman_rho": float(s3_rank["spearman_rho"]),
                "s0_top_quintile_retained_at_s3": float(s3_rank["top_quintile_retention"]),
                "high_fpar_lsoa_count": high_count,
                "high_fpar_outside_high_official_fp_lsoa_count": broad_count,
                "share_high_fpar_lsoas_outside_high_official_fp": broad_count / high_count,
                "interpretation": "counts are property--income exposure opportunities unless explicitly labelled LSOA",
            }
        ]
    )


def build_production_qa(
    base: pd.DataFrame,
    pivots: dict[str, pd.DataFrame],
    frames: dict[str, pd.DataFrame],
    inputs: DynamicInputs,
) -> pd.DataFrame:
    first_all = frames["first_crossing_by_group"].query("group_dimension == 'all_core'")
    first_counts = first_all.set_index("first_crossing_stage")["property_count"].to_dict()
    unit = frames["unit_price_response_by_group"]
    combined_all = unit.query("perturbation_id == 'combined_supported_unit_prices' and group_dimension == 'all_core'")
    monotone_unit = bool(
        combined_all.sort_values("unit_price_increase_fraction")[
            ["mean_burden_p90", "mean_threshold_probability", "share_property_p90_ge_10", "mean_agar_p90_gbp"]
        ].diff().iloc[1:].ge(-1e-12).all().all()
    )
    baseline_scenario = frames["scenario_response_by_group"].query(
        "scenario_id == 'S0' and group_dimension == 'all_core'"
    ).iloc[0]
    zero_grid = combined_all.loc[combined_all["unit_price_increase_fraction"].eq(0)].iloc[0]
    public_safe = all(
        "property_id" not in frame.columns and not any("address" in str(column).lower() for column in frame.columns)
        for frame in frames.values()
    )
    scenario_values = pivots["scenario_burden_P90"].loc[:, ["S0", "S1", "S2", "S3"]].to_numpy(float)
    checks = [
        ("upstream_layer_count", len(inputs.layers) == 4, len(inputs.layers)),
        (
            "mqd_income_distribution_contract",
            set(base["income_distribution_family"].astype(str)) == {"dagum"}
            and set(pd.to_numeric(base["income_component_count"], errors="coerce").dropna().astype(int)).issubset({1, 2}),
            {
                "families": sorted(set(base["income_distribution_family"].astype(str))),
                "component_counts": sorted(set(pd.to_numeric(base["income_component_count"], errors="coerce").dropna().astype(int))),
            },
        ),
        ("core_property_count", len(base) == CORE_COUNT, len(base)),
        ("core_property_ids_unique", base["property_id"].is_unique, base["property_id"].nunique()),
        ("s0_s3_monotone_property_burden", bool((np.diff(scenario_values, axis=1) >= -1e-12).all()), int((np.diff(scenario_values, axis=1) < -1e-12).sum())),
        ("first_crossing_partition", int(first_all["property_count"].sum()) == CORE_COUNT, int(first_all["property_count"].sum())),
        ("first_crossing_already_s0", first_counts.get("already_at_S0") == EXPECTED_FIRST_CROSSING_COUNTS["already_at_S0"], first_counts.get("already_at_S0")),
        ("first_crossing_s1", first_counts.get("first_at_S1") == EXPECTED_FIRST_CROSSING_COUNTS["first_at_S1"], first_counts.get("first_at_S1")),
        ("first_crossing_s2", first_counts.get("first_at_S2") == EXPECTED_FIRST_CROSSING_COUNTS["first_at_S2"], first_counts.get("first_at_S2")),
        ("first_crossing_s3", first_counts.get("first_at_S3") == EXPECTED_FIRST_CROSSING_COUNTS["first_at_S3"], first_counts.get("first_at_S3")),
        ("below_through_s3", first_counts.get("below_through_S3") == EXPECTED_FIRST_CROSSING_COUNTS["below_through_S3"], first_counts.get("below_through_S3")),
        ("price_grid_zero_reconciles_s0_burden", abs(float(zero_grid["mean_burden_p90"]) - float(baseline_scenario["mean_burden_p90"])) < 1e-12, float(zero_grid["mean_burden_p90"])),
        ("price_grid_zero_reconciles_s0_probability", abs(float(zero_grid["mean_threshold_probability"]) - float(baseline_scenario["mean_threshold_probability"])) < 1e-12, float(zero_grid["mean_threshold_probability"])),
        ("combined_price_grid_monotone", monotone_unit, "all-core means"),
        ("high_fpar_lsoa_count", int(data_bool_sum(frames["classified_area_population_context"], "high_future_risk")) == EXPECTED_HIDDEN_COUNTS["high_future_risk"], int(data_bool_sum(frames["classified_area_population_context"], "high_future_risk"))),
        ("broad_hidden_lsoa_count", int(data_bool_sum(frames["classified_area_population_context"], "broad_hidden_exposure")) == EXPECTED_HIDDEN_COUNTS["broad_hidden_exposure"], int(data_bool_sum(frames["classified_area_population_context"], "broad_hidden_exposure"))),
        ("strict_hidden_lsoa_count", int(data_bool_sum(frames["classified_area_population_context"], "strict_hidden_exposure")) == EXPECTED_HIDDEN_COUNTS["strict_hidden_exposure"], int(data_bool_sum(frames["classified_area_population_context"], "strict_hidden_exposure"))),
        ("public_outputs_aggregate_or_lsoa_only", public_safe, len(frames)),
        ("public_artifact_contract", set(frames) == set(PUBLIC_ARTIFACTS), sorted(frames)),
    ]
    qa = pd.DataFrame(checks, columns=["check_id", "pass", "observed"])
    qa["status"] = np.where(qa["pass"], "PASS", "FAIL")
    return qa


def data_bool_sum(population: pd.DataFrame, class_id: str) -> int:
    row = population.loc[population["class_id"].eq(class_id), "lsoa_count"]
    return int(row.iloc[0]) if len(row) == 1 else -1


def _write_frames(run_dir: Path, frames: dict[str, pd.DataFrame]) -> list[Path]:
    analytical = run_dir / "analytical"
    analytical.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for name, frame in frames.items():
        csv_path = analytical / f"{name}.csv"
        parquet_path = analytical / f"{name}.parquet"
        frame.to_csv(csv_path, index=False, lineterminator="\n")
        frame.to_parquet(parquet_path, index=False, compression="zstd")
        outputs.extend([csv_path, parquet_path])
    return outputs


def _data_dictionary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for artifact, frame in sorted(frames.items()):
        for column in frame.columns:
            rows.append(
                {
                    "artifact": artifact,
                    "column": column,
                    "dtype": str(frame[column].dtype),
                    "population_scope": "aggregate or privacy-safe LSOA",
                    "interpretation": "see the 2026-09-04 MQD income-risk rebuild design",
                }
            )
    return pd.DataFrame(rows)


def _manifest(
    run_id: str,
    run_dir: Path,
    inputs: DynamicInputs,
    outputs: Iterable[Path],
    production_qa: pd.DataFrame,
    independent_qa: pd.DataFrame,
) -> dict:
    return {
        "package": "six_area_dynamic_stress_response_v2",
        "package_version": PACKAGE_VERSION,
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "design": DESIGN_PATH.relative_to(Path(__file__).resolve().parents[2]).as_posix(),
        "design_sha256": DESIGN_SHA256,
        "plan": PLAN_PATH.relative_to(Path(__file__).resolve().parents[2]).as_posix(),
        "plan_sha256": PLAN_SHA256,
        "upstream_inputs": {
            name: {
                "run_id": layer.pointer["run_id"],
                "resolution": layer.resolution,
                "pointer_sha256": sha256_file(layer.pointer_path) if layer.pointer_path else None,
                "manifest_sha256": layer.manifest_sha256,
            }
            for name, layer in inputs.layers.items()
        },
        "source_files": {
            name: {"path": path.relative_to(Path(__file__).resolve().parents[2]).as_posix(), "sha256": sha256_file(path)}
            for name, path in inputs.paths.items()
        },
        "outputs": {
            path.relative_to(run_dir).as_posix(): {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in outputs
        },
        "qa": {
            "production_pass": int(production_qa["status"].eq("PASS").sum()),
            "production_fail": int(production_qa["status"].eq("FAIL").sum()),
            "independent_pass": int(independent_qa["status"].eq("PASS").sum()),
            "independent_fail": int(independent_qa["status"].eq("FAIL").sum()),
        },
        "interpretation_limits": list(INTERPRETATION_LIMITS),
    }


def run_pipeline(
    run_id: str,
    *,
    output_root: Path = OUTPUT_ROOT,
    promote: bool = False,
) -> Path:
    if sha256_file(DESIGN_PATH) != DESIGN_SHA256:
        raise RuntimeError("MQD rebuild design hash changed")
    if sha256_file(PLAN_PATH) != PLAN_SHA256:
        raise RuntimeError("MQD rebuild plan hash changed")
    output_root = Path(output_root).resolve()
    final_dir = output_root / f"run_{run_id}"
    temp_dir = output_root / f".tmp_run_{run_id}"
    if final_dir.exists() or temp_dir.exists():
        raise FileExistsError(f"run target already exists: {final_dir} or {temp_dir}")
    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir()

    inputs = resolve_inputs()
    data = load_core_inputs(inputs)
    base, pivots = prepare_property_panel(data)
    scenario_response = build_scenario_response(base, pivots)
    first = build_first_crossing(base)
    transition = build_transition(base)
    rank = build_rank_persistence(base, pivots)
    lsoa, lsoa_summary = build_lsoa_reach(base, pivots, data["hidden"])
    pathways, population = build_hidden_summaries(data["hidden"])
    unit_grid, standing_grid = build_price_grids(base)
    headroom, headroom_distribution = build_headroom(base)
    frames = {
        "scenario_response_by_group": scenario_response,
        "first_crossing_by_group": first,
        "baseline_to_s3_transition": transition,
        "rank_persistence": rank,
        "lsoa_crisis_reach": lsoa,
        "lsoa_crisis_reach_summary": lsoa_summary,
        "hidden_pathway_decomposition": pathways,
        "classified_area_population_context": population,
        "unit_price_response_by_group": unit_grid,
        "standing_charge_response_by_group": standing_grid,
        "structural_headroom_by_group": headroom,
        "structural_headroom_distribution": headroom_distribution,
    }
    frames["headline_summary"] = build_headline(base, first, transition, rank, data["hidden"])
    frames = {name: frames[name] for name in PUBLIC_ARTIFACTS}
    production_qa = build_production_qa(base, pivots, frames, inputs)
    if production_qa["status"].eq("FAIL").any():
        raise RuntimeError("production QA failed:\n" + production_qa.query("status == 'FAIL'").to_string(index=False))

    outputs = _write_frames(temp_dir, frames)
    qa_dir = temp_dir / "qa"
    qa_dir.mkdir()
    production_path = qa_dir / "production_qa.csv"
    production_qa.to_csv(production_path, index=False, lineterminator="\n")
    dictionary_path = qa_dir / "data_dictionary.csv"
    _data_dictionary(frames).to_csv(dictionary_path, index=False, lineterminator="\n")
    outputs.extend([production_path, dictionary_path])

    from .independent import validate_independently

    independent_qa = validate_independently(temp_dir, inputs=inputs)
    independent_path = qa_dir / "independent_validation_summary.csv"
    independent_qa.to_csv(independent_path, index=False, lineterminator="\n")
    outputs.append(independent_path)
    if independent_qa["status"].eq("FAIL").any():
        raise RuntimeError("independent QA failed:\n" + independent_qa.query("status == 'FAIL'").to_string(index=False))

    manifest = _manifest(run_id, temp_dir, inputs, outputs, production_qa, independent_qa)
    manifest_path = qa_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp_dir.rename(final_dir)

    if promote:
        pointer = {
            "run_id": run_id,
            "relative_path": final_dir.name,
            "qa_status": "PASS",
            "run_manifest_sha256": sha256_file(final_dir / "qa/run_manifest.json"),
            "promoted_utc": datetime.now(timezone.utc).isoformat(),
        }
        pointer_path = output_root / "canonical_run.json"
        temporary_pointer = output_root / ".canonical_run.json.tmp"
        temporary_pointer.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
        temporary_pointer.replace(pointer_path)
    return final_dir


def promote_existing_run(
    run_id: str, *, output_root: Path = OUTPUT_ROOT
) -> Path:
    """Promote a completed immutable run after canonical-input validation."""
    output_root = Path(output_root).resolve()
    run_dir = output_root / f"run_{run_id}"
    if not run_dir.is_dir() or run_dir.is_symlink():
        raise FileNotFoundError(run_dir)
    manifest = run_dir / "qa" / "run_manifest.json"
    if not manifest.is_file() or manifest.is_symlink():
        raise RuntimeError("candidate run manifest is missing or unsafe")
    production = pd.read_csv(run_dir / "qa" / "production_qa.csv")
    if production["status"].eq("FAIL").any():
        raise RuntimeError("cannot promote a run with failed production QA")
    from .independent import validate_independently

    independent = validate_independently(run_dir, require_manifest=True)
    if independent["status"].eq("FAIL").any():
        raise RuntimeError("cannot promote a run with failed independent QA")
    pointer = {
        "run_id": run_id,
        "relative_path": run_dir.name,
        "qa_status": "PASS",
        "run_manifest_sha256": sha256_file(manifest),
        "promoted_utc": datetime.now(timezone.utc).isoformat(),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    pointer_path = output_root / "canonical_run.json"
    if pointer_path.is_symlink():
        raise RuntimeError("canonical pointer must not be a symbolic link")
    previous = pointer_path.read_bytes() if pointer_path.exists() else None
    temporary = output_root / f".canonical_run.{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
        temporary.replace(pointer_path)
        observed = json.loads(pointer_path.read_text(encoding="utf-8"))
        if observed != pointer or sha256_file(manifest) != pointer["run_manifest_sha256"]:
            raise RuntimeError("post-pointer identity check failed")
        post = validate_independently(run_dir, require_manifest=True)
        if post["status"].eq("FAIL").any():
            raise RuntimeError("post-pointer independent validation failed")
    except BaseException:
        if previous is None:
            if pointer_path.is_file() and not pointer_path.is_symlink():
                pointer_path.unlink()
        else:
            rollback = output_root / f".canonical_run.rollback.{uuid.uuid4().hex}.tmp"
            rollback.write_bytes(previous)
            rollback.replace(pointer_path)
        raise
    finally:
        if temporary.exists():
            temporary.unlink()
    return run_dir
