"""Validated aggregate pipeline for the six-area parametric price response."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from income_distribution_mqd import component_arrays, mixture_cdf

from six_area_hidden_fuel_price_exposure.constructs import (
    add_hidden_exposure_constructs,
)
from .config import (
    BURDEN_THRESHOLD, CORE_COUNT, DESIGN_PATH, DESIGN_SHA256,
    ELECTRICITY_MULTIPLIERS, EXPECTED_EQUAL_WEIGHT_COUNTS, GAS_MULTIPLIERS,
    INTERPRETATION_LIMITS, OUTPUT_ROOT, PACKAGE_VERSION, PLAN_PATH,
    PLAN_SHA256, PROPORTIONAL_MULTIPLIERS, PUBLIC_ARTIFACTS,
    STANDING_INCREMENT_SLICES_GBP, WEIGHT_SCHEMES,
)
from .engine import (
    aggregate_lsoa_critical_multipliers, boolean_jaccard, parametric_cost,
    vectorised_mixture_burden_quantile,
)
from .inputs import ParametricInputs, load_inputs, resolve_inputs, sha256_file


SCENARIOS = ("S1", "S2", "S3")
SURFACE_METRICS = (
    "mean_burden_p90", "mean_threshold_probability",
    "share_property_p90_ge_10", "mean_agar_p90_gbp",
)


def _ensure_unique(frame: pd.DataFrame, keys: list[str], name: str) -> None:
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{name} keys are incomplete or duplicated: {keys}")


def prepare_property_panel(
    data: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Align the accepted central core and complete S1--S3 cost matrix."""
    risk = data["risk"].copy()
    _ensure_unique(risk, ["property_id"], "central risk")
    if len(risk) != CORE_COUNT:
        raise ValueError(f"unexpected central core count: {len(risk)}")
    baseline = data["baseline"].drop(columns="core_scenario_eligible").copy()
    weights = data["weights"].copy()
    _ensure_unique(baseline, ["property_id"], "baseline cost")
    _ensure_unique(weights, ["property_id"], "service weights")
    scenario = data["scenario"].copy()
    _ensure_unique(scenario, ["property_id", "scenario_id"], "scenario cost")
    complete = scenario.groupby("property_id", sort=False)["scenario_id"].nunique()
    if len(complete) != CORE_COUNT or not complete.eq(len(SCENARIOS)).all():
        raise ValueError("S1--S3 scenario cost panel is incomplete")
    pivot = scenario.pivot(
        index="property_id", columns="scenario_id",
        values="scenario_structural_required_cost_index",
    ).reindex(columns=list(SCENARIOS))
    base = risk.merge(baseline, on="property_id", validate="one_to_one")
    base = base.merge(weights, on="property_id", validate="one_to_one")
    base = base.sort_values("property_id", kind="mergesort").reset_index(drop=True)
    scenario_costs = pivot.reindex(base["property_id"]).to_numpy(float)
    if np.any(~np.isfinite(scenario_costs)) or np.any(scenario_costs < 0):
        raise ValueError("aligned S1--S3 costs must be finite and non-negative")
    c0 = base["structural_required_cost_index_s0"].to_numpy(float)
    q10 = base["income_q10"].to_numpy(float)
    if not np.allclose(c0 / q10, base["baseline_burden_P90"], rtol=0, atol=2e-12):
        raise ValueError("accepted S0 cost and P90 burden do not reconcile")
    supported = (
        base["weight_mains_gas"].fillna(0).to_numpy(float)
        + base["weight_electricity"].fillna(0).to_numpy(float)
    )
    if not np.allclose(supported, 1.0, rtol=0, atol=1e-12):
        raise ValueError("core gas and electricity weights do not sum to one")
    if not np.allclose(
        base["weight_unsupported"].fillna(0).to_numpy(float), 0.0, rtol=0, atol=1e-12
    ):
        raise ValueError("central core contains unsupported service weight")
    for column in ("gas_meter_exposure_flag", "electricity_meter_exposure_flag"):
        if base[column].isna().any():
            raise ValueError(f"central core has missing meter exposure: {column}")
    base["active_regulated_meter_count"] = (
        base["gas_meter_exposure_flag"].astype(int)
        + base["electricity_meter_exposure_flag"].astype(int)
    )
    return base, scenario_costs


def _property_metrics(
    base: pd.DataFrame,
    cost: np.ndarray,
    *,
    income_components: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    cost = np.asarray(cost, dtype=float)
    q10 = base["income_q10"].to_numpy(float)
    components = income_components or component_arrays(base)
    burden = cost / q10
    probability = np.asarray(
        mixture_cdf(cost / BURDEN_THRESHOLD, *components), dtype=float
    )
    return {
        "mean_burden_p90": burden,
        "mean_threshold_probability": probability,
        "share_property_p90_ge_10": burden >= BURDEN_THRESHOLD,
        "mean_agar_p90_gbp": np.maximum(0.0, cost - BURDEN_THRESHOLD * q10),
    }


def _scope_registry(base: pd.DataFrame) -> dict[str, object]:
    lad_table = (
        base[["ladcd", "ladnm"]].drop_duplicates()
        .sort_values(["ladnm", "ladcd"], kind="mergesort").reset_index(drop=True)
    )
    if len(lad_table) != 6:
        raise ValueError(f"expected six LADs, found {len(lad_table)}")
    lookup = dict(zip(lad_table["ladcd"], range(len(lad_table))))
    codes = base["ladcd"].map(lookup).to_numpy(int)
    counts = np.bincount(codes, minlength=len(lad_table)).astype(np.int64)
    return {"lad_table": lad_table, "codes": codes, "counts": counts}


def _aggregate_scopes(
    base: pd.DataFrame, metrics: dict[str, np.ndarray], registry: dict[str, object]
) -> list[dict[str, object]]:
    lad_table = registry["lad_table"]
    codes = registry["codes"]
    counts = registry["counts"]
    by_lad = {}
    for name, values in metrics.items():
        array = np.asarray(values, dtype=float)
        if len(array) != len(base) or np.any(~np.isfinite(array)):
            raise ValueError(f"invalid property metric: {name}")
        by_lad[name] = np.bincount(
            codes, weights=array, minlength=len(lad_table)
        ) / counts
    rows = []
    for position, lad in lad_table.iterrows():
        row = {
            "scope_dimension": "lad", "scope_level": str(lad["ladnm"]),
            "ladcd": str(lad["ladcd"]), "property_count": int(counts[position]),
            "lad_count": 1, "aggregation": "within-LAD property mean",
        }
        row.update({name: float(values[position]) for name, values in by_lad.items()})
        rows.append(row)
    equal = {
        "scope_dimension": "equal_lad", "scope_level": "Equal-LAD mean",
        "ladcd": pd.NA, "property_count": int(len(base)), "lad_count": 6,
        "aggregation": "arithmetic mean of six LAD estimates",
    }
    equal.update({name: float(values.mean()) for name, values in by_lad.items()})
    rows.append(equal)
    pooled = {
        "scope_dimension": "all_core", "scope_level": "All core",
        "ladcd": pd.NA, "property_count": int(len(base)), "lad_count": 6,
        "aggregation": "property-weighted six-area mean",
    }
    pooled.update({name: float(np.mean(values)) for name, values in metrics.items()})
    rows.append(pooled)
    return rows


def build_parametric_surface(base: pd.DataFrame) -> pd.DataFrame:
    registry = _scope_registry(base)
    income_components = component_arrays(base)
    c0 = base["structural_required_cost_index_s0"].to_numpy(float)
    wg = base["weight_mains_gas"].to_numpy(float)
    we = base["weight_electricity"].to_numpy(float)
    meters = base["active_regulated_meter_count"].to_numpy(float)
    rows = []
    for standing in STANDING_INCREMENT_SLICES_GBP:
        for gas in GAS_MULTIPLIERS:
            for electricity in ELECTRICITY_MULTIPLIERS:
                cost = parametric_cost(
                    c0, wg, we, gas_multiplier=gas,
                    electricity_multiplier=electricity,
                    active_meter_count=meters,
                    annual_increment_per_meter_gbp=standing,
                )
                for row in _aggregate_scopes(
                    base,
                    _property_metrics(
                        base, cost, income_components=income_components
                    ),
                    registry,
                ):
                    row.update({
                        "gas_unit_price_multiplier": float(gas),
                        "electricity_unit_price_multiplier": float(electricity),
                        "annual_standing_increment_per_active_meter_gbp": float(standing),
                    })
                    rows.append(row)
    columns = [
        "gas_unit_price_multiplier", "electricity_unit_price_multiplier",
        "annual_standing_increment_per_active_meter_gbp", "scope_dimension",
        "scope_level", "ladcd", "property_count", "lad_count", "aggregation",
        *SURFACE_METRICS,
    ]
    return pd.DataFrame(rows).loc[:, columns]


def build_proportional_benchmark(
    base: pd.DataFrame, dynamic_unit: pd.DataFrame
) -> pd.DataFrame:
    registry = _scope_registry(base)
    income_components = component_arrays(base)
    c0 = base["structural_required_cost_index_s0"].to_numpy(float)
    accepted = dynamic_unit.loc[
        dynamic_unit["perturbation_id"].eq("combined_supported_unit_prices")
        & dynamic_unit["group_dimension"].isin(["all_core", "lad"]),
        ["unit_price_increase_fraction", "group_dimension", "group_level",
         *SURFACE_METRICS],
    ].copy()
    accepted["common_unit_price_multiplier"] = (
        1.0 + accepted["unit_price_increase_fraction"]
    ).round(10)
    accepted = accepted.drop(columns="unit_price_increase_fraction").rename(
        columns={
            "group_dimension": "scope_dimension",
            "group_level": "scope_level",
            **{name: f"accepted_dynamic_{name}" for name in SURFACE_METRICS},
        }
    )
    rows = []
    for multiplier in PROPORTIONAL_MULTIPLIERS:
        metrics = _property_metrics(
            base,
            c0 * float(multiplier),
            income_components=income_components,
        )
        for row in _aggregate_scopes(base, metrics, registry):
            row.update({
                "common_unit_price_multiplier": float(multiplier),
                "exact_cost_scaling_identity": True,
                "exact_property_rank_invariance": True,
                "baseline_cdf_equivalent_threshold":
                    BURDEN_THRESHOLD / float(multiplier),
            })
            rows.append(row)
    result = pd.DataFrame(rows).merge(
        accepted,
        on=["common_unit_price_multiplier", "scope_dimension", "scope_level"],
        how="left", validate="many_to_one",
    )
    for name in SURFACE_METRICS:
        result[f"difference_vs_accepted_dynamic_{name}"] = (
            result[name] - result[f"accepted_dynamic_{name}"]
        )
    return result


def build_critical_multipliers(base: pd.DataFrame) -> pd.DataFrame:
    critical_input = base.rename(
        columns={"baseline_burden_P90": "baseline_burden_p90"}
    )
    result = aggregate_lsoa_critical_multipliers(critical_input)
    result["threshold"] = BURDEN_THRESHOLD
    result["interpretation"] = (
        "structural unit-price threshold; not adaptive capacity or resilience"
    )
    return result


def build_historical_coordinates(
    common_price: pd.DataFrame, base: pd.DataFrame
) -> pd.DataFrame:
    price = common_price.loc[
        common_price["payment_method"].eq("Direct Debit")
        & common_price["row_role"].isin(["common_reference", "lad_contribution"])
        & common_price["fuel"].isin(["gas", "electricity"])
    ].copy()
    price["coordinate_key"] = np.where(
        price["row_role"].eq("common_reference"),
        "COMMON_REFERENCE", price["ladcd"].astype("string"),
    )
    keys = ["row_role", "coordinate_key", "scenario_id"]
    metadata = price.groupby(keys, as_index=False).agg(
        scenario_label=("scenario_label", "first"),
        scenario_role=("scenario_role", "first"),
        reference_period=("reference_period", "first"),
    )
    unit = price.pivot(
        index=keys, columns="fuel", values="unit_rate_p_per_kwh_inc_vat"
    ).reset_index().rename(columns={
        "gas": "gas_unit_rate_p_per_kwh",
        "electricity": "electricity_unit_rate_p_per_kwh",
    })
    standing = price.pivot(
        index=keys, columns="fuel", values="standing_p_per_day_inc_vat"
    ).reset_index().rename(columns={
        "gas": "gas_standing_p_per_day",
        "electricity": "electricity_standing_p_per_day",
    })
    result = metadata.merge(unit, on=keys, validate="one_to_one").merge(
        standing, on=keys, validate="one_to_one"
    )
    s0_columns = [
        "gas_unit_rate_p_per_kwh", "electricity_unit_rate_p_per_kwh",
        "gas_standing_p_per_day", "electricity_standing_p_per_day",
    ]
    s0 = result.loc[
        result["scenario_id"].eq("S0"), keys[:2] + s0_columns
    ].rename(columns={column: f"s0_{column}" for column in s0_columns})
    result = result.merge(s0, on=keys[:2], validate="many_to_one")
    result["gas_unit_price_multiplier"] = (
        result["gas_unit_rate_p_per_kwh"] / result["s0_gas_unit_rate_p_per_kwh"]
    )
    result["electricity_unit_price_multiplier"] = (
        result["electricity_unit_rate_p_per_kwh"]
        / result["s0_electricity_unit_rate_p_per_kwh"]
    )
    result["gas_standing_delta_annual_gbp"] = (
        result["gas_standing_p_per_day"] - result["s0_gas_standing_p_per_day"]
    ) * 365.0 / 100.0
    result["electricity_standing_delta_annual_gbp"] = (
        result["electricity_standing_p_per_day"]
        - result["s0_electricity_standing_p_per_day"]
    ) * 365.0 / 100.0
    result["ladcd"] = result["coordinate_key"].mask(
        result["coordinate_key"].eq("COMMON_REFERENCE"), pd.NA
    )
    lad_names = base[["ladcd", "ladnm"]].drop_duplicates()
    result = result.merge(lad_names, on="ladcd", how="left", validate="many_to_one")
    result["coordinate_scope"] = result["row_role"].map({
        "common_reference": "six-LAD equal-weight common reference",
        "lad_contribution": "locked LAD contribution",
    })
    result["scope_level"] = result["ladnm"].fillna("Six-LAD common reference")
    result["historical_anchor_not_validation"] = True
    columns = [
        "coordinate_scope", "scope_level", "ladcd", "scenario_id",
        "scenario_label", "scenario_role", "reference_period",
        "gas_unit_rate_p_per_kwh", "electricity_unit_rate_p_per_kwh",
        "gas_unit_price_multiplier", "electricity_unit_price_multiplier",
        "gas_standing_p_per_day", "electricity_standing_p_per_day",
        "gas_standing_delta_annual_gbp",
        "electricity_standing_delta_annual_gbp",
        "historical_anchor_not_validation",
    ]
    return result.loc[:, columns].sort_values(
        ["coordinate_scope", "scope_level", "scenario_id"], kind="mergesort"
    ).reset_index(drop=True)


def _aggregate_fpar_to_hidden(
    base: pd.DataFrame, property_fpar: np.ndarray, hidden: pd.DataFrame
) -> pd.DataFrame:
    means = (
        pd.DataFrame({
            "lsoa21cd": base["lsoa21cd"].to_numpy(),
            "mean_property_FPaR_P90_core_eligible": property_fpar,
        })
        .groupby("lsoa21cd", as_index=False)[
            "mean_property_FPaR_P90_core_eligible"
        ].mean()
    )
    seed_columns = [
        "lsoa21cd", "ladcd", "ladnm", "official_fuel_poverty_rate_2024",
        "hidden_exposure_assessability_status",
    ]
    seed = hidden.loc[:, seed_columns].merge(
        means, on="lsoa21cd", how="left", validate="one_to_one"
    )
    assessable = seed["hidden_exposure_assessability_status"].ne(
        "hidden_exposure_not_assessable"
    )
    if seed.loc[
        assessable, "mean_property_FPaR_P90_core_eligible"
    ].isna().any():
        raise ValueError("an assessable LSOA lacks a scenario-weight FPaR mean")
    return add_hidden_exposure_constructs(seed)


def build_fpar_weight_sensitivity(
    base: pd.DataFrame, scenario_costs: np.ndarray, hidden: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    component_weight, component_a, component_b, component_p = component_arrays(base)
    q10 = base["income_q10"].to_numpy(float)
    central_property = base["FPaR_P90"].to_numpy(float)
    variants = {}
    max_equal_difference = np.nan
    lsoa_rows = []
    for scheme, weights in WEIGHT_SCHEMES.items():
        property_fpar = vectorised_mixture_burden_quantile(
            scenario_costs,
            component_weight,
            component_a,
            component_b,
            component_p,
            scenario_weights=weights,
            income_lower_quantile=q10,
            quantile=0.90,
        )
        if scheme == "equal_weight":
            max_equal_difference = float(
                np.max(np.abs(property_fpar - central_property))
            )
        classified = _aggregate_fpar_to_hidden(
            base, property_fpar, hidden
        )
        variants[scheme] = classified
        public = classified.loc[:, [
            "lsoa21cd", "ladcd", "ladnm",
            "mean_property_FPaR_P90_core_eligible", "risk_P75_threshold",
            "high_future_risk", "hidden_fuel_price_exposure_broad",
            "hidden_fuel_price_exposure_strict",
            "hidden_exposure_assessability_status",
        ]].copy()
        public.insert(0, "scenario_weight_scheme", scheme)
        public.insert(1, "weight_s1", weights[0])
        public.insert(2, "weight_s2", weights[1])
        public.insert(3, "weight_s3", weights[2])
        lsoa_rows.append(public)

    central = variants["equal_weight"].sort_values(
        "lsoa21cd", kind="mergesort"
    ).reset_index(drop=True)
    summary_rows = []
    for scheme, weights in WEIGHT_SCHEMES.items():
        variant = variants[scheme].sort_values(
            "lsoa21cd", kind="mergesort"
        ).reset_index(drop=True)
        if not central["lsoa21cd"].equals(variant["lsoa21cd"]):
            raise ValueError("weight-sensitivity LSOA alignment failed")
        assessable = (
            central["high_future_risk"].notna()
            & variant["high_future_risk"].notna()
        )
        rho = float(spearmanr(
            central.loc[assessable, "mean_property_FPaR_P90_core_eligible"],
            variant.loc[assessable, "mean_property_FPaR_P90_core_eligible"],
        ).statistic)
        summary_rows.append({
            "scenario_weight_scheme": scheme,
            "weight_s1": weights[0], "weight_s2": weights[1],
            "weight_s3": weights[2],
            "assessable_lsoa_count": int(assessable.sum()),
            "lsoa_fpar_spearman_vs_equal": rho,
            "high_future_risk_lsoa_count": int(
                variant["high_future_risk"].sum()
            ),
            "high_future_risk_jaccard_vs_equal": boolean_jaccard(
                central["high_future_risk"], variant["high_future_risk"]
            ),
            "broad_hidden_lsoa_count": int(
                variant["hidden_fuel_price_exposure_broad"].sum()
            ),
            "broad_hidden_jaccard_vs_equal": boolean_jaccard(
                central["hidden_fuel_price_exposure_broad"],
                variant["hidden_fuel_price_exposure_broad"],
            ),
            "strict_hidden_lsoa_count": int(
                variant["hidden_fuel_price_exposure_strict"].sum()
            ),
            "strict_hidden_jaccard_vs_equal": boolean_jaccard(
                central["hidden_fuel_price_exposure_strict"],
                variant["hidden_fuel_price_exposure_strict"],
            ),
            "weights_are_probabilities": False,
        })
    return (
        pd.DataFrame(summary_rows),
        pd.concat(lsoa_rows, ignore_index=True),
        {"max_equal_weight_property_fpar_difference": max_equal_difference},
    )


def build_headline(
    surface: pd.DataFrame, critical: pd.DataFrame,
    coordinates: pd.DataFrame, weight_summary: pd.DataFrame,
) -> pd.DataFrame:
    common_s3 = coordinates.loc[
        coordinates["coordinate_scope"].eq(
            "six-LAD equal-weight common reference"
        ) & coordinates["scenario_id"].eq("S3")
    ].iloc[0]
    variants = weight_summary.loc[
        weight_summary["scenario_weight_scheme"].ne("equal_weight")
    ]
    baseline = surface.query(
        "scope_dimension == 'all_core' and "
        "gas_unit_price_multiplier == 1 and "
        "electricity_unit_price_multiplier == 1 and "
        "annual_standing_increment_per_active_meter_gbp == 0"
    ).iloc[0]
    return pd.DataFrame([{
        "core_property_income_opportunities": CORE_COUNT,
        "lsoa_critical_multiplier_count": len(critical),
        "s0_all_core_share_property_p90_ge_10":
            baseline["share_property_p90_ge_10"],
        "s3_common_reference_gas_multiplier":
            common_s3["gas_unit_price_multiplier"],
        "s3_common_reference_electricity_multiplier":
            common_s3["electricity_unit_price_multiplier"],
        "weight_scheme_count": len(weight_summary),
        "minimum_lsoa_fpar_spearman_vs_equal":
            variants["lsoa_fpar_spearman_vs_equal"].min(),
        "minimum_broad_hidden_jaccard_vs_equal":
            variants["broad_hidden_jaccard_vs_equal"].min(),
        "broad_hidden_count_min":
            int(variants["broad_hidden_lsoa_count"].min()),
        "broad_hidden_count_max":
            int(variants["broad_hidden_lsoa_count"].max()),
        "grid_is_forecast": False,
        "historical_coordinates_are_validation": False,
    }])


def _check_row(
    check_id: str, condition: bool, observed: object, expected: object
) -> dict[str, object]:
    return {
        "check_id": check_id,
        "status": "PASS" if bool(condition) else "FAIL",
        "observed": observed,
        "expected": expected,
    }


def build_production_qa(
    base: pd.DataFrame, frames: dict[str, pd.DataFrame],
    inputs: ParametricInputs, diagnostics: dict[str, float],
) -> pd.DataFrame:
    surface = frames["parametric_price_response_surface"]
    benchmark = frames["proportional_invariance_benchmark"]
    coordinates = frames["historical_price_state_coordinates"]
    weights = frames["fpar_weight_sensitivity_summary"]
    lsoa_weight = frames["fpar_weight_sensitivity_lsoa"]
    expected_surface = (
        len(GAS_MULTIPLIERS) * len(ELECTRICITY_MULTIPLIERS)
        * len(STANDING_INCREMENT_SLICES_GBP) * 8
    )
    monotone = True
    group_keys = [
        "scope_dimension", "scope_level",
        "annual_standing_increment_per_active_meter_gbp",
    ]
    for _, group in surface.groupby(group_keys, dropna=False):
        for metric in SURFACE_METRICS:
            array = group.pivot(
                index="gas_unit_price_multiplier",
                columns="electricity_unit_price_multiplier",
                values=metric,
            ).to_numpy(float)
            monotone &= bool((np.diff(array, axis=0) >= -1e-12).all())
            monotone &= bool((np.diff(array, axis=1) >= -1e-12).all())
    diff_columns = [
        f"difference_vs_accepted_dynamic_{name}" for name in SURFACE_METRICS
    ]
    comparable = benchmark[diff_columns].notna().all(axis=1)
    max_dynamic_difference = float(
        benchmark.loc[comparable, diff_columns].abs().to_numpy(float).max()
    )
    central = weights.loc[
        weights["scenario_weight_scheme"].eq("equal_weight")
    ].iloc[0]
    primary = coordinates.loc[
        coordinates["scenario_id"].isin(["S0", "S1", "S2", "S3"])
    ]
    historical_in_axes = bool(
        primary["gas_unit_price_multiplier"].between(
            min(GAS_MULTIPLIERS), max(GAS_MULTIPLIERS)
        ).all()
        and primary["electricity_unit_price_multiplier"].between(
            min(ELECTRICITY_MULTIPLIERS), max(ELECTRICITY_MULTIPLIERS)
        ).all()
    )
    public_safe = all(
        "property_id" not in frame.columns
        and not any("address" in str(column).lower() for column in frame.columns)
        for frame in frames.values()
    )
    unique_scopes = surface[
        ["scope_dimension", "scope_level"]
    ].drop_duplicates().shape[0]
    jaccard_ok = bool(
        weights.filter(like="jaccard").apply(
            lambda column: column.between(0, 1)
        ).all().all()
    )
    checks = [
        _check_row("upstream_layer_count", len(inputs.layers) == 5,
                   len(inputs.layers), 5),
        _check_row(
            "mqd_income_distribution_contract",
            set(base["income_distribution_family"].astype(str)) == {"dagum"}
            and set(pd.to_numeric(base["income_component_count"], errors="coerce").dropna().astype(int)).issubset({1, 2}),
            {
                "families": sorted(set(base["income_distribution_family"].astype(str))),
                "component_counts": sorted(set(pd.to_numeric(base["income_component_count"], errors="coerce").dropna().astype(int))),
            },
            {"families": ["dagum"], "component_counts": [1, 2]},
        ),
        _check_row("core_property_count", len(base) == CORE_COUNT,
                   len(base), CORE_COUNT),
        _check_row("core_property_ids_unique", base["property_id"].is_unique,
                   base["property_id"].nunique(), CORE_COUNT),
        _check_row("surface_row_contract", len(surface) == expected_surface,
                   len(surface), expected_surface),
        _check_row("surface_scope_count", unique_scopes == 8, unique_scopes, 8),
        _check_row("surface_monotone_in_both_unit_price_dimensions",
                   monotone, monotone, True),
        _check_row(
            "proportional_benchmark_row_contract",
            len(benchmark) == len(PROPORTIONAL_MULTIPLIERS) * 8,
            len(benchmark), len(PROPORTIONAL_MULTIPLIERS) * 8,
        ),
        _check_row("proportional_diagonal_reconciles_accepted_dynamic",
                   max_dynamic_difference < 5e-11,
                   max_dynamic_difference, "<5e-11"),
        _check_row("equal_weight_property_fpar_reconstruction",
                   diagnostics["max_equal_weight_property_fpar_difference"] < 1e-9,
                   diagnostics["max_equal_weight_property_fpar_difference"],
                   "<1e-9"),
        _check_row("equal_weight_high_fpar_lsoa_count",
                   int(central["high_future_risk_lsoa_count"]) == EXPECTED_EQUAL_WEIGHT_COUNTS["high_future_risk"],
                   int(central["high_future_risk_lsoa_count"]), EXPECTED_EQUAL_WEIGHT_COUNTS["high_future_risk"]),
        _check_row("equal_weight_broad_hidden_lsoa_count",
                   int(central["broad_hidden_lsoa_count"]) == EXPECTED_EQUAL_WEIGHT_COUNTS["broad_hidden"],
                   int(central["broad_hidden_lsoa_count"]), EXPECTED_EQUAL_WEIGHT_COUNTS["broad_hidden"]),
        _check_row("equal_weight_strict_hidden_lsoa_count",
                   int(central["strict_hidden_lsoa_count"]) == EXPECTED_EQUAL_WEIGHT_COUNTS["strict_hidden"],
                   int(central["strict_hidden_lsoa_count"]), EXPECTED_EQUAL_WEIGHT_COUNTS["strict_hidden"]),
        _check_row("weight_scheme_registry",
                   set(weights["scenario_weight_scheme"]) == set(WEIGHT_SCHEMES),
                   len(weights), len(WEIGHT_SCHEMES)),
        _check_row("weight_sensitivity_assessable_lsoa_count",
                   weights["assessable_lsoa_count"].eq(1754).all(),
                   sorted(weights["assessable_lsoa_count"].unique()), [1754]),
        _check_row("weight_sensitivity_lsoa_row_contract",
                   len(lsoa_weight) == len(WEIGHT_SCHEMES) * 1781,
                   len(lsoa_weight), len(WEIGHT_SCHEMES) * 1781),
        _check_row("weight_jaccards_in_unit_interval",
                   jaccard_ok, jaccard_ok, True),
        _check_row("historical_s0_s3_coordinates_inside_grid",
                   historical_in_axes, historical_in_axes, True),
        _check_row("public_outputs_aggregate_or_lsoa_only",
                   public_safe, public_safe, True),
        _check_row("public_artifact_contract",
                   set(frames) == set(PUBLIC_ARTIFACTS),
                   sorted(frames), sorted(PUBLIC_ARTIFACTS)),
    ]
    return pd.DataFrame(checks)


def _write_frames(run_dir: Path, frames: dict[str, pd.DataFrame]) -> list[Path]:
    analytical = run_dir / "analytical"
    analytical.mkdir(parents=True, exist_ok=True)
    outputs = []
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
            rows.append({
                "artifact": artifact, "column": column,
                "dtype": str(frame[column].dtype),
                "population_scope": "aggregate or privacy-safe LSOA",
                "interpretation":
                    "see the 2026-09-04 MQD income-risk rebuild design",
            })
    return pd.DataFrame(rows)


def _manifest(
    run_id: str, run_dir: Path, inputs: ParametricInputs,
    outputs: Iterable[Path], production_qa: pd.DataFrame,
    independent_qa: pd.DataFrame,
) -> dict[str, object]:
    repo_root = Path(__file__).resolve().parents[2]
    return {
        "package": "six_area_parametric_price_response_v2",
        "package_version": PACKAGE_VERSION,
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "design": DESIGN_PATH.relative_to(repo_root).as_posix(),
        "design_sha256": DESIGN_SHA256,
        "plan": PLAN_PATH.relative_to(repo_root).as_posix(),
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
            name: {
                "path": path.relative_to(repo_root).as_posix(),
                "sha256": sha256_file(path),
            }
            for name, path in inputs.paths.items()
        },
        "outputs": {
            path.relative_to(run_dir).as_posix(): {
                "sha256": sha256_file(path), "bytes": path.stat().st_size,
            }
            for path in outputs
        },
        "qa": {
            "production_pass":
                int(production_qa["status"].eq("PASS").sum()),
            "production_fail":
                int(production_qa["status"].eq("FAIL").sum()),
            "independent_pass":
                int(independent_qa["status"].eq("PASS").sum()),
            "independent_fail":
                int(independent_qa["status"].eq("FAIL").sum()),
        },
        "interpretation_limits": list(INTERPRETATION_LIMITS),
    }


def run_pipeline(
    run_id: str, *, output_root: Path = OUTPUT_ROOT, promote: bool = False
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
    data = load_inputs(inputs)
    base, scenario_costs = prepare_property_panel(data)
    surface = build_parametric_surface(base)
    benchmark = build_proportional_benchmark(base, data["dynamic_unit"])
    critical = build_critical_multipliers(base)
    coordinates = build_historical_coordinates(data["common_price"], base)
    weight_summary, weight_lsoa, diagnostics = build_fpar_weight_sensitivity(
        base, scenario_costs, data["hidden"]
    )
    frames = {
        "parametric_price_response_surface": surface,
        "proportional_invariance_benchmark": benchmark,
        "lsoa_structural_critical_multipliers": critical,
        "historical_price_state_coordinates": coordinates,
        "fpar_weight_sensitivity_summary": weight_summary,
        "fpar_weight_sensitivity_lsoa": weight_lsoa,
    }
    frames["headline_summary"] = build_headline(
        surface, critical, coordinates, weight_summary
    )
    frames = {name: frames[name] for name in PUBLIC_ARTIFACTS}
    production_qa = build_production_qa(base, frames, inputs, diagnostics)
    if production_qa["status"].eq("FAIL").any():
        raise RuntimeError(
            "production QA failed:\n"
            + production_qa.query("status == 'FAIL'").to_string(index=False)
        )
    outputs = _write_frames(temp_dir, frames)
    qa_dir = temp_dir / "qa"
    qa_dir.mkdir()
    production_path = qa_dir / "production_qa.csv"
    production_qa.to_csv(production_path, index=False, lineterminator="\n")
    dictionary_path = qa_dir / "data_dictionary.csv"
    _data_dictionary(frames).to_csv(
        dictionary_path, index=False, lineterminator="\n"
    )
    outputs.extend([production_path, dictionary_path])

    from .independent import validate_independently
    independent_qa = validate_independently(temp_dir, inputs=inputs)
    independent_path = qa_dir / "independent_validation_summary.csv"
    independent_qa.to_csv(
        independent_path, index=False, lineterminator="\n"
    )
    outputs.append(independent_path)
    if independent_qa["status"].eq("FAIL").any():
        raise RuntimeError(
            "independent QA failed:\n"
            + independent_qa.query("status == 'FAIL'").to_string(index=False)
        )
    manifest = _manifest(
        run_id, temp_dir, inputs, outputs, production_qa, independent_qa
    )
    manifest_path = qa_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp_dir.rename(final_dir)
    if promote:
        pointer = {
            "run_id": run_id, "relative_path": final_dir.name,
            "qa_status": "PASS",
            "run_manifest_sha256":
                sha256_file(final_dir / "qa/run_manifest.json"),
            "promoted_utc": datetime.now(timezone.utc).isoformat(),
        }
        pointer_path = output_root / "canonical_run.json"
        temporary_pointer = output_root / ".canonical_run.json.tmp"
        temporary_pointer.write_text(
            json.dumps(pointer, indent=2), encoding="utf-8"
        )
        temporary_pointer.replace(pointer_path)
    return final_dir


def promote_existing_run(
    run_id: str, *, output_root: Path = OUTPUT_ROOT
) -> Path:
    """Promote a completed immutable run only after rechecking every gate."""
    output_root = Path(output_root).resolve()
    run_dir = output_root / f"run_{run_id}"
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    production = pd.read_csv(run_dir / "qa/production_qa.csv")
    if production["status"].eq("FAIL").any():
        raise RuntimeError("cannot promote a run with failed production QA")
    from .independent import validate_independently
    independent = validate_independently(run_dir, require_manifest=True)
    if independent["status"].eq("FAIL").any():
        raise RuntimeError("cannot promote a run with failed independent QA")
    pointer = {
        "run_id": run_id, "relative_path": run_dir.name, "qa_status": "PASS",
        "run_manifest_sha256": sha256_file(run_dir / "qa/run_manifest.json"),
        "promoted_utc": datetime.now(timezone.utc).isoformat(),
    }
    pointer_path = output_root / "canonical_run.json"
    temporary_pointer = output_root / ".canonical_run.json.tmp"
    temporary_pointer.write_text(
        json.dumps(pointer, indent=2), encoding="utf-8"
    )
    temporary_pointer.replace(pointer_path)
    return run_dir
