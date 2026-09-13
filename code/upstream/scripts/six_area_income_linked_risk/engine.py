"""Carry-safe streaming and sparse property-level WP4 calculations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from income_distribution_mqd import component_arrays, mixture_cdf, mixture_quantile

from .config import (
    BASIS_COLUMNS,
    BISECTION_ABS_TOLERANCE,
    BISECTION_REL_TOLERANCE,
    BURDEN_REFERENCE_TOLERANCE,
    BURDEN_THRESHOLD,
    CORE_METRIC_COLUMNS,
    CORE_RISK_COLUMNS,
    CORE_SCENARIO_IDS,
    HIDDEN_EXPOSURE_STATUS,
    INCOME_OUTPUT_COLUMNS,
    MAX_BISECTION_ITERATIONS,
    MAX_BRACKET_EXPANSIONS,
    METRIC_INTERPRETATION,
    MIXTURE_SCENARIO_IDS,
    OIL_RISK_COLUMNS,
    PARQUET_ROW_GROUP_SIZE,
    PAYMENT_METHODS,
    PRICE_GEOGRAPHIES,
    PRICE_GEOGRAPHY_COMPARISON_COLUMNS,
    PROPERTY_BATCH_SIZE,
    RISK_METRIC_COST_BASIS,
    RISK_SCENARIO_SET,
    SAMPLE_FLAGS,
    SCENARIO_BURDEN_COLUMNS,
    STRUCTURAL_COST_BASIS,
    STRUCTURAL_REFERENCE_TOLERANCE,
    WP3_FACT_COLUMNS,
)
from .eligibility import validate_core_fact_combinations, validate_oil_fact_combinations


@dataclass(frozen=True)
class CoreProductBatch:
    core_risk: pd.DataFrame
    scenario_burdens: pd.DataFrame
    income_sensitivity: pd.DataFrame
    payment_sensitivity: pd.DataFrame
    price_geography_comparison: pd.DataFrame


def _split_complete_groups(
    frame: pd.DataFrame, logical_property_batch: int
) -> Iterator[pd.DataFrame]:
    ids = frame["property_id"].astype(str).drop_duplicates().tolist()
    for start in range(0, len(ids), logical_property_batch):
        selected = set(ids[start : start + logical_property_batch])
        yield frame.loc[frame["property_id"].astype(str).isin(selected)].reset_index(drop=True)


def iter_complete_property_fact_batches(
    path: Path,
    *,
    columns: tuple[str, ...] = WP3_FACT_COLUMNS,
    record_batch_rows: int = PARQUET_ROW_GROUP_SIZE,
    logical_property_batch: int = PROPERTY_BATCH_SIZE,
) -> Iterator[pd.DataFrame]:
    """Yield globally ordered, complete property groups from a Parquet fact file."""
    if record_batch_rows <= 0 or logical_property_batch <= 0:
        raise ValueError("record and logical batch sizes must be positive")
    parquet = pq.ParquetFile(path)
    missing = sorted(set(columns) - set(parquet.schema_arrow.names))
    if missing:
        raise ValueError(f"fact Parquet is missing required columns: {missing}")
    carry: pd.DataFrame | None = None
    previous_raw_last: str | None = None
    for record_batch in parquet.iter_batches(
        batch_size=int(record_batch_rows), columns=list(columns), use_threads=False
    ):
        current = record_batch.to_pandas()
        if current.empty:
            continue
        ids = current["property_id"].astype(str)
        if not ids.is_monotonic_increasing:
            raise ValueError("fact rows are not ordered by property_id")
        first = str(ids.iloc[0])
        if previous_raw_last is not None and first < previous_raw_last:
            raise ValueError("fact batches are not globally ordered by property_id")
        previous_raw_last = str(ids.iloc[-1])
        combined = (
            current.reset_index(drop=True)
            if carry is None or carry.empty
            else pd.concat([carry, current], ignore_index=True)
        )
        combined_ids = combined["property_id"].astype(str)
        if not combined_ids.is_monotonic_increasing:
            raise ValueError("carried fact rows are not globally ordered")
        last_id = str(combined_ids.iloc[-1])
        complete = combined.loc[~combined_ids.eq(last_id)].copy()
        carry = combined.loc[combined_ids.eq(last_id)].copy()
        if not complete.empty:
            yield from _split_complete_groups(complete, logical_property_batch)
    if carry is not None and not carry.empty:
        yield from _split_complete_groups(carry, logical_property_batch)


def _context_for_ids(context: pd.DataFrame, property_ids: list[str]) -> pd.DataFrame:
    if context["property_id"].isna().any() or not context["property_id"].is_unique:
        raise ValueError("property context IDs must be complete and unique")
    indexed = context.set_index("property_id", drop=False)
    missing = sorted(set(property_ids) - set(indexed.index.astype(str)))
    if missing:
        raise ValueError(f"property context misses {len(missing)} fact IDs")
    result = indexed.loc[property_ids].reset_index(drop=True)
    if result["property_id"].astype(str).tolist() != property_ids:
        raise ValueError("property context order differs from requested IDs")
    return result


def _income_cdf_matrix(threshold: np.ndarray, context: pd.DataFrame) -> np.ndarray:
    weights, a, b, p = component_arrays(context)
    return np.asarray(mixture_cdf(threshold, weights, a, b, p), dtype=float)


def _income_quantile_vector(probability: float, context: pd.DataFrame) -> np.ndarray:
    weights, a, b, p = component_arrays(context)
    return np.asarray(mixture_quantile(probability, weights, a, b, p), dtype=float)


def _burden_cdf_vector(
    values: np.ndarray, costs: np.ndarray, context: pd.DataFrame
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    positive_value = values > 0
    contributions = np.zeros_like(costs, dtype=float)
    contributions[(~positive_value)[:, None] & (costs == 0)] = 1.0
    active = positive_value[:, None]
    if np.any(active):
        safe_values = np.where(positive_value, values, 1.0)[:, None]
        cdf = _income_cdf_matrix(costs / safe_values, context)
        contributions = np.where(active, 1.0 - cdf, contributions)
        contributions = np.where(active & (costs == 0), 1.0, contributions)
    return contributions.mean(axis=1)


def _gap_cdf_vector(
    values: np.ndarray, costs: np.ndarray, context: pd.DataFrame
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    contributions = np.zeros_like(costs, dtype=float)
    nonnegative = values >= 0
    reached = nonnegative[:, None] & (values[:, None] >= costs)
    contributions[reached] = 1.0
    active = nonnegative[:, None] & ~reached
    if np.any(active):
        threshold_values = np.maximum(
            (costs - values[:, None]) / BURDEN_THRESHOLD, 0.0
        )
        cdf = _income_cdf_matrix(threshold_values, context)
        contributions[active] = (1.0 - cdf)[active]
    return contributions.mean(axis=1)


def _signed_cdf_vector(
    values: np.ndarray, deltas: np.ndarray, context: pd.DataFrame
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    contributions = np.zeros_like(deltas, dtype=float)
    positive_value = values > 0
    zero_value = values == 0
    negative_value = values < 0
    contributions[positive_value[:, None] & (deltas <= 0)] = 1.0
    positive_delta = positive_value[:, None] & (deltas > 0)
    if np.any(positive_delta):
        safe = np.where(positive_value, values, 1.0)[:, None]
        cdf = _income_cdf_matrix(np.maximum(deltas, 0.0) / safe, context)
        contributions[positive_delta] = (1.0 - cdf)[positive_delta]
    contributions[zero_value[:, None] & (deltas <= 0)] = 1.0
    negative_delta = negative_value[:, None] & (deltas < 0)
    if np.any(negative_delta):
        safe = np.where(negative_value, values, -1.0)[:, None]
        threshold = np.where(deltas < 0, deltas, 0.0) / safe
        cdf = _income_cdf_matrix(threshold, context)
        contributions[negative_delta] = cdf[negative_delta]
    return contributions.mean(axis=1)


def _bisect_vector(
    cdf,
    q: float,
    lower: np.ndarray,
    upper: np.ndarray,
    active: np.ndarray,
    *,
    maximum_width: float,
) -> np.ndarray:
    lower = np.asarray(lower, dtype=float).copy()
    upper = np.asarray(upper, dtype=float).copy()
    maximum_width = float(maximum_width)
    if not np.isfinite(maximum_width) or maximum_width <= 0:
        raise ValueError("vector inverse maximum width must be finite and positive")
    if np.any(active & (~np.isfinite(lower) | ~np.isfinite(upper) | (lower >= upper))):
        raise ValueError("vector inverse has an invalid finite bracket")
    lower_cdf = cdf(lower)
    upper_cdf = cdf(upper)
    if np.any(active & ~((lower_cdf < q) & (upper_cdf >= q))):
        raise ValueError("vector inverse bracket does not contain the quantile")
    converged = ~active
    for _ in range(MAX_BISECTION_ITERATIONS):
        tolerance = np.maximum(
            BISECTION_ABS_TOLERANCE,
            BISECTION_REL_TOLERANCE
            * np.maximum.reduce([np.ones(len(lower)), np.abs(lower), np.abs(upper)]),
        )
        tolerance = np.minimum(tolerance, maximum_width)
        converged |= (upper - lower) <= tolerance
        if converged.all():
            break
        midpoint = lower + (upper - lower) / 2.0
        mid_cdf = cdf(midpoint)
        move_upper = (~converged) & (mid_cdf >= q)
        move_lower = (~converged) & ~move_upper
        upper[move_upper] = midpoint[move_upper]
        lower[move_lower] = midpoint[move_lower]
    if not converged.all():
        raise ValueError("vector inverse did not converge within 200 iterations")
    return upper


def _burden_quantile_vector(
    costs: np.ndarray, context: pd.DataFrame, q: float
) -> np.ndarray:
    zero_cdf = (costs == 0).mean(axis=1)
    active = zero_cdf < q
    result = np.zeros(len(costs), dtype=float)
    if not active.any():
        return result
    upper = costs.max(axis=1) / _income_quantile_vector(1.0 - q, context)
    upper = np.maximum(upper, np.finfo(float).tiny)
    cdf = lambda values: _burden_cdf_vector(values, costs, context)
    for _ in range(MAX_BRACKET_EXPANSIONS + 1):
        missing = active & (cdf(upper) < q)
        if not missing.any():
            break
        upper[missing] *= 2.0
        if np.any(~np.isfinite(upper[missing])):
            raise ValueError("burden inverse reached a non-finite bracket")
    else:
        raise ValueError("burden inverse failed to bracket within 200 doublings")
    result[active] = _bisect_vector(
        cdf,
        q,
        np.zeros(len(costs)),
        upper,
        active,
        maximum_width=BURDEN_REFERENCE_TOLERANCE / 4.0,
    )[active]
    return result


def _gap_quantile_vector(
    costs: np.ndarray, context: pd.DataFrame, q: float
) -> np.ndarray:
    cdf = lambda values: _gap_cdf_vector(values, costs, context)
    active = cdf(np.zeros(len(costs))) < q
    result = np.zeros(len(costs), dtype=float)
    if active.any():
        upper = costs.max(axis=1)
        result[active] = _bisect_vector(
            cdf,
            q,
            np.zeros(len(costs)),
            upper,
            active,
            maximum_width=STRUCTURAL_REFERENCE_TOLERANCE / 4.0,
        )[active]
    return result


def _signed_quantile_vector(
    deltas: np.ndarray, context: pd.DataFrame, q: float
) -> np.ndarray:
    n = len(deltas)
    f_zero_left = (deltas < 0).mean(axis=1)
    f_zero = (deltas <= 0).mean(axis=1)
    zero = (f_zero_left <= q) & (q <= f_zero)
    negative = q < f_zero_left
    positive = q > f_zero
    result = np.zeros(n, dtype=float)
    active = negative | positive
    if not active.any():
        return result
    median = _income_quantile_vector(0.50, context)
    scale = np.max(np.abs(deltas), axis=1) / median
    if np.any(active & (~np.isfinite(scale) | (scale <= 0))):
        raise ValueError("signed uplift vector bracket scale is invalid")
    lower = np.where(negative, -scale, 0.0)
    upper = np.where(positive, scale, 0.0)
    cdf = lambda values: _signed_cdf_vector(values, deltas, context)
    for _ in range(MAX_BRACKET_EXPANSIONS + 1):
        missing_lower = negative & (cdf(lower) >= q)
        missing_upper = positive & (cdf(upper) < q)
        if not missing_lower.any() and not missing_upper.any():
            break
        lower[missing_lower] *= 2.0
        upper[missing_upper] *= 2.0
        if np.any(~np.isfinite(lower[missing_lower])) or np.any(
            ~np.isfinite(upper[missing_upper])
        ):
            raise ValueError("signed uplift inverse reached a non-finite bracket")
    else:
        raise ValueError("signed uplift inverse failed to bracket within 200 doublings")
    result[active] = _bisect_vector(
        cdf,
        q,
        lower,
        upper,
        active,
        maximum_width=STRUCTURAL_REFERENCE_TOLERANCE / 4.0,
    )[active]
    result[zero] = 0.0
    return result


def _core_metrics_vector(
    costs: np.ndarray, baseline: np.ndarray, context: pd.DataFrame
) -> pd.DataFrame:
    costs = np.asarray(costs, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    if costs.ndim != 2 or costs.shape[1] != 3 or len(baseline) != len(costs):
        raise ValueError("core metric matrix must contain one baseline and three scenarios per property")
    if np.any(~np.isfinite(costs)) or np.any(costs < 0) or np.any(~np.isfinite(baseline)) or np.any(baseline < 0):
        raise ValueError("core metric costs must be finite and non-negative")
    probabilities = _income_cdf_matrix(costs / BURDEN_THRESHOLD, context)
    baseline_prob = _income_cdf_matrix(baseline / BURDEN_THRESHOLD, context)
    baseline_prob = np.where(baseline == 0, 0.0, baseline_prob)
    new_crossing = np.maximum(0.0, probabilities - baseline_prob[:, None]).mean(axis=1)
    deltas = costs - baseline[:, None]
    return pd.DataFrame(
        {
            "FPaR_P90": _burden_quantile_vector(costs, context, 0.90),
            "FPaR_P95": _burden_quantile_vector(costs, context, 0.95),
            "threshold_crossing_risk_gt_10": probabilities.mean(axis=1),
            "new_threshold_crossing_prob_gt_10": new_crossing,
            "AGaR_P90": _gap_quantile_vector(costs, context, 0.90),
            "AGaR_P95": _gap_quantile_vector(costs, context, 0.95),
            "BurdenUpliftAtRisk_P90": _signed_quantile_vector(deltas, context, 0.90),
        }
    )


def _sort(frame: pd.DataFrame, dimensions: tuple[str, ...] = ()) -> pd.DataFrame:
    result = frame.copy()
    temporary = []
    orders = {
        "price_geography": PRICE_GEOGRAPHIES,
        "payment_method": PAYMENT_METHODS,
        "income_anchor": ("msoa_mean", "msoa_upper", "msoa_lower"),
        "scenario_id": CORE_SCENARIO_IDS,
    }
    sort_columns = ["property_id"]
    for dimension in dimensions:
        column = f"__order_{dimension}"
        result[column] = result[dimension].map(
            {value: index for index, value in enumerate(orders[dimension])}
        )
        temporary.append(column)
        sort_columns.append(column)
    return result.sort_values(sort_columns, kind="mergesort").drop(columns=temporary).reset_index(drop=True)


def _path_risk_rows(
    facts: pd.DataFrame,
    context: pd.DataFrame,
    *,
    geography: str,
    payment: str,
) -> pd.DataFrame:
    property_ids = sorted(facts["property_id"].astype(str).unique())
    context = _context_for_ids(context, property_ids)
    selected = facts.loc[
        facts["price_geography"].eq(geography)
        & facts["payment_method"].eq(payment)
        & facts["scenario_id"].isin(MIXTURE_SCENARIO_IDS)
    ]
    pivot = selected.pivot(
        index="property_id",
        columns="scenario_id",
        values="scenario_structural_required_cost_index",
    ).reindex(index=property_ids, columns=MIXTURE_SCENARIO_IDS)
    if pivot.isna().any().any():
        raise ValueError("risk path lacks a complete S1/S2/S3 cost matrix")
    baseline = context["structural_required_cost_index_s0"].to_numpy(float)
    metrics = _core_metrics_vector(pivot.to_numpy(float), baseline, context)
    columns = [
        "property_id", "ladcd", "ladnm", "lsoa21cd", "msoa21cd", *SAMPLE_FLAGS,
        "inferred_method_class", "sap_version_transition_uncertain", "sap_zero_cost_flag",
        "canonical_price_carrier", *BASIS_COLUMNS, *INCOME_OUTPUT_COLUMNS,
        "baseline_burden_at_mean_income", "baseline_burden_P50", "baseline_burden_P90",
        "baseline_threshold_prob_gt_10",
    ]
    output = context.loc[:, columns].reset_index(drop=True).copy()
    output["price_geography"] = geography
    output["payment_method"] = payment
    output["risk_scenario_set"] = RISK_SCENARIO_SET
    output["risk_scenario_count"] = 3
    for column in CORE_METRIC_COLUMNS:
        output[column] = metrics[column].to_numpy(float)
    output["core_risk_status"] = "estimated"
    output["core_risk_reason_codes"] = "core_complete"
    output["downstream_hidden_exposure_status"] = HIDDEN_EXPOSURE_STATUS
    return output.loc[:, CORE_RISK_COLUMNS]


def _scenario_rows(facts: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    selected = facts.loc[
        facts["price_geography"].eq("actual_region")
        & facts["payment_method"].eq("Direct Debit")
    ].copy()
    selected["__scenario_order"] = selected["scenario_id"].map(
        {value: index for index, value in enumerate(CORE_SCENARIO_IDS)}
    )
    selected = selected.sort_values(["property_id", "__scenario_order"], kind="mergesort")
    property_ids = selected["property_id"].astype(str).drop_duplicates().tolist()
    property_context = _context_for_ids(context, property_ids).set_index("property_id")
    selected = selected.join(
        property_context.loc[:, [
            "ladnm", "sap_version_transition_uncertain", "structural_cost_basis",
            "risk_metric_cost_basis", "metric_interpretation", *INCOME_OUTPUT_COLUMNS,
        ]],
        on="property_id",
        validate="many_to_one",
    )
    # WP3 uses null, rather than numeric zero, for the non-applicable oil
    # component on the core gas/electricity branch.  Treat null as the additive
    # identity only while checking the total; preserve it in the public output.
    unit_components = selected.loc[
        :, ["delta_unit_electricity", "delta_unit_gas", "delta_unit_oil"]
    ].apply(pd.to_numeric, errors="coerce")
    if unit_components[["delta_unit_electricity", "delta_unit_gas"]].isna().any().any():
        raise ValueError("applicable upstream unit-price components contain nulls")
    unit_sum = unit_components.fillna(0.0).sum(axis=1).to_numpy(float)
    standing_sum = (
        selected["delta_standing_electricity"].to_numpy(float)
        + selected["delta_standing_gas"].to_numpy(float)
    )
    if not np.allclose(
        unit_sum, selected["delta_unit_total"].to_numpy(float), rtol=0, atol=1e-8
    ):
        raise ValueError("upstream unit-price mechanism components do not reconcile")
    if not np.allclose(
        standing_sum,
        selected["delta_standing_total"].to_numpy(float),
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError("upstream standing-charge components do not reconcile")
    reconstructed_change = (
        unit_sum
        + standing_sum
        + selected["zero_floor_adjustment"].to_numpy(float)
    )
    if not np.allclose(
        reconstructed_change,
        selected["scenario_absolute_change"].to_numpy(float),
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError("upstream scenario mechanism does not reconcile to total uplift")
    cost = selected["scenario_structural_required_cost_index"].to_numpy(float)
    baseline = selected["structural_required_cost_index_s0"].to_numpy(float)
    mean = selected["income_mean"].to_numpy(float)
    q10 = selected["income_q10"].to_numpy(float)
    q50 = selected["income_q50"].to_numpy(float)
    threshold_probability = _income_cdf_matrix(cost / BURDEN_THRESHOLD, selected)
    baseline_probability = _income_cdf_matrix(baseline / BURDEN_THRESHOLD, selected)
    threshold_probability = np.where(cost == 0, 0.0, threshold_probability)
    baseline_probability = np.where(baseline == 0, 0.0, baseline_probability)
    selected["scenario_burden_at_mean_income"] = cost / mean
    selected["scenario_burden_P50"] = cost / q50
    selected["scenario_burden_P90"] = cost / q10
    selected["scenario_threshold_prob_gt_10"] = threshold_probability
    selected["scenario_new_threshold_crossing_prob_gt_10"] = np.maximum(
        0.0, threshold_probability - baseline_probability
    )
    selected["scenario_AGaR_P90"] = np.maximum(0.0, cost - BURDEN_THRESHOLD * q10)
    mechanism = {
        "unit_electricity_burden_contribution": "delta_unit_electricity",
        "unit_gas_burden_contribution": "delta_unit_gas",
        "unit_oil_burden_contribution": "delta_unit_oil",
        "standing_electricity_burden_contribution": "delta_standing_electricity",
        "standing_gas_burden_contribution": "delta_standing_gas",
        "standing_total_burden_contribution": "delta_standing_total",
        "zero_floor_burden_contribution": "zero_floor_adjustment",
        "total_uplift_burden_contribution": "scenario_absolute_change",
    }
    for output, source in mechanism.items():
        selected[output] = selected[source].to_numpy(float) / mean
    selected["downstream_hidden_exposure_status"] = HIDDEN_EXPOSURE_STATUS
    return selected.loc[:, SCENARIO_BURDEN_COLUMNS].reset_index(drop=True)


def calculate_core_product_batch(
    facts: pd.DataFrame, income_contexts: Mapping[str, pd.DataFrame]
) -> CoreProductBatch:
    validate_core_fact_combinations(facts)
    required_anchors = {"msoa_mean", "msoa_upper", "msoa_lower"}
    if set(income_contexts) != required_anchors:
        raise ValueError("income contexts must contain exactly the three accepted anchors")
    central_rows = [
        _path_risk_rows(
            facts,
            income_contexts["msoa_mean"],
            geography=geography,
            payment="Direct Debit",
        )
        for geography in PRICE_GEOGRAPHIES
    ]
    core_risk = _sort(pd.concat(central_rows, ignore_index=True), ("price_geography",))
    income_rows = [
        _path_risk_rows(
            facts,
            income_contexts[anchor],
            geography="actual_region",
            payment="Direct Debit",
        )
        for anchor in ("msoa_upper", "msoa_lower")
    ]
    income_sensitivity = _sort(
        pd.concat(income_rows, ignore_index=True), ("income_anchor",)
    )
    payment_rows = [
        _path_risk_rows(
            facts,
            income_contexts["msoa_mean"],
            geography="actual_region",
            payment=payment,
        )
        for payment in ("Standard Credit", "Prepayment")
    ]
    payment_sensitivity = _sort(
        pd.concat(payment_rows, ignore_index=True), ("payment_method",)
    )
    scenario_burdens = _sort(
        _scenario_rows(facts, income_contexts["msoa_mean"]), ("scenario_id",)
    )
    actual = core_risk.loc[core_risk["price_geography"].eq("actual_region")].set_index(
        "property_id"
    )
    common = core_risk.loc[
        core_risk["price_geography"].eq("six_lad_common_reference")
    ].set_index("property_id")
    if not actual.index.equals(common.index):
        raise ValueError("actual and common central paths have different property IDs")
    comparison = pd.DataFrame(
        {
            "property_id": actual.index,
            "ladcd": actual["ladcd"],
            "lsoa21cd": actual["lsoa21cd"],
            "msoa21cd": actual["msoa21cd"],
            "actual_minus_common_FPaR_P90": actual["FPaR_P90"] - common["FPaR_P90"],
            "actual_minus_common_BurdenUpliftAtRisk_P90": actual["BurdenUpliftAtRisk_P90"]
            - common["BurdenUpliftAtRisk_P90"],
            "actual_minus_common_AGaR_P90": actual["AGaR_P90"] - common["AGaR_P90"],
            "actual_minus_common_threshold_crossing_risk_gt_10": actual[
                "threshold_crossing_risk_gt_10"
            ]
            - common["threshold_crossing_risk_gt_10"],
            "actual_minus_common_new_threshold_crossing_prob_gt_10": actual[
                "new_threshold_crossing_prob_gt_10"
            ]
            - common["new_threshold_crossing_prob_gt_10"],
            "structural_cost_basis": STRUCTURAL_COST_BASIS,
            "risk_metric_cost_basis": RISK_METRIC_COST_BASIS,
            "metric_interpretation": METRIC_INTERPRETATION,
            "downstream_hidden_exposure_status": HIDDEN_EXPOSURE_STATUS,
        }
    ).reset_index(drop=True)
    comparison = comparison.loc[:, PRICE_GEOGRAPHY_COMPARISON_COLUMNS]
    return CoreProductBatch(
        core_risk=core_risk,
        scenario_burdens=scenario_burdens,
        income_sensitivity=income_sensitivity,
        payment_sensitivity=payment_sensitivity,
        price_geography_comparison=comparison,
    )


def calculate_oil_product(oil_facts: pd.DataFrame, central_context: pd.DataFrame) -> pd.DataFrame:
    validate_oil_fact_combinations(oil_facts)
    property_ids = sorted(oil_facts["property_id"].astype(str).unique())
    context = _context_for_ids(central_context, property_ids)
    pivot = oil_facts.pivot(
        index="property_id", columns="scenario_id", values="scenario_structural_required_cost_index"
    ).reindex(index=property_ids, columns=["S0-oil", "S5"])
    if pivot.isna().any().any():
        raise ValueError("oil facts lack an S0-oil/S5 pair")
    baseline_cost = pivot["S0-oil"].to_numpy(float)
    stress_cost = pivot["S5"].to_numpy(float)
    mean = context["income_mean"].to_numpy(float)
    q10 = context["income_q10"].to_numpy(float)
    q50 = context["income_q50"].to_numpy(float)
    baseline_probability = _income_cdf_matrix(baseline_cost / BURDEN_THRESHOLD, context)
    stress_probability = _income_cdf_matrix(stress_cost / BURDEN_THRESHOLD, context)
    uplift = _signed_quantile_vector((stress_cost - baseline_cost)[:, None], context, 0.90)
    rows = []
    for index, property_id in enumerate(property_ids):
        source = context.iloc[index]
        metrics = {
            "oil_baseline_burden_at_mean_income": baseline_cost[index] / mean[index],
            "oil_baseline_burden_P50": baseline_cost[index] / q50[index],
            "oil_baseline_burden_P90": baseline_cost[index] / q10[index],
            "oil_baseline_threshold_prob_gt_10": baseline_probability[index],
            "oil_S5_burden_at_mean_income": stress_cost[index] / mean[index],
            "oil_S5_burden_P50": stress_cost[index] / q50[index],
            "oil_S5_burden_P90": stress_cost[index] / q10[index],
            "oil_S5_threshold_prob_gt_10": stress_probability[index],
            "oil_S5_new_threshold_crossing_prob_gt_10": max(0.0, stress_probability[index] - baseline_probability[index]),
            "oil_S5_AGaR_P90": max(0.0, stress_cost[index] - BURDEN_THRESHOLD * q10[index]),
            "oil_S5_BurdenUpliftAtRisk_P90": uplift[index],
        }
        row = {
            **{column: source[column] for column in (
                "property_id", "ladcd", "ladnm", "lsoa21cd", "msoa21cd", *SAMPLE_FLAGS,
                "inferred_method_class", "sap_version_transition_uncertain", "sap_zero_cost_flag",
                "canonical_price_carrier", *BASIS_COLUMNS, *INCOME_OUTPUT_COLUMNS,
            )},
            "price_geography": "national_oil",
            "payment_method": "not_applicable",
            **metrics,
            "oil_risk_status": "estimated",
            "oil_risk_reason_codes": "oil_complete",
            "downstream_hidden_exposure_status": HIDDEN_EXPOSURE_STATUS,
        }
        rows.append(row)
    return pd.DataFrame(rows).loc[:, OIL_RISK_COLUMNS].sort_values("property_id", kind="mergesort").reset_index(drop=True)
