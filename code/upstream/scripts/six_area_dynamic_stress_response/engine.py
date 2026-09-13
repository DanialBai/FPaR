"""Pure mathematics and stratification helpers for dynamic stress response."""

from __future__ import annotations

import numpy as np
import pandas as pd

from income_distribution_mqd import mixture_cdf

from .config import (
    BASELINE_BAND_ORDER,
    BURDEN_THRESHOLD,
    FIRST_CROSSING_ORDER,
    ORDERED_STRESS_SCENARIOS,
)


def burden_metrics(
    cost: np.ndarray,
    income_q10: np.ndarray,
    component_weights: np.ndarray,
    component_a: np.ndarray,
    component_b: np.ndarray,
    component_p: np.ndarray,
    *,
    threshold: float = BURDEN_THRESHOLD,
) -> dict[str, np.ndarray]:
    """Evaluate accepted fixed-cost P90 burden, threshold probability and AGaR."""
    cost = np.asarray(cost, dtype=float)
    q10 = np.asarray(income_q10, dtype=float)
    weights = np.asarray(component_weights, dtype=float)
    shape_a = np.asarray(component_a, dtype=float)
    scale_b = np.asarray(component_b, dtype=float)
    shape_p = np.asarray(component_p, dtype=float)
    if cost.ndim != 1 or cost.shape != q10.shape:
        raise ValueError("cost and income q10 arrays must be aligned vectors")
    if not (
        weights.ndim == 2
        and weights.shape == shape_a.shape == scale_b.shape == shape_p.shape
        and weights.shape[0] == len(cost)
    ):
        raise ValueError("income components must be aligned N x C arrays")
    if np.any(~np.isfinite(cost)) or np.any(cost < 0):
        raise ValueError("cost must be finite and non-negative")
    if np.any(~np.isfinite(q10)) or np.any(q10 <= 0):
        raise ValueError("income q10 must be finite and positive")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    p90 = cost / q10
    income_cut = cost / threshold
    probability = np.asarray(
        mixture_cdf(income_cut, weights, shape_a, scale_b, shape_p), dtype=float
    )
    agar = np.maximum(0.0, cost - threshold * q10)
    return {
        "burden_p90": p90,
        "threshold_probability": np.clip(probability, 0.0, 1.0),
        "share_indicator_p90_ge_10": p90 >= threshold,
        "agar_p90_gbp": agar,
    }


def assign_baseline_bands(values: pd.Series) -> pd.Categorical:
    """Assign mutually exclusive policy-readable P90 burden bands."""
    numeric = pd.to_numeric(values, errors="raise")
    if numeric.isna().any() or (numeric < 0).any():
        raise ValueError("baseline burden must be complete and non-negative")
    return pd.cut(
        numeric,
        bins=[-np.inf, 0.05, 0.10, 0.20, np.inf],
        right=False,
        labels=list(BASELINE_BAND_ORDER),
        ordered=True,
    )


def assign_equal_count_quintiles(values: pd.Series, property_ids: pd.Series) -> pd.Categorical:
    """Assign deterministic, near-equal-count quintiles using value then ID order."""
    numeric = pd.to_numeric(values, errors="raise")
    ids = property_ids.astype("string")
    if numeric.isna().any() or ids.isna().any() or len(numeric) == 0:
        raise ValueError("quintile inputs must be non-empty and complete")
    order = pd.DataFrame({"value": numeric.to_numpy(), "property_id": ids.to_numpy()})
    order = order.sort_values(["value", "property_id"], kind="mergesort").index.to_numpy()
    codes = np.empty(len(order), dtype=np.int8)
    codes[order] = np.floor(np.arange(len(order), dtype=float) * 5.0 / len(order)).astype(np.int8)
    return pd.Categorical.from_codes(
        codes,
        categories=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"],
        ordered=True,
    )


def first_crossing_stage(
    scenario_burdens: pd.DataFrame,
    *,
    threshold: float = BURDEN_THRESHOLD,
) -> pd.Categorical:
    """Return the first S0--S3 P90-burden threshold crossing stage."""
    missing = sorted(set(ORDERED_STRESS_SCENARIOS) - set(scenario_burdens.columns))
    if missing:
        raise ValueError(f"scenario burden frame is missing {missing}")
    values = scenario_burdens.loc[:, ORDERED_STRESS_SCENARIOS].to_numpy(dtype=float)
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("scenario burdens must be finite and non-negative")
    if np.any(np.diff(values, axis=1) < -1e-12):
        raise ValueError("S0--S3 burdens must be monotone for first-crossing analysis")
    crossed = values >= threshold
    any_cross = crossed.any(axis=1)
    first_index = crossed.argmax(axis=1)
    labels = np.full(len(values), "below_through_S3", dtype=object)
    stage_labels = np.asarray(FIRST_CROSSING_ORDER[:4], dtype=object)
    labels[any_cross] = stage_labels[first_index[any_cross]]
    return pd.Categorical(labels, categories=list(FIRST_CROSSING_ORDER), ordered=True)


def price_headroom(
    baseline_cost: np.ndarray,
    income_q10: np.ndarray,
    exposure_weight: np.ndarray | None = None,
    *,
    threshold: float = BURDEN_THRESHOLD,
) -> np.ndarray:
    """Return proportional unit-price headroom before P90 burden reaches threshold."""
    cost = np.asarray(baseline_cost, dtype=float)
    q10 = np.asarray(income_q10, dtype=float)
    if exposure_weight is None:
        weight = np.ones_like(cost)
    else:
        weight = np.asarray(exposure_weight, dtype=float)
    if not (cost.shape == q10.shape == weight.shape):
        raise ValueError("headroom arrays must have identical shapes")
    if np.any(~np.isfinite(cost)) or np.any(cost < 0) or np.any(q10 <= 0):
        raise ValueError("invalid cost or income in headroom calculation")
    if np.any(~np.isfinite(weight)) or np.any(weight < 0):
        raise ValueError("exposure weights must be finite and non-negative")
    result = np.full_like(cost, np.inf)
    active = (cost > 0) & (weight > 0)
    result[active] = (threshold * q10[active] - cost[active]) / (
        cost[active] * weight[active]
    )
    return result


def headroom_category(values: np.ndarray) -> pd.Categorical:
    """Band structural headroom, retaining baseline exceedance and >200% censoring."""
    values = np.asarray(values, dtype=float)
    labels = [
        "already >=10%",
        "0-<10%",
        "10-<25%",
        "25-<50%",
        "50-<100%",
        "100-<=200%",
        ">200% / unexposed",
    ]
    category = np.full(len(values), labels[-1], dtype=object)
    category[values <= 0] = labels[0]
    category[(values > 0) & (values < 0.10)] = labels[1]
    category[(values >= 0.10) & (values < 0.25)] = labels[2]
    category[(values >= 0.25) & (values < 0.50)] = labels[3]
    category[(values >= 0.50) & (values < 1.00)] = labels[4]
    category[(values >= 1.00) & (values <= 2.00)] = labels[5]
    return pd.Categorical(category, categories=labels, ordered=True)
