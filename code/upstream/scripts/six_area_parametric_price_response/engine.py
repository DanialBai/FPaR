"""Pure mathematics for the parametric gas--electricity response extension."""

from __future__ import annotations

import numpy as np
import pandas as pd

from income_distribution_mqd import mixture_cdf, mixture_quantile


BURDEN_THRESHOLD = 0.10


def _finite_vector(values, name: str, *, non_negative: bool = False) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must be one finite vector")
    if non_negative and np.any(array < 0):
        raise ValueError(f"{name} must be non-negative")
    return array


def parametric_cost(
    baseline_cost,
    weight_mains_gas,
    weight_electricity,
    *,
    gas_multiplier: float,
    electricity_multiplier: float,
    active_meter_count=None,
    annual_increment_per_meter_gbp: float = 0.0,
) -> np.ndarray:
    """Reprice the accepted S0 structural index over unit-price composition."""
    cost = _finite_vector(baseline_cost, "baseline_cost", non_negative=True)
    gas_weight = _finite_vector(weight_mains_gas, "weight_mains_gas", non_negative=True)
    electricity_weight = _finite_vector(
        weight_electricity, "weight_electricity", non_negative=True
    )
    if not (cost.shape == gas_weight.shape == electricity_weight.shape):
        raise ValueError("cost and service-weight vectors must have identical shapes")
    if not np.allclose(gas_weight + electricity_weight, 1.0, rtol=0, atol=1e-12):
        raise ValueError("core gas and electricity weights must sum to one")
    gas_multiplier = float(gas_multiplier)
    electricity_multiplier = float(electricity_multiplier)
    increment = float(annual_increment_per_meter_gbp)
    if (
        not np.isfinite(gas_multiplier)
        or not np.isfinite(electricity_multiplier)
        or gas_multiplier < 0
        or electricity_multiplier < 0
    ):
        raise ValueError("unit-price multipliers must be finite and non-negative")
    if not np.isfinite(increment) or increment < 0:
        raise ValueError("standing-charge increment must be finite and non-negative")
    if active_meter_count is None:
        meters = np.zeros_like(cost)
    else:
        meters = _finite_vector(active_meter_count, "active_meter_count", non_negative=True)
        if meters.shape != cost.shape:
            raise ValueError("meter-count and cost vectors must have identical shapes")
    repriced = cost * (
        1.0
        + gas_weight * (gas_multiplier - 1.0)
        + electricity_weight * (electricity_multiplier - 1.0)
    ) + increment * meters
    if np.any(repriced < -1e-10):
        raise ValueError("parametric repricing produced a negative cost")
    return np.maximum(0.0, repriced)


def vectorised_mixture_burden_quantile(
    scenario_costs,
    income_component_weights,
    income_component_a,
    income_component_b,
    income_component_p,
    *,
    scenario_weights,
    income_lower_quantile=None,
    quantile: float = 0.90,
    iterations: int = 52,
) -> np.ndarray:
    """Vectorised generalised inverse of the accepted scenario-mixture burden CDF."""
    costs = np.asarray(scenario_costs, dtype=float)
    component_weight = np.asarray(income_component_weights, dtype=float)
    component_a = np.asarray(income_component_a, dtype=float)
    component_b = np.asarray(income_component_b, dtype=float)
    component_p = np.asarray(income_component_p, dtype=float)
    weight = _finite_vector(
        scenario_weights, "scenario_weights", non_negative=True
    )
    if (
        component_weight.ndim != 2
        or not (
            component_weight.shape
            == component_a.shape
            == component_b.shape
            == component_p.shape
        )
    ):
        raise ValueError("income components must have one common N by C shape")
    if (
        costs.ndim != 2
        or costs.shape[0] != component_weight.shape[0]
        or costs.shape[1] != len(weight)
    ):
        raise ValueError("scenario costs must be an N by S matrix matching income and weights")
    if np.any(~np.isfinite(costs)) or np.any(costs < 0):
        raise ValueError("scenario costs must be finite and non-negative")
    if not np.isclose(weight.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("mixture weights must sum to one")
    q = float(quantile)
    if not 0 < q < 1:
        raise ValueError("quantile must lie strictly in (0, 1)")
    if int(iterations) < 1:
        raise ValueError("iterations must be positive")

    zero_mass = np.sum((costs == 0) * weight[None, :], axis=1)
    active = zero_mass < q
    result = np.zeros(len(costs), dtype=float)
    if not np.any(active):
        return result

    # A zero evaluation validates all active income components once without
    # importing assumptions about the number of components.
    mixture_cdf(
        np.zeros(len(costs)),
        component_weight,
        component_a,
        component_b,
        component_p,
    )
    if income_lower_quantile is None:
        lower_income = np.asarray(
            mixture_quantile(
                1.0 - q,
                component_weight,
                component_a,
                component_b,
                component_p,
            ),
            dtype=float,
        )
    else:
        lower_income = _finite_vector(
            income_lower_quantile, "income_lower_quantile"
        )
        if len(lower_income) != len(costs) or np.any(lower_income <= 0):
            raise ValueError("income lower quantile must be positive and row aligned")

    # A simplex vertex is an ordinary burden quantile. Handling it
    # analytically also avoids root finding for the three single-state schemes.
    positive_weights = np.flatnonzero(weight > 0)
    if len(positive_weights) == 1 and np.isclose(
        weight[positive_weights[0]], 1.0, rtol=0, atol=1e-12
    ):
        return costs[:, positive_weights[0]] / lower_income

    active_costs = costs[active]
    upper = np.max(active_costs, axis=1) / lower_income[active]
    lower = np.zeros_like(upper)
    for _ in range(int(iterations)):
        midpoint = lower + (upper - lower) / 2.0
        ratio = np.zeros_like(active_costs)
        np.divide(
            active_costs,
            midpoint[:, None],
            out=ratio,
            where=midpoint[:, None] > 0,
        )
        contributions = 1.0 - np.asarray(
            mixture_cdf(
                ratio,
                component_weight[active],
                component_a[active],
                component_b[active],
                component_p[active],
            )
        )
        cdf = contributions @ weight
        move_upper = cdf >= q
        upper[move_upper] = midpoint[move_upper]
        lower[~move_upper] = midpoint[~move_upper]
    result[active] = upper
    return result


def aggregate_lsoa_critical_multipliers(
    frame: pd.DataFrame,
    *,
    threshold: float = BURDEN_THRESHOLD,
) -> pd.DataFrame:
    """Solve exact LSOA mean-burden gas, electricity and common multipliers."""
    required = {
        "lsoa21cd",
        "ladcd",
        "ladnm",
        "baseline_burden_p90",
        "weight_mains_gas",
        "weight_electricity",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"critical-multiplier input is missing {missing}")
    working = frame.loc[:, sorted(required)].copy()
    numeric = ["baseline_burden_p90", "weight_mains_gas", "weight_electricity"]
    if working[list(required - set(numeric))].isna().any().any():
        raise ValueError("critical-multiplier grouping fields must be complete")
    for column in numeric:
        working[column] = pd.to_numeric(working[column], errors="raise")
    if working[numeric].isna().any().any() or not np.isfinite(working[numeric]).all().all():
        raise ValueError("critical-multiplier numeric fields must be finite")
    if (working[numeric] < 0).any().any():
        raise ValueError("burden and weights must be non-negative")
    if not np.allclose(
        working["weight_mains_gas"] + working["weight_electricity"],
        1.0,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("core service weights must sum to one")
    working["gas_burden_component"] = (
        working["baseline_burden_p90"] * working["weight_mains_gas"]
    )
    working["electricity_burden_component"] = (
        working["baseline_burden_p90"] * working["weight_electricity"]
    )
    grouped = (
        working.groupby(["lsoa21cd", "ladcd", "ladnm"], as_index=False)
        .agg(
            property_count=("baseline_burden_p90", "size"),
            mean_baseline_burden_p90=("baseline_burden_p90", "mean"),
            mean_gas_burden_component=("gas_burden_component", "mean"),
            mean_electricity_burden_component=("electricity_burden_component", "mean"),
        )
    )
    gap = float(threshold) - grouped["mean_baseline_burden_p90"]
    grouped["combined_critical_multiplier"] = (
        float(threshold) / grouped["mean_baseline_burden_p90"]
    )
    grouped["gas_critical_multiplier"] = np.where(
        grouped["mean_gas_burden_component"] > 0,
        1.0 + gap / grouped["mean_gas_burden_component"],
        np.nan,
    )
    grouped["electricity_critical_multiplier"] = np.where(
        grouped["mean_electricity_burden_component"] > 0,
        1.0 + gap / grouped["mean_electricity_burden_component"],
        np.nan,
    )
    grouped["already_at_or_above_10_at_s0"] = (
        grouped["mean_baseline_burden_p90"] >= float(threshold)
    )
    return grouped


def boolean_jaccard(central, variant) -> float:
    """Jaccard overlap over rows assessable in both nullable Boolean vectors."""
    left = pd.Series(central, dtype="boolean")
    right = pd.Series(variant, dtype="boolean")
    if len(left) != len(right):
        raise ValueError("Jaccard vectors must have equal length")
    valid = left.notna() & right.notna()
    if not valid.any():
        return float("nan")
    a = left.loc[valid].astype(bool).to_numpy()
    b = right.loc[valid].astype(bool).to_numpy()
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)
