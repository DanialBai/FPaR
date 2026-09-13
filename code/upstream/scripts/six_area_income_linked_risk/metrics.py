"""Analytical WP4 risk CDFs, generalised inverses, and metric helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from income_distribution_mqd import (
    distribution_from_mapping,
    mixture_cdf as income_mixture_cdf,
    mixture_quantile as income_mixture_quantile,
)

from .config import (
    BISECTION_ABS_TOLERANCE,
    BISECTION_REL_TOLERANCE,
    BURDEN_REFERENCE_TOLERANCE,
    BURDEN_THRESHOLD,
    MAX_BISECTION_ITERATIONS,
    MAX_BRACKET_EXPANSIONS,
    STRUCTURAL_REFERENCE_TOLERANCE,
)


def _mixture(values: Sequence[float], weights: Sequence[float] | None = None):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) == 0 or np.any(~np.isfinite(array)):
        raise ValueError("mixture values must be one finite one-dimensional vector")
    if weights is None:
        weight = np.full(len(array), 1.0 / len(array), dtype=float)
    else:
        weight = np.asarray(weights, dtype=float)
        if weight.shape != array.shape or np.any(~np.isfinite(weight)) or np.any(weight < 0):
            raise ValueError("mixture weights must be finite non-negative and match values")
        total = float(weight.sum())
        if not np.isclose(total, 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("mixture weights must sum to one")
        weight = weight / total
    return array, weight


def _valid_income(income: Mapping[str, float]) -> tuple[np.ndarray, ...]:
    try:
        return distribution_from_mapping(income)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("income mapping lacks a valid Dagum-mixture contract") from exc


def _income_cdf(value, income: Mapping[str, float]):
    weight, a, b, p = _valid_income(income)
    x = np.asarray(value, dtype=float)
    if x.ndim == 0:
        return float(income_mixture_cdf(np.asarray([float(x)]), weight, a, b, p)[0])
    if x.ndim != 1:
        raise ValueError("scalar metric income thresholds must be one-dimensional")
    repeated = tuple(np.repeat(array, len(x), axis=0) for array in (weight, a, b, p))
    return np.asarray(income_mixture_cdf(x, *repeated), dtype=float)


def _income_quantile(probability: float, income: Mapping[str, float]) -> float:
    weight, a, b, p = _valid_income(income)
    value = np.asarray(
        income_mixture_quantile(float(probability), weight, a, b, p),
        dtype=float,
    )
    return float(value.reshape(-1)[0])


def mixture_burden_cdf(
    burden: float,
    costs: Sequence[float],
    income: Mapping[str, float],
    weights: Sequence[float] | None = None,
) -> float:
    costs_array, weight = _mixture(costs, weights)
    if np.any(costs_array < 0):
        raise ValueError("burden costs must be non-negative")
    _valid_income(income)
    value = float(burden)
    if np.isnan(value):
        raise ValueError("burden CDF point cannot be NaN")
    if value < 0:
        return 0.0
    if value == 0:
        return float(weight[costs_array == 0].sum())
    if np.isposinf(value):
        return 1.0
    contributions = np.ones(len(costs_array), dtype=float)
    positive = costs_array > 0
    contributions[positive] = 1.0 - np.asarray(
        _income_cdf(costs_array[positive] / value, income)
    )
    return float(np.clip(np.dot(weight, contributions), 0.0, 1.0))


def mixture_gap_cdf(
    gap: float,
    costs: Sequence[float],
    income: Mapping[str, float],
    *,
    threshold: float = BURDEN_THRESHOLD,
    weights: Sequence[float] | None = None,
) -> float:
    costs_array, weight = _mixture(costs, weights)
    if np.any(costs_array < 0):
        raise ValueError("gap costs must be non-negative")
    _valid_income(income)
    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("gap threshold must be positive and finite")
    value = float(gap)
    if np.isnan(value):
        raise ValueError("gap CDF point cannot be NaN")
    if value < 0:
        return 0.0
    if np.isposinf(value):
        return 1.0
    contributions = np.ones(len(costs_array), dtype=float)
    active = value < costs_array
    if np.any(active):
        contributions[active] = 1.0 - np.asarray(
            _income_cdf((costs_array[active] - value) / threshold, income)
        )
    return float(np.clip(np.dot(weight, contributions), 0.0, 1.0))


def mixture_signed_uplift_cdf(
    uplift: float,
    deltas: Sequence[float],
    income: Mapping[str, float],
    weights: Sequence[float] | None = None,
) -> float:
    delta, weight = _mixture(deltas, weights)
    _valid_income(income)
    value = float(uplift)
    if np.isnan(value):
        raise ValueError("signed uplift CDF point cannot be NaN")
    if np.isneginf(value):
        return 0.0
    if np.isposinf(value):
        return 1.0
    contributions = np.zeros(len(delta), dtype=float)
    if value > 0:
        contributions[delta <= 0] = 1.0
        positive = delta > 0
        contributions[positive] = 1.0 - np.asarray(
            _income_cdf(delta[positive] / value, income)
        )
    elif value == 0:
        contributions[delta <= 0] = 1.0
    else:
        negative = delta < 0
        contributions[negative] = np.asarray(
            _income_cdf(delta[negative] / value, income)
        )
    return float(np.clip(np.dot(weight, contributions), 0.0, 1.0))


def generalised_inverse_bisection(
    cdf: Callable[[float], float],
    quantile: float,
    lower: float,
    upper: float,
    *,
    max_iterations: int = MAX_BISECTION_ITERATIONS,
    maximum_width: float | None = None,
) -> float:
    """Return the upper endpoint of a monotone CDF bracket."""
    q = float(quantile)
    lower = float(lower)
    upper = float(upper)
    if maximum_width is not None:
        maximum_width = float(maximum_width)
        if not np.isfinite(maximum_width) or maximum_width <= 0:
            raise ValueError("maximum inverse width must be finite and positive")
    if not 0 < q < 1:
        raise ValueError("quantile must lie strictly in (0, 1)")
    if not np.isfinite(lower) or not np.isfinite(upper) or not lower < upper:
        raise ValueError("generalised inverse requires a finite ordered bracket")
    f_lower = float(cdf(lower))
    f_upper = float(cdf(upper))
    if not np.isfinite(f_lower) or not np.isfinite(f_upper):
        raise ValueError("CDF returned a non-finite bracket value")
    if not f_lower < q <= f_upper:
        raise ValueError("CDF bracket does not satisfy F(lower) < q <= F(upper)")
    for _ in range(int(max_iterations)):
        tolerance = max(
            BISECTION_ABS_TOLERANCE,
            BISECTION_REL_TOLERANCE * max(1.0, abs(lower), abs(upper)),
        )
        if maximum_width is not None:
            tolerance = min(tolerance, maximum_width)
        if upper - lower <= tolerance:
            return upper
        midpoint = lower + (upper - lower) / 2.0
        value = float(cdf(midpoint))
        if not np.isfinite(value):
            raise ValueError("CDF returned a non-finite bisection value")
        if value >= q:
            upper = midpoint
        else:
            lower = midpoint
    tolerance = max(
        BISECTION_ABS_TOLERANCE,
        BISECTION_REL_TOLERANCE * max(1.0, abs(lower), abs(upper)),
    )
    if maximum_width is not None:
        tolerance = min(tolerance, maximum_width)
    if upper - lower > tolerance:
        raise ValueError("generalised inverse did not converge within the iteration cap")
    return upper


def _expand_upper(cdf: Callable[[float], float], q: float, upper: float) -> float:
    value = float(upper)
    for _ in range(MAX_BRACKET_EXPANSIONS + 1):
        if np.isfinite(value) and float(cdf(value)) >= q:
            return value
        value *= 2.0
        if not np.isfinite(value):
            break
    raise ValueError("failed to establish a finite upper CDF bracket within 200 doublings")


def _expand_lower(cdf: Callable[[float], float], q: float, lower: float) -> float:
    value = float(lower)
    for _ in range(MAX_BRACKET_EXPANSIONS + 1):
        if np.isfinite(value) and float(cdf(value)) < q:
            return value
        value *= 2.0
        if not np.isfinite(value):
            break
    raise ValueError("failed to establish a finite lower CDF bracket within 200 doublings")


def mixture_burden_quantile(
    costs: Sequence[float],
    income: Mapping[str, float],
    quantile: float,
    weights: Sequence[float] | None = None,
) -> float:
    costs_array, weight = _mixture(costs, weights)
    if np.any(costs_array < 0):
        raise ValueError("burden costs must be non-negative")
    q = float(quantile)
    cdf = lambda value: mixture_burden_cdf(value, costs_array, income, weight)
    if cdf(0.0) >= q:
        return 0.0
    upper = float(costs_array.max()) / _income_quantile(1.0 - q, income)
    upper = _expand_upper(cdf, q, max(upper, np.finfo(float).tiny))
    return generalised_inverse_bisection(
        cdf,
        q,
        0.0,
        upper,
        maximum_width=BURDEN_REFERENCE_TOLERANCE / 4.0,
    )


def mixture_gap_quantile(
    costs: Sequence[float],
    income: Mapping[str, float],
    quantile: float,
    *,
    threshold: float = BURDEN_THRESHOLD,
    weights: Sequence[float] | None = None,
) -> float:
    costs_array, weight = _mixture(costs, weights)
    if np.any(costs_array < 0):
        raise ValueError("gap costs must be non-negative")
    q = float(quantile)
    cdf = lambda value: mixture_gap_cdf(
        value, costs_array, income, threshold=threshold, weights=weight
    )
    if cdf(0.0) >= q:
        return 0.0
    upper = float(costs_array.max())
    if upper <= 0:
        return 0.0
    return generalised_inverse_bisection(
        cdf,
        q,
        0.0,
        upper,
        maximum_width=STRUCTURAL_REFERENCE_TOLERANCE / 4.0,
    )


def mixture_signed_uplift_quantile(
    deltas: Sequence[float],
    income: Mapping[str, float],
    quantile: float,
    weights: Sequence[float] | None = None,
) -> float:
    delta, weight = _mixture(deltas, weights)
    q = float(quantile)
    if not 0 < q < 1:
        raise ValueError("quantile must lie strictly in (0, 1)")
    if np.all(delta == 0):
        return 0.0
    f_zero_left = float(weight[delta < 0].sum())
    f_zero = float(weight[delta <= 0].sum())
    if f_zero_left <= q <= f_zero:
        return 0.0
    cdf = lambda value: mixture_signed_uplift_cdf(value, delta, income, weight)
    scale = float(np.max(np.abs(delta))) / _income_quantile(0.50, income)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("signed uplift bracket scale is not finite and positive")
    if q < f_zero_left:
        lower = _expand_lower(cdf, q, -scale)
        return generalised_inverse_bisection(
            cdf,
            q,
            lower,
            0.0,
            maximum_width=STRUCTURAL_REFERENCE_TOLERANCE / 4.0,
        )
    upper = _expand_upper(cdf, q, scale)
    return generalised_inverse_bisection(
        cdf,
        q,
        0.0,
        upper,
        maximum_width=STRUCTURAL_REFERENCE_TOLERANCE / 4.0,
    )


def _income_values(income: Mapping[str, float]) -> tuple[float, float, float]:
    try:
        values = tuple(
            float(income[key])
            for key in ("income_mean", "income_q10", "income_q50")
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("income mapping lacks the required accepted fields") from exc
    if np.any(~np.isfinite(values)) or any(value <= 0 for value in values):
        raise ValueError("income mapping contains invalid values")
    _valid_income(income)
    return values


def calculate_scenario_metrics(
    scenario_cost: float,
    baseline_cost: float,
    income: Mapping[str, float],
    *,
    threshold: float = BURDEN_THRESHOLD,
) -> dict[str, float]:
    cost = float(scenario_cost)
    baseline = float(baseline_cost)
    if not np.isfinite(cost) or not np.isfinite(baseline) or cost < 0 or baseline < 0:
        raise ValueError("scenario and baseline costs must be finite and non-negative")
    mean, q10, q50 = _income_values(income)
    threshold_probability = float(_income_cdf(cost / threshold, income)) if cost > 0 else 0.0
    baseline_probability = (
        float(_income_cdf(baseline / threshold, income)) if baseline > 0 else 0.0
    )
    return {
        "scenario_burden_at_mean_income": cost / mean,
        "scenario_burden_P50": cost / q50,
        "scenario_burden_P90": cost / q10,
        "scenario_threshold_prob_gt_10": threshold_probability,
        "scenario_new_threshold_crossing_prob_gt_10": max(
            0.0, threshold_probability - baseline_probability
        ),
        "scenario_AGaR_P90": max(0.0, cost - threshold * q10),
        "scenario_uplift_at_mean_income": (cost - baseline) / mean,
    }


def calculate_new_crossing_probability(
    scenario_costs: Sequence[float],
    baseline_cost: float,
    income: Mapping[str, float],
    weights: Sequence[float] | None = None,
    *,
    threshold: float = BURDEN_THRESHOLD,
) -> float:
    costs, weight = _mixture(scenario_costs, weights)
    if np.any(costs < 0) or not np.isfinite(baseline_cost) or baseline_cost < 0:
        raise ValueError("new-crossing costs must be finite and non-negative")
    baseline_probability = (
        float(_income_cdf(float(baseline_cost) / threshold, income))
        if baseline_cost > 0
        else 0.0
    )
    scenario_probability = np.asarray(_income_cdf(costs / threshold, income))
    contributions = np.maximum(0.0, scenario_probability - baseline_probability)
    return float(np.clip(np.dot(weight, contributions), 0.0, 1.0))


def calculate_core_mixture_metrics(
    scenario_costs: Sequence[float],
    baseline_cost: float,
    income: Mapping[str, float],
    weights: Sequence[float] | None = None,
) -> dict[str, float]:
    costs, weight = _mixture(scenario_costs, weights)
    if np.any(costs < 0):
        raise ValueError("core scenario costs must be non-negative")
    _income_values(income)
    threshold_probabilities = np.asarray(
        _income_cdf(costs / BURDEN_THRESHOLD, income)
    )
    deltas = costs - float(baseline_cost)
    return {
        "FPaR_P90": mixture_burden_quantile(costs, income, 0.90, weight),
        "FPaR_P95": mixture_burden_quantile(costs, income, 0.95, weight),
        "threshold_crossing_risk_gt_10": float(np.dot(weight, threshold_probabilities)),
        "new_threshold_crossing_prob_gt_10": calculate_new_crossing_probability(
            costs, baseline_cost, income, weight
        ),
        "AGaR_P90": mixture_gap_quantile(costs, income, 0.90, weights=weight),
        "AGaR_P95": mixture_gap_quantile(costs, income, 0.95, weights=weight),
        "BurdenUpliftAtRisk_P90": mixture_signed_uplift_quantile(
            deltas, income, 0.90, weight
        ),
    }


def calculate_s3_s4_buffering(
    s3_cost: float, s4_cost: float, baseline_cost: float, income: Mapping[str, float]
) -> dict[str, float]:
    s3 = calculate_scenario_metrics(s3_cost, baseline_cost, income)
    s4 = calculate_scenario_metrics(s4_cost, baseline_cost, income)
    return {
        "S3_minus_S4_cost": float(s3_cost) - float(s4_cost),
        "S3_minus_S4_burden_at_mean_income": s3["scenario_burden_at_mean_income"]
        - s4["scenario_burden_at_mean_income"],
        "S3_minus_S4_threshold_probability": s3["scenario_threshold_prob_gt_10"]
        - s4["scenario_threshold_prob_gt_10"],
        "S3_minus_S4_AGaR_P90": s3["scenario_AGaR_P90"] - s4["scenario_AGaR_P90"],
    }


def calculate_oil_metrics(
    baseline_cost: float, s5_cost: float, income: Mapping[str, float]
) -> dict[str, float]:
    baseline = calculate_scenario_metrics(baseline_cost, baseline_cost, income)
    s5 = calculate_scenario_metrics(s5_cost, baseline_cost, income)
    _income_values(income)
    uplift = mixture_signed_uplift_quantile(
        [float(s5_cost) - float(baseline_cost)], income, 0.90
    )
    return {
        "oil_baseline_burden_at_mean_income": baseline["scenario_burden_at_mean_income"],
        "oil_baseline_burden_P50": baseline["scenario_burden_P50"],
        "oil_baseline_burden_P90": baseline["scenario_burden_P90"],
        "oil_baseline_threshold_prob_gt_10": baseline["scenario_threshold_prob_gt_10"],
        "oil_S5_burden_at_mean_income": s5["scenario_burden_at_mean_income"],
        "oil_S5_burden_P50": s5["scenario_burden_P50"],
        "oil_S5_burden_P90": s5["scenario_burden_P90"],
        "oil_S5_threshold_prob_gt_10": s5["scenario_threshold_prob_gt_10"],
        "oil_S5_new_threshold_crossing_prob_gt_10": s5[
            "scenario_new_threshold_crossing_prob_gt_10"
        ],
        "oil_S5_AGaR_P90": s5["scenario_AGaR_P90"],
        "oil_S5_BurdenUpliftAtRisk_P90": uplift,
    }
