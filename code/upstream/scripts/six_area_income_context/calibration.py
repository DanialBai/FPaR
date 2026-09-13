"""Analytic bounded soft-lognormal calibration for LSOA income."""

from __future__ import annotations

from math import log, sqrt

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from .config import (
    BOUND_TOLERANCE,
    EXACT_TAIL_TOLERANCE,
    INCOME_SCENARIOS,
    IOD_TAIL_THRESHOLD,
    LOSS_TIE_TOLERANCE,
    QUANTILE_PROBS,
    SIGMA_LOWER,
    SIGMA_UPPER,
)


def tail_probability(
    mean_income: float,
    sigma: float,
    threshold: float = IOD_TAIL_THRESHOLD,
) -> float:
    """Return the probability that a lognormal income is below ``threshold``."""
    mu = log(float(mean_income)) - 0.5 * float(sigma) ** 2
    return float(norm.cdf((log(float(threshold)) - mu) / float(sigma)))


def tail_loss(
    mean_income: float,
    sigma: float,
    target_tail_prob: float,
) -> float:
    """Return squared error against the IoD income-deprivation tail target."""
    residual = tail_probability(mean_income, sigma) - float(target_tail_prob)
    return float(residual**2)


def _validate_inputs(mean_income: float, target_tail_prob: float) -> None:
    if not np.isfinite(mean_income) or mean_income <= 0:
        raise ValueError("mean_income must be positive and finite")
    if not np.isfinite(target_tail_prob) or not 0 < target_tail_prob < 1:
        raise ValueError("target_tail_prob must be finite and in (0, 1)")


def analytic_candidate_sigmas(
    mean_income: float,
    target_tail_prob: float,
) -> tuple[float, ...]:
    """Return all bounded analytic candidates for the global loss minimum."""
    _validate_inputs(mean_income, target_tail_prob)
    a = log(IOD_TAIL_THRESHOLD / float(mean_income))
    z = float(norm.ppf(float(target_tail_prob)))
    candidates = [SIGMA_LOWER, SIGMA_UPPER]

    discriminant = z * z - 2.0 * a
    if discriminant >= -1e-15:
        root = sqrt(max(discriminant, 0.0))
        for value in (z - root, z + root):
            if SIGMA_LOWER - 1e-15 <= value <= SIGMA_UPPER + 1e-15:
                candidates.append(
                    float(np.clip(value, SIGMA_LOWER, SIGMA_UPPER))
                )

    if a > 0:
        stationary = sqrt(2.0 * a)
        if SIGMA_LOWER <= stationary <= SIGMA_UPPER:
            candidates.append(float(stationary))

    return tuple(sorted(set(candidates)))


def _unbounded_exact_solution_exists(
    mean_income: float,
    target_tail_prob: float,
) -> bool:
    a = log(IOD_TAIL_THRESHOLD / float(mean_income))
    z = float(norm.ppf(float(target_tail_prob)))
    discriminant = z * z - 2.0 * a
    if discriminant < 0:
        return False
    root = sqrt(max(discriminant, 0.0))
    return any(value > 0 for value in (z - root, z + root))


def calibrate_one(
    mean_income: float,
    target_tail_prob: float,
) -> dict[str, object]:
    """Fit one bounded lognormal distribution to the IoD tail probability."""
    candidates = analytic_candidate_sigmas(mean_income, target_tail_prob)
    losses = [
        tail_loss(mean_income, sigma, target_tail_prob)
        for sigma in candidates
    ]
    minimum = min(losses)
    tied = [
        sigma
        for sigma, loss in zip(candidates, losses)
        if loss <= minimum + LOSS_TIE_TOLERANCE
    ]
    sigma = min(tied)
    mu = log(float(mean_income)) - 0.5 * sigma**2
    fitted_tail = tail_probability(mean_income, sigma)
    absolute_error = abs(fitted_tail - float(target_tail_prob))
    result: dict[str, object] = {
        "mean_income": float(mean_income),
        "mu": float(mu),
        "sigma": float(sigma),
        "tail_prob_under_22177": fitted_tail,
        "tail_abs_error": absolute_error,
        "tail_loss": float(absolute_error**2),
        "tail_constraint_exact": absolute_error <= EXACT_TAIL_TOLERANCE,
        "sigma_at_lower_bound": (
            abs(sigma - SIGMA_LOWER) <= BOUND_TOLERANCE
        ),
        "sigma_at_upper_bound": (
            abs(sigma - SIGMA_UPPER) <= BOUND_TOLERANCE
        ),
        "unbounded_exact_solution_exists": (
            _unbounded_exact_solution_exists(mean_income, target_tail_prob)
        ),
    }
    for probability in QUANTILE_PROBS:
        result[f"q{int(probability * 100)}"] = float(
            np.exp(mu + sigma * norm.ppf(probability))
        )
    return result


def numeric_reference_loss(
    mean_income: float,
    target_tail_prob: float,
) -> float:
    """Return a bounded numerical optimization reference for the analytic solver."""
    _validate_inputs(mean_income, target_tail_prob)
    a = log(IOD_TAIL_THRESHOLD / float(mean_income))
    cuts = [SIGMA_LOWER, SIGMA_UPPER]
    if a > 0:
        stationary = sqrt(2.0 * a)
        if SIGMA_LOWER < stationary < SIGMA_UPPER:
            cuts.append(stationary)
    cuts = sorted(set(cuts))
    losses = [
        tail_loss(mean_income, SIGMA_LOWER, target_tail_prob),
        tail_loss(mean_income, SIGMA_UPPER, target_tail_prob),
    ]
    for left, right in zip(cuts[:-1], cuts[1:]):
        result = minimize_scalar(
            lambda sigma: tail_loss(
                mean_income,
                sigma,
                target_tail_prob,
            ),
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-14},
        )
        losses.append(float(result.fun))
    return min(losses)


def calibrate_lsoa_table(context: pd.DataFrame) -> pd.DataFrame:
    """Add three IoD-tail-calibrated income-distribution scenarios to a context table."""
    output = context.copy()
    targets = output["iod_income_score"].to_numpy(dtype=float)
    for scenario in INCOME_SCENARIOS:
        records = [
            calibrate_one(mean_income, target)
            for mean_income, target in zip(
                output[scenario.source_column].to_numpy(dtype=float),
                targets,
            )
        ]
        parameters = pd.DataFrame(records, index=output.index)
        parameters = parameters.add_prefix(f"income_dist_{scenario.name}_")
        output = pd.concat([output, parameters], axis=1)
    return output
