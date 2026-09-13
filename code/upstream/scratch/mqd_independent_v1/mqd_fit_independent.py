"""Independent MQD fits for published LSOA P10--P90 income quantiles.

The minimum quantile distance objective follows Spasova (2024), equations
(1)--(4). This is an isolated pilot: it does not import the accepted lognormal
pipeline and it does not write to canonical output directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import betainc, betaincinv, betaln, ndtr, ndtri


PROBABILITIES = np.arange(0.1, 1.0, 0.1, dtype=float)
QUANTILE_LABELS = tuple(f"p{int(probability * 100):02d}" for probability in PROBABILITIES)
V_MATRIX = np.minimum.outer(PROBABILITIES, PROBABILITIES) - np.outer(
    PROBABILITIES, PROBABILITIES
)
V_INVERSE = np.linalg.inv(V_MATRIX)
FAMILIES = ("gb2", "dagum", "singh_maddala", "lognormal")
SPASOVA_FAMILIES = ("gb2", "dagum", "singh_maddala")
LARGE_OBJECTIVE = 1.0e100
SQRT_TWO_PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class FitInput:
    lsoa21cd: str
    observed_gbp: tuple[float, ...]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_exp(value: float) -> float:
    if not np.isfinite(value) or value < -745.0 or value > 709.0:
        return math.nan
    return math.exp(value)


def decode_parameters(family: str, transformed: np.ndarray) -> dict[str, float]:
    z = np.asarray(transformed, dtype=float)
    if family == "gb2":
        a = _safe_exp(z[0])
        b = _safe_exp(z[1])
        p = _safe_exp(z[2])
        excess_q = _safe_exp(z[3])
        q = (1.0 / a + excess_q) if np.isfinite(a) and a > 0 else math.nan
        return {"a": a, "b": b, "p": p, "q": q}
    if family == "dagum":
        a_minus_one = _safe_exp(z[0])
        return {
            "a": 1.0 + a_minus_one if np.isfinite(a_minus_one) else math.nan,
            "b": _safe_exp(z[1]),
            "p": _safe_exp(z[2]),
            "q": 1.0,
        }
    if family == "singh_maddala":
        a = _safe_exp(z[0])
        b = _safe_exp(z[1])
        excess_q = _safe_exp(z[2])
        q = (1.0 / a + excess_q) if np.isfinite(a) and a > 0 else math.nan
        return {"a": a, "b": b, "p": 1.0, "q": q}
    if family == "lognormal":
        return {"mu": float(z[0]), "sigma": _safe_exp(z[1])}
    raise ValueError(f"Unknown family: {family}")


def encode_parameters(family: str, parameters: dict[str, float]) -> np.ndarray:
    if family == "gb2":
        excess_q = parameters["q"] - 1.0 / parameters["a"]
        return np.log(
            [parameters["a"], parameters["b"], parameters["p"], excess_q]
        )
    if family == "dagum":
        return np.log(
            [parameters["a"] - 1.0, parameters["b"], parameters["p"]]
        )
    if family == "singh_maddala":
        excess_q = parameters["q"] - 1.0 / parameters["a"]
        return np.log([parameters["a"], parameters["b"], excess_q])
    if family == "lognormal":
        return np.array([parameters["mu"], math.log(parameters["sigma"])])
    raise ValueError(f"Unknown family: {family}")


def quantile_and_density(
    family: str, probabilities: np.ndarray, parameters: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(probabilities, dtype=float)
    if np.any((u <= 0.0) | (u >= 1.0)):
        raise ValueError("Probabilities must be strictly inside (0, 1).")

    if family == "lognormal":
        mu = parameters["mu"]
        sigma = parameters["sigma"]
        z = ndtri(u)
        log_quantile = mu + sigma * z
        quantile = np.exp(log_quantile)
        density = np.exp(-0.5 * z * z) / (SQRT_TWO_PI * sigma * quantile)
        return quantile, density

    a = parameters["a"]
    b = parameters["b"]
    p = parameters["p"]
    q = parameters["q"]
    if family == "dagum":
        beta_quantile = np.exp(np.log(u) / p)
    elif family == "singh_maddala":
        beta_quantile = -np.expm1(np.log1p(-u) / q)
    elif family == "gb2":
        beta_quantile = betaincinv(p, q, u)
    else:
        raise ValueError(f"Unknown family: {family}")

    beta_quantile = np.clip(beta_quantile, np.finfo(float).tiny, 1.0 - 1.0e-15)
    log_z = np.log(beta_quantile)
    log_one_minus_z = np.log1p(-beta_quantile)
    log_quantile = math.log(b) + (log_z - log_one_minus_z) / a
    quantile = np.exp(log_quantile)
    log_density = (
        math.log(a)
        - math.log(b)
        - betaln(p, q)
        + (p - 1.0 / a) * log_z
        + (q + 1.0 / a) * log_one_minus_z
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        density = np.exp(log_density)
    return quantile, density


def distribution_cdf(
    family: str, values: np.ndarray, parameters: dict[str, float]
) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    result = np.zeros_like(x, dtype=float)
    positive = x > 0.0
    if not positive.any():
        return result
    xp = x[positive]
    if family == "lognormal":
        result[positive] = ndtr(
            (np.log(xp) - parameters["mu"]) / parameters["sigma"]
        )
        return result
    a = parameters["a"]
    b = parameters["b"]
    p = parameters["p"]
    q = parameters["q"]
    log_ratio = a * (np.log(xp) - math.log(b))
    beta_value = np.empty_like(log_ratio)
    nonnegative = log_ratio >= 0.0
    beta_value[nonnegative] = 1.0 / (1.0 + np.exp(-log_ratio[nonnegative]))
    exp_value = np.exp(log_ratio[~nonnegative])
    beta_value[~nonnegative] = exp_value / (1.0 + exp_value)
    result[positive] = betainc(p, q, beta_value)
    return result


def distribution_mean(family: str, parameters: dict[str, float]) -> float:
    if family == "lognormal":
        log_mean = parameters["mu"] + 0.5 * parameters["sigma"] ** 2
    else:
        a = parameters["a"]
        p = parameters["p"]
        q = parameters["q"]
        if q <= 1.0 / a:
            return math.nan
        log_mean = (
            math.log(parameters["b"])
            + betaln(p + 1.0 / a, q - 1.0 / a)
            - betaln(p, q)
        )
    return _safe_exp(float(log_mean))


def mqd_objective(
    transformed: np.ndarray, family: str, observed_scaled: np.ndarray
) -> float:
    try:
        parameters = decode_parameters(family, transformed)
        if not all(np.isfinite(list(parameters.values()))):
            return LARGE_OBJECTIVE
        theoretical, density_quantile = quantile_and_density(
            family, PROBABILITIES, parameters
        )
        if (
            np.any(~np.isfinite(theoretical))
            or np.any(~np.isfinite(density_quantile))
            or np.any(theoretical <= 0.0)
            or np.any(density_quantile <= 0.0)
        ):
            return LARGE_OBJECTIVE
        weighted_residual = density_quantile * (observed_scaled - theoretical)
        if np.any(np.abs(weighted_residual) > 1.0e150):
            return LARGE_OBJECTIVE
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(weighted_residual @ V_INVERSE @ weighted_residual)
        return value if np.isfinite(value) and value >= 0.0 else LARGE_OBJECTIVE
    except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError):
        return LARGE_OBJECTIVE


def log_quantile_objective(
    transformed: np.ndarray, family: str, observed_scaled: np.ndarray
) -> float:
    """Stable preliminary fit used only to construct the feasible MQD weight."""
    try:
        parameters = decode_parameters(family, transformed)
        theoretical, _ = quantile_and_density(family, PROBABILITIES, parameters)
        if np.any(~np.isfinite(theoretical)) or np.any(theoretical <= 0.0):
            return LARGE_OBJECTIVE
        residual = np.log(observed_scaled) - np.log(theoretical)
        value = float(residual @ residual)
        return value if np.isfinite(value) and value >= 0.0 else LARGE_OBJECTIVE
    except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError):
        return LARGE_OBJECTIVE


def feasible_mqd_objective(
    transformed: np.ndarray,
    family: str,
    observed_scaled: np.ndarray,
    fixed_weight: np.ndarray,
) -> float:
    """MQD criterion with the optimal weight fixed at a preliminary estimate."""
    try:
        parameters = decode_parameters(family, transformed)
        theoretical, _ = quantile_and_density(family, PROBABILITIES, parameters)
        if np.any(~np.isfinite(theoretical)) or np.any(theoretical <= 0.0):
            return LARGE_OBJECTIVE
        residual = observed_scaled - theoretical
        if np.any(np.abs(residual) > 1.0e150):
            return LARGE_OBJECTIVE
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(residual @ fixed_weight @ residual)
        return value if np.isfinite(value) and value >= 0.0 else LARGE_OBJECTIVE
    except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError):
        return LARGE_OBJECTIVE


def _parameter_at_bound(
    transformed: np.ndarray, bounds: list[tuple[float, float]]
) -> bool:
    return any(
        min(abs(value - lower), abs(upper - value))
        <= 1.0e-5 * max(1.0, upper - lower)
        for value, (lower, upper) in zip(transformed, bounds)
    )


def _bounds_for(family: str, observed_scaled: np.ndarray) -> list[tuple[float, float]]:
    q10 = float(observed_scaled[0])
    q90 = float(observed_scaled[-1])
    b_lower = max(1.0e-4, q10 * 0.01)
    b_upper = max(q90 * 100.0, b_lower * 1000.0)
    if family == "gb2":
        return [
            (math.log(0.05), math.log(100.0)),
            (math.log(b_lower), math.log(b_upper)),
            (math.log(0.005), math.log(200.0)),
            (math.log(0.001), math.log(200.0)),
        ]
    if family == "dagum":
        return [
            (math.log(0.01), math.log(99.0)),
            (math.log(b_lower), math.log(b_upper)),
            (math.log(0.005), math.log(200.0)),
        ]
    if family == "singh_maddala":
        return [
            (math.log(0.05), math.log(100.0)),
            (math.log(b_lower), math.log(b_upper)),
            (math.log(0.01), math.log(200.0)),
        ]
    if family == "lognormal":
        return [
            (math.log(q10) - 4.0, math.log(q90) + 4.0),
            (math.log(0.01), math.log(5.0)),
        ]
    raise ValueError(f"Unknown family: {family}")


def _starting_parameters(
    family: str, observed_scaled: np.ndarray
) -> list[dict[str, float]]:
    median = float(observed_scaled[4])
    z = ndtri(PROBABILITIES)
    slope, intercept = np.polyfit(z, np.log(observed_scaled), 1)
    lognormal = {
        "mu": float(intercept),
        "sigma": float(np.clip(slope, 0.05, 2.5)),
    }
    if family == "lognormal":
        return [
            lognormal,
            {"mu": math.log(median), "sigma": lognormal["sigma"]},
            {"mu": lognormal["mu"], "sigma": max(0.05, lognormal["sigma"] * 0.7)},
            {"mu": lognormal["mu"], "sigma": min(3.0, lognormal["sigma"] * 1.4)},
        ]
    if family == "gb2":
        candidates = [
            (3.0, 1.0, 1.0, 1.0),
            (2.0, 0.75, 1.0, 1.5),
            (5.0, 1.25, 1.5, 0.75),
            (2.0, 1.0, 0.5, 2.0),
            (5.0, 1.0, 2.0, 0.75),
            (1.2, 1.0, 2.0, 3.0),
        ]
        return [
            {"a": a, "b": median * b_multiplier, "p": p, "q": max(q, 1.0 / a + 0.05)}
            for a, b_multiplier, p, q in candidates
        ]
    if family == "dagum":
        candidates = [
            (3.0, 1.0, 1.0),
            (1.5, 0.75, 1.0),
            (5.0, 1.25, 1.0),
            (2.0, 1.0, 0.5),
            (5.0, 1.0, 2.0),
        ]
        return [
            {"a": a, "b": median * b_multiplier, "p": p, "q": 1.0}
            for a, b_multiplier, p in candidates
        ]
    if family == "singh_maddala":
        candidates = [
            (3.0, 1.0, 1.0),
            (1.5, 0.75, 1.5),
            (5.0, 1.25, 0.75),
            (2.0, 1.0, 2.0),
            (5.0, 1.0, 0.5),
        ]
        return [
            {"a": a, "b": median * b_multiplier, "p": 1.0, "q": max(q, 1.0 / a + 0.05)}
            for a, b_multiplier, q in candidates
        ]
    raise ValueError(f"Unknown family: {family}")


def fit_distribution(family: str, observed_gbp: Iterable[float]) -> dict[str, object]:
    observed = np.asarray(tuple(observed_gbp), dtype=float)
    observed_scaled = observed / 1000.0
    bounds = _bounds_for(family, observed_scaled)
    encoded_starts: list[np.ndarray] = []
    for parameters in _starting_parameters(family, observed_scaled):
        initial = encode_parameters(family, parameters)
        initial = np.array(
            [np.clip(value, lower + 1.0e-10, upper - 1.0e-10) for value, (lower, upper) in zip(initial, bounds)],
            dtype=float,
        )
        encoded_starts.append(initial)

    preliminary_attempts: list[dict[str, object]] = []
    for start_index, initial in enumerate(encoded_starts, start=1):
        result = minimize(
            log_quantile_objective,
            initial,
            args=(family, observed_scaled),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1.0e-12, "gtol": 1.0e-8, "maxls": 50},
        )
        objective = float(result.fun) if np.isfinite(result.fun) else LARGE_OBJECTIVE
        preliminary_attempts.append(
            {
                "start_index": start_index,
                "objective": objective,
                "success": bool(result.success),
                "message": str(result.message),
                "nit": int(getattr(result, "nit", -1)),
                "nfev": int(getattr(result, "nfev", -1)),
                "x": np.asarray(result.x, dtype=float),
                "at_bound": _parameter_at_bound(np.asarray(result.x, dtype=float), bounds),
            }
        )

    finite_preliminary = [
        attempt for attempt in preliminary_attempts if attempt["objective"] < LARGE_OBJECTIVE
    ]
    if not finite_preliminary:
        return {
            "family": family,
            "fit_usable": False,
            "optimizer_success": False,
            "objective": math.nan,
            "optimizer_message": "no finite preliminary optimization result",
            "n_starts": len(encoded_starts),
            "n_successful_starts": 0,
        }
    preliminary_successful = [
        attempt for attempt in finite_preliminary if attempt["success"]
    ]
    preliminary_regular_successful = [
        attempt
        for attempt in preliminary_successful
        if not bool(attempt["at_bound"])
    ]
    preliminary_regular = [
        attempt for attempt in finite_preliminary if not bool(attempt["at_bound"])
    ]
    preliminary_candidates = (
        preliminary_regular_successful
        or preliminary_successful
        or preliminary_regular
        or finite_preliminary
    )
    preliminary_best = min(
        preliminary_candidates, key=lambda attempt: attempt["objective"]
    )
    preliminary_parameters = decode_parameters(family, preliminary_best["x"])
    _, preliminary_density = quantile_and_density(
        family, PROBABILITIES, preliminary_parameters
    )
    fixed_weight = (
        preliminary_density[:, None]
        * V_INVERSE
        * preliminary_density[None, :]
    )
    weight_condition_number = float(np.linalg.cond(fixed_weight))

    final_starts: list[np.ndarray] = [np.asarray(preliminary_best["x"], dtype=float)]
    for candidate in encoded_starts:
        if not any(np.allclose(candidate, existing, rtol=0.0, atol=1.0e-12) for existing in final_starts):
            final_starts.append(candidate)

    attempts: list[dict[str, object]] = []
    for start_index, initial in enumerate(final_starts, start=1):
        result = minimize(
            feasible_mqd_objective,
            initial,
            args=(family, observed_scaled, fixed_weight),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1.0e-12, "gtol": 1.0e-8, "maxls": 50},
        )
        objective = float(result.fun) if np.isfinite(result.fun) else LARGE_OBJECTIVE
        attempts.append(
            {
                "start_index": start_index,
                "objective": objective,
                "success": bool(result.success),
                "message": str(result.message),
                "nit": int(getattr(result, "nit", -1)),
                "nfev": int(getattr(result, "nfev", -1)),
                "x": np.asarray(result.x, dtype=float),
                "at_bound": _parameter_at_bound(np.asarray(result.x, dtype=float), bounds),
            }
        )

    finite_attempts = [
        attempt for attempt in attempts if attempt["objective"] < LARGE_OBJECTIVE
    ]
    if not finite_attempts:
        return {
            "family": family,
            "fit_usable": False,
            "optimizer_success": False,
            "objective": math.nan,
            "optimizer_message": "no finite feasible MQD optimization result",
            "n_starts": len(final_starts),
            "n_successful_starts": 0,
        }
    successful_attempts = [
        attempt for attempt in finite_attempts if attempt["success"]
    ]
    regular_successful_attempts = [
        attempt
        for attempt in successful_attempts
        if not bool(attempt["at_bound"])
    ]
    regular_attempts = [
        attempt for attempt in finite_attempts if not bool(attempt["at_bound"])
    ]
    candidate_attempts = (
        regular_successful_attempts
        or regular_attempts
        or successful_attempts
        or finite_attempts
    )
    best = min(candidate_attempts, key=lambda attempt: attempt["objective"])
    unrestricted_best = min(finite_attempts, key=lambda attempt: attempt["objective"])
    parameters = decode_parameters(family, best["x"])
    theoretical_scaled, _ = quantile_and_density(family, PROBABILITIES, parameters)
    mean_scaled = distribution_mean(family, parameters)
    theoretical_gbp = theoretical_scaled * 1000.0
    ape = np.abs(theoretical_gbp - observed) / observed * 100.0
    log_error = np.log(theoretical_gbp / observed)
    near_best_tolerance = 1.0e-7 * max(1.0, float(best["objective"]))
    near_best_count = sum(
        abs(float(attempt["objective"]) - float(best["objective"])) <= near_best_tolerance
        for attempt in finite_attempts
    )
    at_bound = bool(best["at_bound"])
    if family == "lognormal":
        finite_variance = True
        mean_tail_margin = math.nan
    else:
        finite_variance = bool(parameters["q"] > 2.0 / parameters["a"])
        mean_tail_margin = float(parameters["q"] - 1.0 / parameters["a"])
    fit_usable = bool(
        np.isfinite(mean_scaled)
        and mean_scaled > 0.0
        and np.all(np.isfinite(theoretical_gbp))
        and np.all(theoretical_gbp > 0.0)
        and np.all(np.diff(theoretical_gbp) > 0.0)
        and np.isfinite(best["objective"])
        and not at_bound
    )
    row: dict[str, object] = {
        "family": family,
        "objective_method": "two_step_feasible_mqd",
        "fit_usable": fit_usable,
        "optimizer_success": bool(best["success"]),
        "objective": float(best["objective"]),
        "exact_spasova_objective_at_solution": float(
            mqd_objective(best["x"], family, observed_scaled)
        ),
        "preliminary_log_quantile_objective": float(
            preliminary_best["objective"]
        ),
        "fixed_weight_condition_number": weight_condition_number,
        "optimizer_message": str(best["message"]),
        "best_start_index": int(best["start_index"]),
        "n_starts": len(attempts),
        "n_preliminary_starts": len(preliminary_attempts),
        "n_successful_preliminary_starts": sum(
            bool(attempt["success"]) for attempt in preliminary_attempts
        ),
        "n_successful_starts": sum(bool(attempt["success"]) for attempt in attempts),
        "n_regular_successful_starts": len(regular_successful_attempts),
        "near_best_start_count": near_best_count,
        "parameter_at_bound": bool(at_bound),
        "lower_objective_boundary_solution_rejected": bool(
            unrestricted_best is not best
            and bool(unrestricted_best["at_bound"])
            and float(unrestricted_best["objective"]) < float(best["objective"])
        ),
        "optimizer_iterations": int(best["nit"]),
        "optimizer_evaluations": int(best["nfev"]),
        "raw_mean_gbp": float(mean_scaled * 1000.0),
        "raw_mean_to_fitted_p50_ratio": float(mean_scaled / theoretical_scaled[4]),
        "mean_tail_margin": mean_tail_margin,
        "finite_variance": finite_variance,
        "lsoa_mape_pct": float(np.mean(ape)),
        "lsoa_p90_ape_pct": float(np.quantile(ape, 0.90)),
        "lsoa_max_ape_pct": float(np.max(ape)),
        "rms_log_quantile_error": float(np.sqrt(np.mean(log_error * log_error))),
    }
    if family == "lognormal":
        row.update(
            {
                "param_a": math.nan,
                "param_b_gbp": math.nan,
                "param_p": math.nan,
                "param_q": math.nan,
                "param_mu_log_gbp": float(parameters["mu"] + math.log(1000.0)),
                "param_sigma": float(parameters["sigma"]),
            }
        )
    else:
        row.update(
            {
                "param_a": float(parameters["a"]),
                "param_b_gbp": float(parameters["b"] * 1000.0),
                "param_p": float(parameters["p"]),
                "param_q": float(parameters["q"]),
                "param_mu_log_gbp": math.nan,
                "param_sigma": math.nan,
            }
        )
    for label, fitted, error in zip(QUANTILE_LABELS, theoretical_gbp, ape):
        row[f"fitted_{label}_gbp"] = float(fitted)
        row[f"ape_{label}_pct"] = float(error)
    return row


def _fit_one_lsoa(item: FitInput) -> list[dict[str, object]]:
    rows = []
    for family in FAMILIES:
        row = fit_distribution(family, item.observed_gbp)
        row["lsoa21cd"] = item.lsoa21cd
        rows.append(row)
    return rows


def load_inputs(workbook: Path, context_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_excel(
        workbook,
        sheet_name="Net Occupied Address LSOA",
        header=2,
        dtype={"LSOA code": "string", "LSOA name": "string"},
    )
    source_quantile_columns = [f"{percentile}th percentile (£)" for percentile in range(10, 100, 10)]
    expected_columns = [
        "LSOA code",
        "LSOA name",
        *source_quantile_columns,
        "Percentage of occupied addresses with income information (%)",
    ]
    missing = sorted(set(expected_columns) - set(raw.columns))
    if missing:
        raise ValueError(f"Administrative workbook is missing columns: {missing}")
    raw = raw.loc[:, expected_columns].rename(
        columns={
            "LSOA code": "lsoa_source_2011cd",
            "LSOA name": "lsoa_source_2011nm",
            "Percentage of occupied addresses with income information (%)": "abis_income_coverage_pct",
            **{
                source: f"observed_{label}_gbp"
                for source, label in zip(source_quantile_columns, QUANTILE_LABELS)
            },
        }
    )
    raw["lsoa_source_2011cd"] = raw["lsoa_source_2011cd"].astype("string").str.strip()
    if raw["lsoa_source_2011cd"].duplicated().any():
        raise ValueError("Administrative workbook has duplicate LSOA codes.")

    context = pd.read_csv(context_csv, dtype={"lsoa21cd": "string", "msoa21cd": "string"})
    required_context = [
        "lsoa21cd",
        "lsoa21nm",
        "msoa21cd",
        "msoa21nm",
        "ladcd",
        "ladnm",
        "msoa_income_mean",
        "fuel_poverty_households",
        "coverage_property_count",
        "iod_total_population",
    ]
    missing_context = sorted(set(required_context) - set(context.columns))
    if missing_context:
        raise ValueError(f"Accepted context is missing columns: {missing_context}")
    context = context.loc[:, required_context].copy()
    if context["lsoa21cd"].duplicated().any():
        raise ValueError("Accepted context has duplicate LSOA codes.")

    direct = context.merge(
        raw,
        left_on="lsoa21cd",
        right_on="lsoa_source_2011cd",
        how="inner",
        validate="one_to_one",
    )
    observed_columns = [f"observed_{label}_gbp" for label in QUANTILE_LABELS]
    observed = direct.loc[:, observed_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    invalid = (
        ~np.isfinite(observed).all(axis=1)
        | (observed <= 0.0).any(axis=1)
        | (np.diff(observed, axis=1) <= 0.0).any(axis=1)
    )
    if invalid.any():
        codes = direct.loc[invalid, "lsoa21cd"].astype(str).tolist()[:10]
        raise ValueError(f"Invalid quantile rows in direct sample, examples: {codes}")
    for column in (
        "msoa_income_mean",
        "fuel_poverty_households",
        "coverage_property_count",
        "iod_total_population",
        "abis_income_coverage_pct",
    ):
        direct[column] = pd.to_numeric(direct[column], errors="coerce")
    if direct[["msoa_income_mean", "fuel_poverty_households"]].isna().any().any():
        raise ValueError("Direct sample has missing MSOA means or household weights.")
    if (direct[["msoa_income_mean", "fuel_poverty_households"]] <= 0.0).any().any():
        raise ValueError("Direct sample has non-positive MSOA means or household weights.")
    return direct.sort_values("lsoa21cd").reset_index(drop=True), context


def coverage_audit(direct: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    direct_codes = set(direct["lsoa21cd"].astype(str))
    rows = []
    for ladcd, group in context.groupby("ladcd", sort=True):
        matched = group["lsoa21cd"].astype(str).isin(direct_codes)
        matched_group = group.loc[matched]
        direct_coverage = direct.loc[direct["ladcd"].eq(ladcd), "abis_income_coverage_pct"]
        rows.append(
            {
                "ladcd": ladcd,
                "ladnm": group["ladnm"].iloc[0],
                "current_lsoa_count": int(len(group)),
                "direct_match_lsoa_count": int(matched.sum()),
                "unmatched_lsoa_count": int((~matched).sum()),
                "direct_match_share_pct": float(matched.mean() * 100.0),
                "current_coverage_properties": int(group["coverage_property_count"].sum()),
                "direct_match_coverage_properties": int(matched_group["coverage_property_count"].sum()),
                "direct_match_property_share_pct": float(
                    matched_group["coverage_property_count"].sum()
                    / group["coverage_property_count"].sum()
                    * 100.0
                ),
                "median_abis_income_coverage_pct": float(direct_coverage.median()),
                "direct_lsoa_below_90pct_coverage": int((direct_coverage < 90.0).sum()),
                "direct_lsoa_below_95pct_coverage": int((direct_coverage < 95.0).sum()),
            }
        )
    all_group = context
    all_matched = all_group["lsoa21cd"].astype(str).isin(direct_codes)
    all_direct_coverage = direct["abis_income_coverage_pct"]
    rows.append(
        {
            "ladcd": "ALL_SIX",
            "ladnm": "Six-area total",
            "current_lsoa_count": int(len(all_group)),
            "direct_match_lsoa_count": int(all_matched.sum()),
            "unmatched_lsoa_count": int((~all_matched).sum()),
            "direct_match_share_pct": float(all_matched.mean() * 100.0),
            "current_coverage_properties": int(all_group["coverage_property_count"].sum()),
            "direct_match_coverage_properties": int(
                all_group.loc[all_matched, "coverage_property_count"].sum()
            ),
            "direct_match_property_share_pct": float(
                all_group.loc[all_matched, "coverage_property_count"].sum()
                / all_group["coverage_property_count"].sum()
                * 100.0
            ),
            "median_abis_income_coverage_pct": float(all_direct_coverage.median()),
            "direct_lsoa_below_90pct_coverage": int((all_direct_coverage < 90.0).sum()),
            "direct_lsoa_below_95pct_coverage": int((all_direct_coverage < 95.0).sum()),
        }
    )
    return pd.DataFrame(rows)


def attach_calibration(
    fits: pd.DataFrame, direct: pd.DataFrame, context: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata_columns = [
        "lsoa21cd",
        "lsoa21nm",
        "msoa21cd",
        "msoa21nm",
        "ladcd",
        "ladnm",
        "msoa_income_mean",
        "fuel_poverty_households",
        "coverage_property_count",
        "iod_total_population",
        "abis_income_coverage_pct",
        *[f"observed_{label}_gbp" for label in QUANTILE_LABELS],
    ]
    enriched = fits.merge(
        direct.loc[:, metadata_columns], on="lsoa21cd", how="left", validate="many_to_one"
    )
    current_counts = context.groupby("msoa21cd", sort=True).size().rename("current_lsoa_count")
    direct_counts = direct.groupby("msoa21cd", sort=True).size().rename("direct_lsoa_count")
    geography = pd.concat([current_counts, direct_counts], axis=1).fillna(0)
    geography["direct_lsoa_count"] = geography["direct_lsoa_count"].astype(int)
    geography["geography_complete"] = geography["current_lsoa_count"].eq(
        geography["direct_lsoa_count"]
    )

    calibration_rows: list[dict[str, object]] = []
    for (family, msoa21cd), group in enriched.groupby(["family", "msoa21cd"], sort=True):
        geo = geography.loc[msoa21cd]
        fit_complete = bool(group["fit_usable"].fillna(False).all())
        eligible = bool(geo["geography_complete"] and fit_complete)
        weights = group["fuel_poverty_households"].to_numpy(float)
        means = group["raw_mean_gbp"].to_numpy(float)
        target_values = group["msoa_income_mean"].dropna().unique()
        if len(target_values) != 1:
            raise ValueError(f"MSOA {msoa21cd} does not have one official mean.")
        target = float(target_values[0])
        raw_weighted_mean = (
            float(np.average(means, weights=weights))
            if fit_complete and np.isfinite(means).all()
            else math.nan
        )
        scale = target / raw_weighted_mean if eligible and raw_weighted_mean > 0 else math.nan
        reconciled = raw_weighted_mean * scale if np.isfinite(scale) else math.nan
        calibration_rows.append(
            {
                "family": family,
                "msoa21cd": msoa21cd,
                "msoa21nm": group["msoa21nm"].iloc[0],
                "ladcd": group["ladcd"].iloc[0],
                "ladnm": group["ladnm"].iloc[0],
                "current_lsoa_count": int(geo["current_lsoa_count"]),
                "direct_lsoa_count": int(geo["direct_lsoa_count"]),
                "geography_complete": bool(geo["geography_complete"]),
                "fit_complete": fit_complete,
                "calibration_eligible": eligible,
                "household_weight_sum": float(weights.sum()),
                "raw_household_weighted_mean_gbp": raw_weighted_mean,
                "official_msoa_ahc_mean_gbp": target,
                "common_scale_factor": scale,
                "reconciled_weighted_mean_gbp": reconciled,
                "reconciliation_abs_error_gbp": abs(reconciled - target)
                if np.isfinite(reconciled)
                else math.nan,
            }
        )
    calibration = pd.DataFrame(calibration_rows)
    enriched = enriched.merge(
        calibration.loc[:, ["family", "msoa21cd", "calibration_eligible", "common_scale_factor"]],
        on=["family", "msoa21cd"],
        how="left",
        validate="many_to_one",
    )
    enriched["calibrated_mean_gbp"] = (
        enriched["raw_mean_gbp"] * enriched["common_scale_factor"]
    )
    for label in QUANTILE_LABELS:
        enriched[f"calibrated_{label}_gbp"] = (
            enriched[f"fitted_{label}_gbp"] * enriched["common_scale_factor"]
        )
    return enriched, calibration


def build_quantile_residuals(enriched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fixed = [
        "lsoa21cd",
        "lsoa21nm",
        "msoa21cd",
        "ladcd",
        "ladnm",
        "family",
        "fit_usable",
        "optimizer_success",
    ]
    for label, probability in zip(QUANTILE_LABELS, PROBABILITIES):
        part = enriched.loc[:, fixed].copy()
        part["probability"] = probability
        part["quantile"] = label.upper()
        part["observed_gbp"] = enriched[f"observed_{label}_gbp"]
        part["fitted_gbp"] = enriched[f"fitted_{label}_gbp"]
        part["residual_gbp"] = part["fitted_gbp"] - part["observed_gbp"]
        part["absolute_percentage_error_pct"] = (
            part["residual_gbp"].abs() / part["observed_gbp"] * 100.0
        )
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def _series_quantile(series: pd.Series, probability: float) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.quantile(probability)) if len(values) else math.nan


def build_comparison_summary(
    enriched: pd.DataFrame, residuals: pd.DataFrame, calibration: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    n_parameters = {"gb2": 4, "dagum": 3, "singh_maddala": 3, "lognormal": 2}
    for family in FAMILIES:
        fits = enriched.loc[enriched["family"].eq(family)].copy()
        usable_fits = fits.loc[fits["fit_usable"]].copy()
        quantiles = residuals.loc[
            residuals["family"].eq(family) & residuals["fit_usable"]
        ].copy()
        scales = calibration.loc[
            calibration["family"].eq(family) & calibration["calibration_eligible"]
        ].copy()
        p10 = quantiles.loc[quantiles["probability"].eq(0.1), "absolute_percentage_error_pct"]
        p90 = quantiles.loc[quantiles["probability"].eq(0.9), "absolute_percentage_error_pct"]
        rows.append(
            {
                "family": family,
                "role": "candidate" if family in SPASOVA_FAMILIES else "legacy_benchmark",
                "n_parameters": n_parameters[family],
                "lsoa_count": int(len(fits)),
                "fit_usable_count": int(fits["fit_usable"].sum()),
                "fit_usable_rate": float(fits["fit_usable"].mean()),
                "optimizer_success_count": int(fits["optimizer_success"].sum()),
                "optimizer_success_rate": float(fits["optimizer_success"].mean()),
                "parameter_at_bound_count": int(fits["parameter_at_bound"].sum()),
                "parameter_at_bound_rate": float(fits["parameter_at_bound"].mean()),
                "median_lsoa_mape_pct": float(usable_fits["lsoa_mape_pct"].median()),
                "p90_lsoa_mape_pct": _series_quantile(usable_fits["lsoa_mape_pct"], 0.90),
                "p95_lsoa_mape_pct": _series_quantile(usable_fits["lsoa_mape_pct"], 0.95),
                "median_p10_ape_pct": float(p10.median()),
                "p90_p10_ape_pct": _series_quantile(p10, 0.90),
                "median_p90_ape_pct": float(p90.median()),
                "p90_p90_ape_pct": _series_quantile(p90, 0.90),
                "median_rms_log_quantile_error": float(
                    usable_fits["rms_log_quantile_error"].median()
                ),
                "complete_msoa_calibration_count": int(len(scales)),
                "median_common_scale_factor": float(scales["common_scale_factor"].median())
                if len(scales)
                else math.nan,
                "p05_common_scale_factor": _series_quantile(scales["common_scale_factor"], 0.05),
                "p95_common_scale_factor": _series_quantile(scales["common_scale_factor"], 0.95),
                "min_common_scale_factor": float(scales["common_scale_factor"].min())
                if len(scales)
                else math.nan,
                "max_common_scale_factor": float(scales["common_scale_factor"].max())
                if len(scales)
                else math.nan,
                "max_msoa_reconciliation_abs_error_gbp": float(
                    scales["reconciliation_abs_error_gbp"].max()
                )
                if len(scales)
                else math.nan,
            }
        )
    summary = pd.DataFrame(rows)
    candidate = summary.loc[
        summary["role"].eq("candidate")
        & summary["fit_usable_rate"].ge(0.99)
        & summary["optimizer_success_rate"].ge(0.95)
    ].copy()
    summary["selection_note"] = "not evaluated"
    if len(candidate):
        raw_best = candidate.sort_values("median_lsoa_mape_pct").iloc[0]
        selected_family = str(raw_best["family"])
        decision = "lowest median LSOA P10-P90 MAPE"
        if selected_family == "gb2":
            simpler = candidate.loc[candidate["n_parameters"].eq(3)].sort_values(
                "median_lsoa_mape_pct"
            )
            if len(simpler):
                simple_best = simpler.iloc[0]
                within_five = float(simple_best["median_lsoa_mape_pct"]) <= 1.05 * float(
                    raw_best["median_lsoa_mape_pct"]
                )
                p10_not_materially_worse = float(simple_best["median_p10_ape_pct"]) <= 1.05 * float(
                    raw_best["median_p10_ape_pct"]
                )
                if within_five and p10_not_materially_worse:
                    selected_family = str(simple_best["family"])
                    decision = "three-parameter preference within locked 5% tolerance"
        summary.loc[summary["family"].eq(selected_family), "selection_note"] = (
            f"provisional primary: {decision}"
        )
        summary.loc[
            summary["role"].eq("candidate") & ~summary["family"].eq(selected_family),
            "selection_note",
        ] = "candidate sensitivity"
        summary.loc[summary["family"].eq("lognormal"), "selection_note"] = "legacy benchmark only"
    return summary


def build_quantile_summary(residuals: pd.DataFrame) -> pd.DataFrame:
    grouped = residuals.loc[residuals["fit_usable"]].groupby(
        ["family", "probability", "quantile"], sort=True
    )
    rows = []
    for keys, group in grouped:
        error = group["absolute_percentage_error_pct"]
        residual = group["residual_gbp"]
        rows.append(
            {
                "family": keys[0],
                "probability": keys[1],
                "quantile": keys[2],
                "lsoa_count": int(len(group)),
                "median_absolute_percentage_error_pct": float(error.median()),
                "p90_absolute_percentage_error_pct": _series_quantile(error, 0.90),
                "p95_absolute_percentage_error_pct": _series_quantile(error, 0.95),
                "median_signed_residual_gbp": float(residual.median()),
            }
        )
    return pd.DataFrame(rows)


def build_lad_summary(enriched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (family, ladcd), group in enriched.groupby(["family", "ladcd"], sort=True):
        usable = group.loc[group["fit_usable"]]
        rows.append(
            {
                "family": family,
                "ladcd": ladcd,
                "ladnm": group["ladnm"].iloc[0],
                "lsoa_count": int(len(group)),
                "fit_usable_rate": float(group["fit_usable"].mean()),
                "optimizer_success_rate": float(group["optimizer_success"].mean()),
                "median_lsoa_mape_pct": float(usable["lsoa_mape_pct"].median()),
                "p90_lsoa_mape_pct": _series_quantile(usable["lsoa_mape_pct"], 0.90),
                "median_p10_ape_pct": float(usable["ape_p10_pct"].median()),
                "median_p90_ape_pct": float(usable["ape_p90_pct"].median()),
                "median_raw_mean_gbp": float(usable["raw_mean_gbp"].median()),
            }
        )
    return pd.DataFrame(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workbook",
        type=Path,
        default=repo_root / "data" / "LSOA_income.xlsx",
    )
    parser.add_argument(
        "--context",
        type=Path,
        default=repo_root
        / "outputs"
        / "six_area_income_context_v1"
        / "run_20260724_02"
        / "analytical"
        / "lsoa_income_context.csv",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    workbook = args.workbook.resolve()
    context_csv = args.context.resolve()
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    direct, context = load_inputs(workbook, context_csv)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        direct = direct.head(args.limit).copy()
    audit = coverage_audit(direct, context) if args.limit is None else pd.DataFrame()
    items = [
        FitInput(
            lsoa21cd=str(row.lsoa21cd),
            observed_gbp=tuple(
                float(getattr(row, f"observed_{label}_gbp")) for label in QUANTILE_LABELS
            ),
        )
        for row in direct.itertuples(index=False)
    ]

    fit_rows: list[dict[str, object]] = []
    if args.workers == 1:
        for index, item in enumerate(items, start=1):
            fit_rows.extend(_fit_one_lsoa(item))
            if index % 50 == 0 or index == len(items):
                print(f"fitted {index}/{len(items)} LSOAs", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_fit_one_lsoa, item): item.lsoa21cd for item in items}
            for index, future in enumerate(as_completed(futures), start=1):
                fit_rows.extend(future.result())
                if index % 50 == 0 or index == len(items):
                    print(f"fitted {index}/{len(items)} LSOAs", flush=True)
    fits = pd.DataFrame(fit_rows).sort_values(["lsoa21cd", "family"]).reset_index(drop=True)
    enriched, calibration = attach_calibration(fits, direct, context)
    enriched = enriched.sort_values(["lsoa21cd", "family"]).reset_index(drop=True)
    residuals = build_quantile_residuals(enriched).sort_values(
        ["lsoa21cd", "family", "probability"]
    )
    comparison = build_comparison_summary(enriched, residuals, calibration)
    quantile_summary = build_quantile_summary(residuals)
    lad_summary = build_lad_summary(enriched)

    direct.to_csv(output / "direct_lsoa_input.csv", index=False)
    if len(audit):
        audit.to_csv(output / "direct_match_coverage_audit.csv", index=False)
    enriched.to_csv(output / "lsoa_model_fits.csv", index=False)
    residuals.to_csv(output / "lsoa_quantile_residuals.csv", index=False)
    comparison.to_csv(output / "model_comparison_summary.csv", index=False)
    quantile_summary.to_csv(output / "quantile_fit_summary.csv", index=False)
    lad_summary.to_csv(output / "model_comparison_by_lad.csv", index=False)
    calibration.sort_values(["family", "msoa21cd"]).to_csv(
        output / "msoa_calibration_diagnostics.csv", index=False
    )

    selected = comparison.loc[
        comparison["selection_note"].str.startswith("provisional primary", na=False), "family"
    ]
    usable_counts = {
        row.family: int(row.fit_usable_count) for row in comparison.itertuples(index=False)
    }
    summary = {
        "run_kind": "independent_direct_match_mqd_pilot",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "method_reference": "Spasova (2024), doi:10.1007/s10614-023-10505-0",
        "workbook": {"path": str(workbook), "sha256": sha256_file(workbook)},
        "accepted_context": {"path": str(context_csv), "sha256": sha256_file(context_csv)},
        "current_lsoa_count": int(len(context)),
        "direct_match_lsoa_count": int(len(direct)),
        "unmatched_lsoa_count": int(len(context) - len(direct)) if args.limit is None else None,
        "families": list(FAMILIES),
        "candidate_families": list(SPASOVA_FAMILIES),
        "provisional_primary_family": str(selected.iloc[0]) if len(selected) == 1 else None,
        "fit_usable_counts": usable_counts,
        "workers": int(args.workers),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
    }
    write_json(output / "run_summary.json", summary)
    print(comparison.to_string(index=False), flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
