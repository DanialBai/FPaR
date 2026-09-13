"""Lognormal LSOA income distribution and SAP energy-cost helpers.

Used by build_lsoa_income_distributions.py to:
- Parameterise an LSOA-level lognormal income distribution Y_l ~ Lognormal(mu_l, sigma_l^2)
  where the optimiser searches over (mean_income_l, sigma_l) and we recover
  mu_l = ln(mean_income_l) - 0.5 * sigma_l^2.
- Build a per-MSOA objective combining (i) the deviation between weighted LSOA
  mean income and the official MSOA disposable income after housing costs and
  (ii) a lambda-weighted penalty pulling the lognormal lower-tail probability
  below the IoD threshold toward the IoD income deprivation score.
- Reverse the SAP cost-of-energy factor to a property-level required energy
  cost (model_energy_cost_from_sap).

The thresholds, sigma seeds, parameter bounds and SAP constants are kept here
so the driver script reads cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


FUEL_POVERTY_RESIDUAL_LINE: float = 19009.0
IOD_TAIL_THRESHOLD: float = 22177.0
D_PARAM: float = 0.2
SAP_BREAK: float = 43.265
LOG_IOD_TAIL_THRESHOLD: float = float(np.log(IOD_TAIL_THRESHOLD))
# Widened from (0.15, 0.9) to (0.10, 1.4) following the May 2026 review:
# at the previous upper bound ~24% of LSOAs sat exactly at sigma=0.9, biting
# the binding constraint that limits how much lower-tail mass the model can
# support. Widening reveals the unconstrained shape of within-LSOA dispersion.
SIGMA_BOUNDS: tuple[float, float] = (0.10, 1.4)
MEAN_BOUNDS_FACTOR: tuple[float, float] = (0.6, 1.6)
DEFAULT_SIGMA_SEEDS: tuple[float, ...] = (0.20, 0.35, 0.50, 0.70, 1.00)

LBFGSB_OPTIONS: dict = {"ftol": 1e-12, "gtol": 1e-10, "maxiter": 2000}
SLSQP_OPTIONS: dict = {"ftol": 1e-12, "maxiter": 2000}


@dataclass
class MSOAFitResult:
    """Container for the best optimisation result for one MSOA at one lambda."""

    means: np.ndarray
    sigmas: np.ndarray
    mus: np.ndarray
    tail_probs_under_iod_threshold: np.ndarray
    objective_value: float
    msoa_term: float
    lsoa_term: float
    success: bool
    method: str
    sigma_seed: float
    n_iter: int


def _pack_bounds(k: int, msoa_income: float) -> list[tuple[float, float]]:
    mean_lo = MEAN_BOUNDS_FACTOR[0] * msoa_income
    mean_hi = MEAN_BOUNDS_FACTOR[1] * msoa_income
    bounds: list[tuple[float, float]] = []
    for _ in range(k):
        bounds.append((mean_lo, mean_hi))
        bounds.append(SIGMA_BOUNDS)
    return bounds


def compute_terms(
    means: np.ndarray,
    sigmas: np.ndarray,
    n_arr: np.ndarray,
    msoa_income: float,
    income_score_arr: np.ndarray,
) -> tuple[float, float]:
    """Return (msoa_term, lsoa_term) without applying the lambda multiplier.

    msoa_term = (ln(weighted_mean) - ln(msoa_income))^2
    lsoa_term = sum_l (N_l / sum_N) * (P(Y_l < 22177) - income_score_l)^2

    The IoD income deprivation score enters as a direct L2 soft constraint on
    the lower-tail probability at GBP 22,177. The GBP 19,009 residual fuel
    poverty line is retained for later LILEE-like comparison and official LSOA
    fuel poverty evidence is used later for lambda selection, not as the inner
    optimisation target.
    """

    mus = np.log(means) - 0.5 * sigmas ** 2
    total_n = float(n_arr.sum())
    weighted_mean = float((n_arr * means).sum() / total_n)
    msoa_term = float((np.log(weighted_mean) - np.log(msoa_income)) ** 2)

    tail_probs = norm.cdf((LOG_IOD_TAIL_THRESHOLD - mus) / sigmas)
    weights = n_arr / total_n
    diffs = tail_probs - income_score_arr
    lsoa_term = float(np.sum(weights * diffs ** 2))
    return msoa_term, lsoa_term


def _objective(
    params: np.ndarray,
    n_arr: np.ndarray,
    msoa_income: float,
    income_score_arr: np.ndarray,
    lam: float,
) -> float:
    msoa_term, lsoa_term = compute_terms(
        means=params[0::2],
        sigmas=params[1::2],
        n_arr=n_arr,
        msoa_income=msoa_income,
        income_score_arr=income_score_arr,
    )
    return float(msoa_term + lam * lsoa_term)


def fit_msoa(
    n_arr: np.ndarray,
    msoa_income: float,
    income_score_arr: np.ndarray,
    lam: float,
    sigma_seeds: Iterable[float] = DEFAULT_SIGMA_SEEDS,
) -> MSOAFitResult:
    """Optimise (mean_income_l, sigma_l) for every LSOA in one MSOA at lambda lam.

    Tries L-BFGS-B first across the supplied sigma seeds, then falls back to
    SLSQP if no L-BFGS-B attempt produced a finite objective. The result with
    the lowest finite objective is returned.
    """

    n_arr = np.asarray(n_arr, dtype=float)
    income_score_arr = np.asarray(income_score_arr, dtype=float)
    k = n_arr.size
    bounds = _pack_bounds(k, msoa_income)

    best: MSOAFitResult | None = None

    def _try(method: str) -> None:
        nonlocal best
        options = LBFGSB_OPTIONS if method == "L-BFGS-B" else SLSQP_OPTIONS
        for seed in sigma_seeds:
            x0 = np.empty(2 * k)
            x0[0::2] = msoa_income
            x0[1::2] = float(seed)
            try:
                res = minimize(
                    _objective,
                    x0,
                    args=(n_arr, msoa_income, income_score_arr, lam),
                    method=method,
                    bounds=bounds,
                    options=options,
                )
            except Exception:
                continue
            if not np.isfinite(res.fun):
                continue
            if best is None or res.fun < best.objective_value:
                means = np.clip(res.x[0::2], bounds[0][0], bounds[0][1])
                sigmas = np.clip(res.x[1::2], SIGMA_BOUNDS[0], SIGMA_BOUNDS[1])
                mus = np.log(means) - 0.5 * sigmas ** 2
                tail_probs = norm.cdf((LOG_IOD_TAIL_THRESHOLD - mus) / sigmas)
                msoa_term, lsoa_term = compute_terms(
                    means=means,
                    sigmas=sigmas,
                    n_arr=n_arr,
                    msoa_income=msoa_income,
                    income_score_arr=income_score_arr,
                )
                best = MSOAFitResult(
                    means=means,
                    sigmas=sigmas,
                    mus=mus,
                    tail_probs_under_iod_threshold=tail_probs,
                    objective_value=float(res.fun),
                    msoa_term=float(msoa_term),
                    lsoa_term=float(lsoa_term),
                    success=bool(res.success),
                    method=method,
                    sigma_seed=float(seed),
                    n_iter=int(getattr(res, "nit", 0)),
                )

    _try("L-BFGS-B")
    if best is None:
        _try("SLSQP")

    if best is None:
        raise RuntimeError(
            "Optimisation failed for MSOA with msoa_income="
            f"{msoa_income}, lambda={lam}; no method/seed produced a finite objective."
        )
    return best


def ecf_from_sap(sap: np.ndarray) -> np.ndarray:
    """Reverse the SAP rating to the Energy Cost Factor used by the SAP model.

    For SAP >= 43.265 the SAP rating is linear in ECF; below the break point
    SAP is logarithmic in ECF. Both branches are continuous at 43.265.
    """

    sap = np.asarray(sap, dtype=float)
    high = (100.0 - sap) / 16.21
    low = np.power(10.0, (108.8 - sap) / 120.5)
    return np.where(sap >= SAP_BREAK, high, low)


def model_energy_cost_from_sap(
    sap: np.ndarray,
    total_floor_area: np.ndarray,
    d: float = D_PARAM,
) -> np.ndarray:
    """Required modelled energy cost backed out from SAP and floor area."""

    ecf = ecf_from_sap(sap)
    tfa = np.asarray(total_floor_area, dtype=float)
    return ecf * (tfa + 45.0) / d


def lognormal_cdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """CDF of Y ~ Lognormal(mu, sigma^2) evaluated at x (vectorised)."""

    x = np.asarray(x, dtype=float)
    return norm.cdf((np.log(x) - mu) / sigma)


def reconstruct_sap(
    model_cost: np.ndarray,
    total_floor_area: np.ndarray,
    original_sap: np.ndarray,
    d: float = D_PARAM,
) -> np.ndarray:
    """Invert model_energy_cost_from_sap back to SAP for QA self-consistency.

    The two SAP branches share a boundary at 43.265, so the QA check uses the
    original SAP to pick the matching inverse branch.
    """

    model_cost = np.asarray(model_cost, dtype=float)
    tfa = np.asarray(total_floor_area, dtype=float)
    original_sap = np.asarray(original_sap, dtype=float)
    ecf = model_cost * d / (tfa + 45.0)
    high = 100.0 - 16.21 * ecf
    low = 108.8 - 120.5 * np.log10(np.where(ecf > 0, ecf, np.nan))
    return np.where(original_sap >= SAP_BREAK, high, low)
