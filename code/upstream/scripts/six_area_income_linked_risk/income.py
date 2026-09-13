"""MQD/Dagum income attachment and baseline burden metrics.

Legacy lognormal helpers remain only for archived v1 regression tests; the v2
production path evaluates the explicit one- or two-component Dagum contract.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import exp

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from income_distribution_mqd import (
    component_arrays,
    dagum_mean,
    mixture_cdf,
    mixture_quantile,
)

from .config import (
    BURDEN_THRESHOLD,
    HIDDEN_EXPOSURE_STATUS,
    INCOME_ANCHORS,
    METRIC_INTERPRETATION,
    RISK_METRIC_COST_BASIS,
    STRUCTURAL_COST_BASIS,
    income_columns,
)


def _scalar_or_array(value: np.ndarray, *sources):
    if all(np.ndim(source) == 0 for source in sources):
        return float(np.asarray(value))
    return value


def lognormal_cdf(threshold, mu, sigma):
    """Evaluate a lognormal CDF with an exact zero/non-positive boundary."""
    threshold_array, mu_array, sigma_array = np.broadcast_arrays(
        np.asarray(threshold, dtype=float),
        np.asarray(mu, dtype=float),
        np.asarray(sigma, dtype=float),
    )
    if np.any(~np.isfinite(mu_array)) or np.any(~np.isfinite(sigma_array)):
        raise ValueError("mu and sigma must be finite")
    if np.any(sigma_array <= 0):
        raise ValueError("sigma must be positive")
    result = np.zeros(threshold_array.shape, dtype=float)
    positive = threshold_array > 0
    if np.any(positive):
        result[positive] = ndtr(
            (np.log(threshold_array[positive]) - mu_array[positive])
            / sigma_array[positive]
        )
    return _scalar_or_array(result, threshold, mu, sigma)


def lognormal_quantile(probability, mu, sigma):
    """Evaluate the accepted lognormal quantile for probabilities in (0, 1)."""
    probability_array, mu_array, sigma_array = np.broadcast_arrays(
        np.asarray(probability, dtype=float),
        np.asarray(mu, dtype=float),
        np.asarray(sigma, dtype=float),
    )
    if np.any(~np.isfinite(probability_array)) or np.any(
        (probability_array <= 0) | (probability_array >= 1)
    ):
        raise ValueError("lognormal quantile probability must lie strictly in (0, 1)")
    if np.any(~np.isfinite(mu_array)) or np.any(~np.isfinite(sigma_array)) or np.any(
        sigma_array <= 0
    ):
        raise ValueError("mu must be finite and sigma must be positive")
    result = np.exp(mu_array + sigma_array * ndtri(probability_array))
    return _scalar_or_array(result, probability, mu, sigma)


def validate_income_parameters(frame: pd.DataFrame, anchor: str) -> pd.DataFrame:
    if anchor not in INCOME_ANCHORS:
        raise ValueError(f"unknown income anchor: {anchor}")
    required = ("lsoa21cd", *income_columns(anchor))
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"income frame is missing columns: {missing}")
    if frame["lsoa21cd"].isna().any() or not frame["lsoa21cd"].is_unique:
        raise ValueError("income LSOA keys must be complete and unique")
    prefix = f"income_dist_{anchor}_"
    mean = pd.to_numeric(frame[f"{prefix}mean_income"], errors="coerce").to_numpy(float)
    if np.any(~np.isfinite(mean)) or np.any(mean <= 0):
        raise ValueError("income mean must be positive and finite")
    family = frame[f"{prefix}distribution_family"].astype(str)
    representation = frame[f"{prefix}distribution_representation"].astype(str)
    component_count = pd.to_numeric(frame[f"{prefix}component_count"], errors="coerce").to_numpy(float)
    if set(family) != {"dagum"}:
        raise ValueError("the v2 income family must be Dagum")
    if not set(representation) <= {
        "single_finite_variance_dagum", "finite_variance_dagum_mixture"
    }:
        raise ValueError("unknown Dagum distribution representation")
    runtime = pd.DataFrame(index=frame.index)
    for slot in (1, 2):
        for field in ("weight", "a", "b_gbp", "p"):
            runtime[f"income_component_{slot}_{field}"] = pd.to_numeric(
                frame[f"{prefix}component_{slot}_{field}"], errors="coerce"
            )
    weights, a, b, p = component_arrays(runtime)
    if not np.array_equal((weights > 0.0).sum(axis=1), component_count.astype(int)):
        raise ValueError("income component count differs from positive weights")
    if not np.array_equal(component_count.astype(int), np.where(representation.eq("single_finite_variance_dagum"), 1, 2)):
        raise ValueError("income representation and component count differ")
    reconstructed_mean = np.sum(weights * np.asarray(dagum_mean(a, b, p)), axis=1)
    if not np.allclose(reconstructed_mean, mean, rtol=1e-9, atol=1e-7):
        raise ValueError("stored income mean does not match Dagum component moments")
    observed_quantiles = []
    for percentile in (10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90):
        column = f"{prefix}q{percentile}"
        observed = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
        expected = np.asarray(mixture_quantile(percentile / 100.0, weights, a, b, p))
        if np.any(~np.isfinite(observed)) or np.any(observed <= 0):
            raise ValueError("income quantiles must be positive and finite")
        if not np.allclose(observed, expected, rtol=1e-9, atol=1e-7):
            raise ValueError(f"stored income quantile differs from mixture parameters: {column}")
        observed_quantiles.append(observed)
    if np.any(np.diff(np.vstack(observed_quantiles), axis=0) <= 0):
        raise ValueError("income quantiles must be strictly ordered")
    return frame


def attach_income_anchor(
    properties: pd.DataFrame, lsoa_income: pd.DataFrame, anchor: str
) -> pd.DataFrame:
    """Attach one accepted income row to every property without changing rows."""
    validate_income_parameters(lsoa_income, anchor)
    if properties["property_id"].isna().any() or not properties["property_id"].is_unique:
        raise ValueError("property IDs must be complete and unique before income attachment")
    prefix = f"income_dist_{anchor}_"
    geography = lsoa_income.loc[:, ["lsoa21cd", "msoa21cd", "ladcd", "ladnm"]]
    audit = properties.loc[:, ["property_id", "lsoa21cd", "msoa21cd", "ladcd", "ladnm"]].merge(
        geography,
        on="lsoa21cd",
        how="left",
        validate="many_to_one",
        suffixes=("", "_income"),
        indicator=True,
    )
    if not audit["_merge"].eq("both").all():
        raise ValueError("one or more properties lack an accepted LSOA income row")
    for column in ("msoa21cd", "ladcd", "ladnm"):
        left = audit[column].astype("string").fillna("<NA>")
        right = audit[f"{column}_income"].astype("string").fillna("<NA>")
        if not left.equals(right):
            raise ValueError(f"income geography differs for {column}")
    selected = lsoa_income.loc[:, ["lsoa21cd", *income_columns(anchor)]].copy()
    result = properties.merge(selected, on="lsoa21cd", how="left", validate="many_to_one")
    if len(result) != len(properties):
        raise ValueError("income attachment changed the property row count")
    rename = {
        f"{prefix}distribution_family": "income_distribution_family",
        f"{prefix}distribution_representation": "income_distribution_representation",
        f"{prefix}component_count": "income_component_count",
        f"{prefix}mean_income": "income_mean",
        f"{prefix}q10": "income_q10",
        f"{prefix}q50": "income_q50",
        f"{prefix}common_scale_factor": "income_common_scale_factor",
        f"{prefix}source_fit_mape_pct_weighted": "income_source_fit_mape_pct_weighted",
        f"{prefix}abis_income_coverage_pct_weighted": "income_abis_income_coverage_pct_weighted",
        f"{prefix}variance_constraint_binding_any": "income_variance_constraint_binding_any",
        f"{prefix}raw_mean_to_fitted_p50_ratio": "income_raw_mean_to_fitted_p50_ratio",
        f"{prefix}mapping_method": "income_mapping_method",
        f"{prefix}change_indicator": "income_change_indicator",
        **{
            f"{prefix}component_{slot}_{field}": f"income_component_{slot}_{field}"
            for slot in (1, 2)
            for field in ("weight", "a", "b_gbp", "p")
        },
    }
    result = result.rename(columns=rename)
    unused = [column for column in income_columns(anchor) if column not in rename]
    result = result.drop(columns=unused)
    result["income_anchor"] = anchor
    return result


def calculate_baseline_burden(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate coverage-wide baseline structural burden metrics."""
    required = {
        "structural_required_cost_index_s0",
        "structural_cost_basis",
        "income_mean",
        "income_distribution_family",
        "income_distribution_representation",
        "income_component_count",
        "income_q10",
        "income_q50",
        *(f"income_component_{slot}_{field}" for slot in (1, 2) for field in ("weight", "a", "b_gbp", "p")),
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"baseline burden input is missing columns: {missing}")
    result = frame.copy()
    cost = pd.to_numeric(
        result["structural_required_cost_index_s0"], errors="coerce"
    ).to_numpy(float)
    if np.any(~np.isfinite(cost)) or np.any(cost < 0):
        raise ValueError("structural baseline cost must be finite and non-negative")
    if set(result["structural_cost_basis"].dropna().astype(str)) != {
        STRUCTURAL_COST_BASIS
    }:
        raise ValueError("structural cost basis differs from the accepted contract")
    mean = pd.to_numeric(result["income_mean"], errors="coerce").to_numpy(float)
    q10 = pd.to_numeric(result["income_q10"], errors="coerce").to_numpy(float)
    q50 = pd.to_numeric(result["income_q50"], errors="coerce").to_numpy(float)
    if np.any(~np.isfinite(mean)) or np.any(mean <= 0) or np.any(q10 <= 0) or np.any(q50 <= 0):
        raise ValueError("income denominators must be positive and finite")
    weights, a, b, p = component_arrays(result)
    result["baseline_burden_at_mean_income"] = cost / mean
    result["baseline_burden_P50"] = cost / q50
    result["baseline_burden_P90"] = cost / q10
    result["baseline_threshold_prob_gt_10"] = mixture_cdf(
        cost / BURDEN_THRESHOLD, weights, a, b, p
    )
    zero = cost == 0
    for column in (
        "baseline_burden_at_mean_income",
        "baseline_burden_P50",
        "baseline_burden_P90",
        "baseline_threshold_prob_gt_10",
    ):
        result.loc[zero, column] = 0.0
    result["risk_metric_cost_basis"] = RISK_METRIC_COST_BASIS
    result["metric_interpretation"] = METRIC_INTERPRETATION
    result["downstream_hidden_exposure_status"] = HIDDEN_EXPOSURE_STATUS
    return result


def iter_baseline_burden_batches(
    frame: pd.DataFrame, *, batch_size: int
) -> Iterator[pd.DataFrame]:
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    for start in range(0, len(frame), batch_size):
        yield calculate_baseline_burden(frame.iloc[start : start + batch_size].copy())
