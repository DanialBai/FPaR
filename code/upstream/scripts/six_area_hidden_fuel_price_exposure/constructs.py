"""Pure mathematics for robust WP5 misalignment and descriptive classes."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .config import (
    HIGH_RISK_QUANTILE,
    NOT_HIGH_FP_QUANTILE,
    QUANTILE_METHOD,
    STRICT_LOW_FP_QUANTILE,
)
from .support import NOT_ASSESSABLE, apply_not_assessable_nulls


DERIVED_CONSTRUCT_COLUMNS = (
    "robust_risk_scale",
    "robust_official_visibility_scale",
    "robust_visibility_misalignment",
    "risk_P75_threshold",
    "official_FP_P25_threshold",
    "official_FP_P75_threshold",
    "risk_margin_P75",
    "not_high_fp_margin_P75",
    "strict_low_fp_margin_P25",
    "joint_not_high_margin",
    "joint_strict_margin",
    "high_future_risk",
    "not_high_official_fuel_poverty",
    "low_official_fuel_poverty",
    "hidden_fuel_price_exposure_broad",
    "hidden_fuel_price_exposure_strict",
)


def type7_quantile(values, quantile: float) -> float:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("quantile input must be a non-empty vector")
    if not np.isfinite(array).all():
        raise ValueError("quantile values must be finite")
    if not 0 <= float(quantile) <= 1:
        raise ValueError("quantile must lie in [0, 1]")
    return float(np.quantile(array, float(quantile), method=QUANTILE_METHOD))


def grouped_inverse_cdf_quantile(values, weights, quantile: float) -> float:
    values_array = np.asarray(values, dtype=float)
    weights_array = np.asarray(weights, dtype=float)
    if values_array.ndim != 1 or weights_array.ndim != 1:
        raise ValueError("weighted quantile inputs must be vectors")
    if values_array.size == 0 or values_array.size != weights_array.size:
        raise ValueError("weighted quantile inputs must have equal non-zero length")
    if not np.isfinite(values_array).all() or not np.isfinite(weights_array).all():
        raise ValueError("weighted quantile inputs must be finite")
    if (weights_array < 0).any() or weights_array.sum() <= 0:
        raise ValueError("weighted quantile weights must be non-negative with positive sum")
    if not 0 <= float(quantile) <= 1:
        raise ValueError("quantile must lie in [0, 1]")
    grouped = (
        pd.DataFrame({"value": values_array, "weight": weights_array})
        .groupby("value", sort=True, as_index=False)["weight"]
        .sum()
    )
    cumulative = grouped["weight"].cumsum() / grouped["weight"].sum()
    position = int(np.searchsorted(cumulative.to_numpy(), float(quantile), side="left"))
    position = min(position, len(grouped) - 1)
    return float(grouped.iloc[position]["value"])


def _fp_column(frame: pd.DataFrame) -> str:
    candidates = (
        "official_fuel_poverty_rate_2024",
        "official_fuel_poverty_rate",
    )
    present = [column for column in candidates if column in frame]
    if len(present) != 1:
        raise ValueError("exactly one official fuel-poverty rate column is required")
    return present[0]


def _empty_boolean(size: int) -> pd.Series:
    return pd.Series(pd.array([pd.NA] * size, dtype="boolean"))


def add_hidden_exposure_constructs(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the locked within-LAD robust contrast and broad/strict classes."""
    required = {
        "ladcd",
        "mean_property_FPaR_P90_core_eligible",
        "hidden_exposure_assessability_status",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"construct input is missing columns: {missing}")
    fp_column = _fp_column(frame)
    result = frame.copy().reset_index(drop=True)
    for column in DERIVED_CONSTRUCT_COLUMNS[:11]:
        result[column] = np.nan
    for column in DERIVED_CONSTRUCT_COLUMNS[11:]:
        result[column] = _empty_boolean(len(result))

    assessable = ~result["hidden_exposure_assessability_status"].eq(NOT_ASSESSABLE)
    risk_all = pd.to_numeric(
        result["mean_property_FPaR_P90_core_eligible"], errors="coerce"
    )
    fp_all = pd.to_numeric(result[fp_column], errors="coerce")
    if risk_all.loc[assessable].isna().any() or fp_all.loc[assessable].isna().any():
        raise ValueError("assessable risk and official fuel poverty must be finite")
    if (~np.isfinite(risk_all.loc[assessable])).any() or (
        ~np.isfinite(fp_all.loc[assessable])
    ).any():
        raise ValueError("assessable risk and official fuel poverty must be finite")
    if (risk_all.loc[assessable] < 0).any():
        raise ValueError("risk must be non-negative for log-one-plus transform")
    if ((fp_all.loc[assessable] < 0) | (fp_all.loc[assessable] > 1)).any():
        raise ValueError("official fuel-poverty rate must lie in [0, 1]")

    for ladcd, index in result.loc[assessable].groupby("ladcd", sort=True).groups.items():
        positions = list(index)
        risk = risk_all.loc[positions].to_numpy(dtype=float)
        fp = fp_all.loc[positions].to_numpy(dtype=float)
        log_risk = np.log1p(risk)
        risk_iqr = type7_quantile(risk, 0.75) - type7_quantile(risk, 0.25)
        log_risk_iqr = type7_quantile(log_risk, 0.75) - type7_quantile(log_risk, 0.25)
        fp_iqr = type7_quantile(fp, 0.75) - type7_quantile(fp, 0.25)
        if min(risk_iqr, log_risk_iqr, fp_iqr) <= 0:
            raise ValueError(f"positive IQR is required for LAD {ladcd}")
        risk_p75 = type7_quantile(risk, HIGH_RISK_QUANTILE)
        fp_p25 = type7_quantile(fp, STRICT_LOW_FP_QUANTILE)
        fp_p75 = type7_quantile(fp, NOT_HIGH_FP_QUANTILE)
        z_risk = (log_risk - float(np.median(log_risk))) / log_risk_iqr
        z_fp = (fp - float(np.median(fp))) / fp_iqr
        risk_margin = (risk - risk_p75) / risk_iqr
        not_high_margin = (fp_p75 - fp) / fp_iqr
        strict_margin = (fp_p25 - fp) / fp_iqr
        high = risk >= risk_p75
        not_high = fp < fp_p75
        low = fp <= fp_p25

        result.loc[positions, "robust_risk_scale"] = z_risk
        result.loc[positions, "robust_official_visibility_scale"] = z_fp
        result.loc[positions, "robust_visibility_misalignment"] = z_risk - z_fp
        result.loc[positions, "risk_P75_threshold"] = risk_p75
        result.loc[positions, "official_FP_P25_threshold"] = fp_p25
        result.loc[positions, "official_FP_P75_threshold"] = fp_p75
        result.loc[positions, "risk_margin_P75"] = risk_margin
        result.loc[positions, "not_high_fp_margin_P75"] = not_high_margin
        result.loc[positions, "strict_low_fp_margin_P25"] = strict_margin
        result.loc[positions, "joint_not_high_margin"] = np.minimum(
            risk_margin, not_high_margin
        )
        result.loc[positions, "joint_strict_margin"] = np.minimum(
            risk_margin, strict_margin
        )
        result.loc[positions, "high_future_risk"] = high
        result.loc[positions, "not_high_official_fuel_poverty"] = not_high
        result.loc[positions, "low_official_fuel_poverty"] = low
        result.loc[positions, "hidden_fuel_price_exposure_broad"] = high & not_high
        result.loc[positions, "hidden_fuel_price_exposure_strict"] = high & low

    for column in DERIVED_CONSTRUCT_COLUMNS[11:]:
        result[column] = result[column].astype("boolean")
    result = apply_not_assessable_nulls(result, DERIVED_CONSTRUCT_COLUMNS)
    strict = result["hidden_fuel_price_exposure_strict"].fillna(False)
    broad = result["hidden_fuel_price_exposure_broad"].fillna(False)
    if (strict & ~broad).any():
        raise ValueError("strict hidden-exposure class must be nested in broad class")
    return result


def threshold_stability(
    central: pd.arrays.BooleanArray | pd.Series,
    variants: Mapping[str, pd.arrays.BooleanArray | pd.Series],
) -> pd.Series:
    central_series = pd.Series(central, dtype="boolean").reset_index(drop=True)
    comparisons = []
    for name, values in sorted(variants.items()):
        series = pd.Series(values, dtype="boolean").reset_index(drop=True)
        if len(series) != len(central_series):
            raise ValueError(f"threshold variant length differs: {name}")
        comparisons.append(series)
    labels = []
    for position, value in enumerate(central_series):
        variant_values = [series.iloc[position] for series in comparisons]
        if pd.isna(value) or any(pd.isna(item) for item in variant_values):
            labels.append(pd.NA)
        elif all(bool(item) == bool(value) for item in variant_values):
            labels.append("stable_member" if bool(value) else "stable_nonmember")
        else:
            labels.append("threshold_sensitive")
    return pd.Series(labels, dtype="string")
