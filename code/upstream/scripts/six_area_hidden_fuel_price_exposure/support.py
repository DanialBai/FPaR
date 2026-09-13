"""Assessability rules applied before any WP5 outcome classification."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .config import HIGH_SUPPORT_FLOOR, SUPPORT_CLASSIFICATION_FLOOR


NOT_ASSESSABLE = "hidden_exposure_not_assessable"
BOUNDED_SUPPORT = "hidden_exposure_bounded_incomplete_support"
HIGH_SUPPORT = "hidden_exposure_assessable_high_support"
ALLOWED_STATUSES = (NOT_ASSESSABLE, BOUNDED_SUPPORT, HIGH_SUPPORT)


def _validated_counts(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    required = {"coverage_property_count", "core_risk_eligible_count"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"support input is missing columns: {missing}")
    coverage = pd.to_numeric(frame["coverage_property_count"], errors="coerce")
    core = pd.to_numeric(frame["core_risk_eligible_count"], errors="coerce")
    if coverage.isna().any() or core.isna().any():
        raise ValueError("support counts must be finite")
    if (~np.isfinite(coverage)).any() or (~np.isfinite(core)).any():
        raise ValueError("support counts must be finite")
    if (coverage <= 0).any() or (core < 0).any() or (core > coverage).any():
        raise ValueError("support counts violate 0 <= core <= positive coverage")
    if not np.allclose(coverage, np.round(coverage), rtol=0.0, atol=1e-12):
        raise ValueError("coverage counts must be integral-equivalent")
    if not np.allclose(core, np.round(core), rtol=0.0, atol=1e-12):
        raise ValueError("core counts must be integral-equivalent")
    return coverage.astype("int64"), core.astype("int64")


def assign_assessability(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with support share and the locked three-way status."""
    result = frame.copy()
    coverage, core = _validated_counts(result)
    share = core.astype(float) / coverage.astype(float)
    result["coverage_property_count"] = coverage
    result["core_risk_eligible_count"] = core
    result["core_eligible_share_of_coverage"] = share
    result["hidden_exposure_assessability_status"] = np.select(
        [share < SUPPORT_CLASSIFICATION_FLOOR, share < HIGH_SUPPORT_FLOOR],
        [NOT_ASSESSABLE, BOUNDED_SUPPORT],
        default=HIGH_SUPPORT,
    )
    return result


def support_sensitivity_mask(shares: pd.Series, floor: float) -> pd.Series:
    numeric = pd.to_numeric(shares, errors="coerce")
    if numeric.isna().any() or (~np.isfinite(numeric)).any():
        raise ValueError("support shares must be finite")
    if ((numeric < 0) | (numeric > 1)).any():
        raise ValueError("support shares must lie in [0, 1]")
    if not 0 <= float(floor) <= 1:
        raise ValueError("support floor must lie in [0, 1]")
    return numeric.ge(float(floor))


def apply_not_assessable_nulls(
    frame: pd.DataFrame, derived_columns: Iterable[str]
) -> pd.DataFrame:
    """Null all derived values for LSOAs below the classification floor."""
    result = frame.copy()
    if "hidden_exposure_assessability_status" not in result:
        raise ValueError("assessability status is required before nulling")
    invalid_status = ~result["hidden_exposure_assessability_status"].isin(
        ALLOWED_STATUSES
    )
    if invalid_status.any():
        raise ValueError("unknown assessability status")
    mask = result["hidden_exposure_assessability_status"].eq(NOT_ASSESSABLE)
    for column in derived_columns:
        if column not in result:
            raise ValueError(f"derived column is missing: {column}")
        if pd.api.types.is_bool_dtype(result[column].dtype):
            result[column] = result[column].astype("boolean")
        result.loc[mask, column] = pd.NA
    return result


def validate_support_partition(frame: pd.DataFrame) -> None:
    required = {
        "core_eligible_share_of_coverage",
        "hidden_exposure_assessability_status",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"support partition is missing columns: {missing}")
    shares = pd.to_numeric(frame["core_eligible_share_of_coverage"], errors="coerce")
    if shares.isna().any() or ((shares < 0) | (shares > 1)).any():
        raise ValueError("support shares are invalid")
    expected = np.select(
        [shares < SUPPORT_CLASSIFICATION_FLOOR, shares < HIGH_SUPPORT_FLOOR],
        [NOT_ASSESSABLE, BOUNDED_SUPPORT],
        default=HIGH_SUPPORT,
    )
    observed = frame["hidden_exposure_assessability_status"].astype(str).to_numpy()
    if not np.array_equal(expected.astype(str), observed):
        raise ValueError("support statuses do not reconcile with locked boundaries")

