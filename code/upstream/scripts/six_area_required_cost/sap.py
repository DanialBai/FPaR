"""Method-version inference and direct inversion of published integer EERs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    METHOD_CLASSES,
    METHOD_REGISTRY_COLUMNS,
    STRUCTURAL_COST_BASIS,
)


def load_method_registry(path: Path) -> pd.DataFrame:
    """Load and validate the exact reviewed four-method registry."""
    registry = pd.read_csv(path, dtype={"method_class": "string"})
    if tuple(registry.columns) != METHOD_REGISTRY_COLUMNS:
        raise ValueError("method registry schema differs from the locked contract")
    if len(registry) != 4 or not registry["method_class"].is_unique:
        raise ValueError("method registry must contain four unique method rows")
    if tuple(registry["method_class"].astype(str)) != METHOD_CLASSES:
        raise ValueError("method registry order or method classes are not locked")
    if not registry["review_status"].eq("reviewed").all():
        raise ValueError("method registry contains a non-reviewed row")
    if not registry["source_url"].astype(str).str.startswith("https://").all():
        raise ValueError("method registry source URLs must use HTTPS")
    numeric = (
        "report_type",
        "linear_rating_min",
        "linear_intercept",
        "linear_slope",
        "log_intercept",
        "log_denominator",
        "energy_cost_deflator",
    )
    for column in numeric:
        values = pd.to_numeric(registry[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"method registry has invalid {column}")
    expected = {
        "rdsap_2012_inferred": (2, "sap_2012", 52, 0.42),
        "rdsap_10_inferred": (2, "sap_10", 44, 0.42),
        "sap_2012_inferred": (3, "sap_2012", 52, 0.42),
        "sap_10_inferred": (3, "sap_10", 44, 0.36),
    }
    for row in registry.itertuples(index=False):
        observed = (
            int(row.report_type),
            str(row.formula_family),
            int(row.linear_rating_min),
            float(row.energy_cost_deflator),
        )
        if observed != expected[str(row.method_class)]:
            raise ValueError(f"method registry constants differ for {row.method_class}")
    return registry


def infer_method_versions(
    frame: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    transition_mode: str = "central",
) -> pd.DataFrame:
    """Infer method class solely from report type and effective date."""
    if transition_mode not in {"central", "sap2012"}:
        raise ValueError("transition_mode must be central or sap2012")
    if set(registry["method_class"].astype(str)) != set(METHOD_CLASSES):
        raise ValueError("method registry does not contain the locked methods")
    report = pd.to_numeric(frame["report_type"], errors="coerce")
    date = pd.to_datetime(
        frame["effective_lodgement_date"], errors="coerce"
    ).dt.normalize()
    method = np.select(
        [
            report.eq(2) & date.lt(pd.Timestamp("2025-06-15")),
            report.eq(2) & date.ge(pd.Timestamp("2025-06-15")),
            report.eq(3) & date.lt(pd.Timestamp("2022-06-15")),
            report.eq(3) & date.ge(pd.Timestamp("2022-06-15")),
        ],
        [
            "rdsap_2012_inferred",
            "rdsap_10_inferred",
            "sap_2012_inferred",
            "sap_10_inferred",
        ],
        default="invalid",
    )
    uncertain = (
        report.eq(3)
        & date.ge(pd.Timestamp("2022-06-15"))
        & date.le(pd.Timestamp("2023-06-15"))
    )
    if transition_mode == "sap2012":
        method = np.where(uncertain, "sap_2012_inferred", method)
    return pd.DataFrame(
        {
            "inferred_method_class": pd.Series(method, index=frame.index, dtype="string"),
            "sap_version_transition_uncertain": uncertain.astype(bool),
        },
        index=frame.index,
    )


def forward_rating_from_ecf(ecf: float, formula_family: str) -> float:
    """Evaluate the published forward rating equation for a reference case."""
    value = float(ecf)
    if value < 0 or not math.isfinite(value):
        raise ValueError("ECF must be finite and non-negative")
    if formula_family == "sap_2012":
        return (
            100.0 - 13.95 * value
            if value <= 3.5
            else 117.0 - 121.0 * math.log10(value)
        )
    if formula_family == "sap_10":
        return (
            100.0 - 16.21 * value
            if value <= 3.5
            else 108.8 - 120.5 * math.log10(value)
        )
    raise ValueError(f"unknown formula family: {formula_family}")


def invert_integer_eer(frame: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    """Directly invert a published integer EER using its inferred method."""
    result = frame.copy()
    rating = pd.to_numeric(result["current_energy_efficiency"], errors="coerce")
    floor_area = pd.to_numeric(result["total_floor_area"], errors="coerce")
    method = result["inferred_method_class"].astype("string")
    specs = registry.set_index("method_class")
    family = method.map(specs["formula_family"])
    linear_min = pd.to_numeric(method.map(specs["linear_rating_min"]), errors="coerce")
    linear_intercept = pd.to_numeric(
        method.map(specs["linear_intercept"]), errors="coerce"
    )
    linear_slope = pd.to_numeric(method.map(specs["linear_slope"]), errors="coerce")
    log_intercept = pd.to_numeric(method.map(specs["log_intercept"]), errors="coerce")
    log_denominator = pd.to_numeric(
        method.map(specs["log_denominator"]), errors="coerce"
    )
    deflator = pd.to_numeric(
        method.map(specs["energy_cost_deflator"]), errors="coerce"
    )
    linear = rating.ge(linear_min)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ecf = np.where(
            linear,
            (linear_intercept - rating) / linear_slope,
            10.0 ** ((log_intercept - rating) / log_denominator),
        )
        baseline = ecf * (floor_area + 45.0) / deflator
    result["published_eer_integer"] = rating
    result["eer_formula_family"] = family.astype("string")
    result["eer_branch"] = pd.Series(
        np.where(linear, "linear", "log"), index=result.index, dtype="string"
    )
    result.loc[family.isna(), "eer_branch"] = pd.NA
    result["eer_break_value"] = family.map(
        {"sap_2012": 51.175, "sap_10": 43.265}
    )
    result["energy_cost_factor"] = ecf
    result["energy_cost_deflator"] = deflator
    result["structural_required_cost_index_s0"] = baseline
    result["structural_cost_basis"] = STRUCTURAL_COST_BASIS
    result["sap_zero_cost_flag"] = rating.eq(100.0) & np.isfinite(baseline)
    return result


def _codes_from_masks(masks: list[tuple[str, pd.Series]], index: pd.Index) -> pd.Series:
    buckets = [[] for _ in range(len(index))]
    for code, mask in masks:
        for position in np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False)):
            buckets[int(position)].append(code)
    return pd.Series(
        ["|".join(sorted(set(values))) for values in buckets],
        index=index,
        dtype="string",
    )


def build_required_cost_baseline(
    foundation: pd.DataFrame,
    method_registry: pd.DataFrame,
    *,
    transition_mode: str = "central",
) -> pd.DataFrame:
    """Build one structural baseline row per input property."""
    required = {
        "property_id",
        "report_type",
        "effective_lodgement_date",
        "current_energy_efficiency",
        "total_floor_area",
    }
    missing = sorted(required - set(foundation.columns))
    if missing:
        raise ValueError(f"foundation is missing baseline columns: {missing}")
    result = foundation.copy()
    inferred = infer_method_versions(
        result, method_registry, transition_mode=transition_mode
    )
    result[inferred.columns] = inferred
    result = invert_integer_eer(result, method_registry)

    report = pd.to_numeric(result["report_type"], errors="coerce")
    date = pd.to_datetime(result["effective_lodgement_date"], errors="coerce")
    rating = pd.to_numeric(result["published_eer_integer"], errors="coerce")
    floor = pd.to_numeric(result["total_floor_area"], errors="coerce")
    ecf = pd.to_numeric(result["energy_cost_factor"], errors="coerce")
    baseline = pd.to_numeric(
        result["structural_required_cost_index_s0"], errors="coerce"
    )
    masks = [
        ("invalid_report_type", ~report.isin([2, 3])),
        ("invalid_effective_lodgement_date", date.isna()),
        (
            "invalid_eer",
            rating.isna()
            | ~np.isfinite(rating)
            | rating.lt(1)
            | rating.gt(100)
            | rating.mod(1).ne(0),
        ),
        (
            "invalid_floor_area",
            floor.isna() | ~np.isfinite(floor) | floor.le(0),
        ),
        ("nonfinite_ecf", ecf.isna() | ~np.isfinite(ecf)),
        (
            "negative_structural_baseline",
            baseline.notna() & np.isfinite(baseline) & baseline.lt(0),
        ),
    ]
    result["baseline_reason_codes"] = _codes_from_masks(masks, result.index)
    result["baseline_eligible"] = result["baseline_reason_codes"].eq("")
    return result

