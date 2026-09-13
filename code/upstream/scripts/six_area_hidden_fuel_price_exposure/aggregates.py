"""Deterministic LSOA, MSOA and LAD aggregation for WP5."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CENTRAL_PATH, LSOA_CORE_OUTPUT_COLUMNS
from .constructs import add_hidden_exposure_constructs
from .inputs import validate_lsoa_interface
from .support import (
    BOUNDED_SUPPORT,
    HIGH_SUPPORT,
    NOT_ASSESSABLE,
    assign_assessability,
)


OFFICIAL_CAUTION = (
    "modelled_2024_LILEE_LSOA_broad_patterns_only_no_exact_LSOA_ranking"
)


def _rename_joined_identity(joined: pd.DataFrame) -> pd.DataFrame:
    result = joined.copy()
    result["ladcd"] = result.pop("ladcd_wp4")
    result["ladnm"] = result.pop("ladnm_wp4")
    result = result.drop(columns=["ladcd_wp1", "ladnm_wp1"])
    return result


def build_lsoa_core(handoff: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    joined = validate_lsoa_interface(handoff, context, expected_lsoas=len(handoff))
    result = _rename_joined_identity(joined)
    if "coverage_property_count_wp1" in result:
        if not result["coverage_property_count_wp4"].equals(
            result["coverage_property_count_wp1"]
        ):
            raise ValueError("WP1/WP4 coverage-property counts differ by LSOA")
        result["coverage_property_count"] = result.pop("coverage_property_count_wp4")
        result = result.drop(columns=["coverage_property_count_wp1"])
    result = result.rename(
        columns={
            "official_fuel_poverty_rate": "official_fuel_poverty_rate_2024",
            "fuel_poverty_households": "official_fuel_poverty_households_2024",
            "fuel_poverty_households_in_fuel_poverty": "official_fuel_poor_households_2024",
        }
    )
    result = assign_assessability(result)
    result = add_hidden_exposure_constructs(result)
    result["threshold_stability_status"] = pd.Series(
        np.where(
            result["hidden_exposure_assessability_status"].eq(NOT_ASSESSABLE),
            None,
            "not_evaluated_until_sensitivity",
        ),
        dtype="string",
    )
    for column in (
        "high_baseline_component",
        "high_shock_uplift_component",
        "high_new_crossing_component",
    ):
        result[column] = pd.array([pd.NA] * len(result), dtype="boolean")
    if "metric_interpretation" not in result:
        result["metric_interpretation"] = "structural_required_cost_not_observed_bill"
    result["official_statistics_caution"] = OFFICIAL_CAUTION
    missing = sorted(set(LSOA_CORE_OUTPUT_COLUMNS) - set(result.columns))
    if missing:
        raise ValueError(f"LSOA core output is missing columns: {missing}")
    output = result.loc[:, LSOA_CORE_OUTPUT_COLUMNS].sort_values(
        ["ladcd", "lsoa21cd"], kind="mergesort"
    )
    if output["lsoa21cd"].duplicated().any():
        raise ValueError("LSOA core output has duplicate identifiers")
    return output.reset_index(drop=True)


def reconstruct_central_lsoa_fpar(core_risk: pd.DataFrame) -> pd.DataFrame:
    required = {"property_id", "lsoa21cd", "FPaR_P90"}
    missing = sorted(required - set(core_risk.columns))
    if missing:
        raise ValueError(f"core-risk reconstruction is missing columns: {missing}")
    mask = pd.Series(True, index=core_risk.index)
    filters = {
        "income_anchor": CENTRAL_PATH["income_anchor"],
        "price_geography": CENTRAL_PATH["price_geography"],
        "payment_method": CENTRAL_PATH["payment_method"],
        "risk_scenario_set": CENTRAL_PATH["risk_scenario_set"],
    }
    for column, expected in filters.items():
        if column in core_risk:
            mask &= core_risk[column].astype(str).eq(str(expected))
    central = core_risk.loc[mask, ["property_id", "lsoa21cd", "FPaR_P90"]].copy()
    if central["property_id"].isna().any() or not central["property_id"].is_unique:
        raise ValueError("central risk path must contain exactly one row per property")
    values = pd.to_numeric(central["FPaR_P90"], errors="coerce")
    if values.isna().any() or (~np.isfinite(values)).any():
        raise ValueError("central FPaR values must be finite")
    central["FPaR_P90"] = values
    return (
        central.groupby("lsoa21cd", sort=True, as_index=False)
        .agg(
            reconstructed_mean_property_FPaR_P90=("FPaR_P90", "mean"),
            reconstructed_core_property_count=("property_id", "size"),
        )
        .sort_values("lsoa21cd", kind="mergesort")
        .reset_index(drop=True)
    )


def build_msoa_sensitivity(lsoa: pd.DataFrame) -> pd.DataFrame:
    required = {
        "msoa21cd",
        "ladcd",
        "ladnm",
        "coverage_property_count",
        "core_risk_eligible_count",
        "mean_property_FPaR_P90_core_eligible",
        "official_fuel_poverty_households_2024",
        "official_fuel_poor_households_2024",
    }
    missing = sorted(required - set(lsoa.columns))
    if missing:
        raise ValueError(f"MSOA aggregation is missing columns: {missing}")
    work = lsoa.copy()
    work["risk_weighted_sum"] = (
        work["mean_property_FPaR_P90_core_eligible"]
        * work["core_risk_eligible_count"]
    )
    grouped = (
        work.groupby(["msoa21cd", "ladcd", "ladnm"], sort=True, as_index=False)
        .agg(
            official_fuel_poverty_households_2024=(
                "official_fuel_poverty_households_2024",
                "sum",
            ),
            official_fuel_poor_households_2024=(
                "official_fuel_poor_households_2024",
                "sum",
            ),
            coverage_property_count=("coverage_property_count", "sum"),
            core_risk_eligible_count=("core_risk_eligible_count", "sum"),
            risk_weighted_sum=("risk_weighted_sum", "sum"),
            constituent_lsoa_count=("lsoa21cd", "size"),
        )
    )
    grouped["official_fuel_poverty_rate_2024"] = (
        grouped["official_fuel_poor_households_2024"]
        / grouped["official_fuel_poverty_households_2024"]
    )
    grouped["mean_property_FPaR_P90_core_eligible"] = (
        grouped["risk_weighted_sum"] / grouped["core_risk_eligible_count"]
    )
    grouped = grouped.drop(columns=["risk_weighted_sum"])
    grouped = assign_assessability(grouped)
    grouped = add_hidden_exposure_constructs(grouped)
    return grouped.sort_values(["ladcd", "msoa21cd"], kind="mergesort").reset_index(
        drop=True
    )


def _boolean_sum(series: pd.Series) -> int:
    return int(series.astype("boolean").fillna(False).sum())


def build_lad_summary(lsoa: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (ladcd, ladnm), group in lsoa.groupby(["ladcd", "ladnm"], sort=True):
        status = group["hidden_exposure_assessability_status"]
        broad = group["hidden_fuel_price_exposure_broad"]
        strict = group["hidden_fuel_price_exposure_strict"]
        broad_mask = broad.astype("boolean").fillna(False)
        strict_mask = strict.astype("boolean").fillna(False)
        rows.append(
            {
                "ladcd": ladcd,
                "ladnm": ladnm,
                "lsoa_count": len(group),
                "high_support_lsoa_count": int(status.eq(HIGH_SUPPORT).sum()),
                "bounded_support_lsoa_count": int(status.eq(BOUNDED_SUPPORT).sum()),
                "not_assessable_lsoa_count": int(status.eq(NOT_ASSESSABLE).sum()),
                "broad_hidden_exposure_lsoa_count": _boolean_sum(broad),
                "strict_hidden_exposure_lsoa_count": _boolean_sum(strict),
                "official_households_located_in_broad_lsoas": float(
                    group.loc[
                        broad_mask, "official_fuel_poverty_households_2024"
                    ].sum()
                ),
                "official_households_located_in_strict_lsoas": float(
                    group.loc[
                        strict_mask, "official_fuel_poverty_households_2024"
                    ].sum()
                ),
                "coverage_properties_located_in_broad_lsoas": int(
                    group.loc[broad_mask, "coverage_property_count"].sum()
                ),
                "core_properties_located_in_broad_lsoas": int(
                    group.loc[broad_mask, "core_risk_eligible_count"].sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("ladcd", kind="mergesort").reset_index(drop=True)

