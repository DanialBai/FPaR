"""Nested WP4 risk eligibility and fact-combination contracts."""

from __future__ import annotations

from itertools import product
from typing import Iterable

import numpy as np
import pandas as pd

from .config import (
    CORE_SCENARIO_IDS,
    ELIGIBILITY_COLUMNS,
    HIDDEN_EXPOSURE_STATUS,
    OIL_SCENARIO_IDS,
    PAYMENT_METHODS,
    PRICE_GEOGRAPHIES,
)
from .income import validate_income_parameters


def _required(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def validate_core_fact_combinations(frame: pd.DataFrame) -> None:
    keys = ("property_id", "price_geography", "payment_method", "scenario_id")
    _required(
        frame,
        (*keys, "structural_required_cost_index_s0", "scenario_structural_required_cost_index", "scenario_absolute_change"),
        "core facts",
    )
    if frame["property_id"].isna().any():
        raise ValueError("core fact property IDs must be complete")
    if frame.duplicated(list(keys)).any():
        raise ValueError("core fact combination keys must be unique")
    counts = frame.groupby("property_id", sort=False).size()
    if not counts.eq(48).all():
        raise ValueError("every core property must have exactly 48 fact rows")
    expected = set(product(PRICE_GEOGRAPHIES, PAYMENT_METHODS, CORE_SCENARIO_IDS))
    for property_id, group in frame.groupby("property_id", sort=False):
        observed = set(
            group.loc[:, ["price_geography", "payment_method", "scenario_id"]]
            .astype(str)
            .itertuples(index=False, name=None)
        )
        if observed != expected:
            raise ValueError(f"core fact combinations differ for {property_id}")
        s0 = group.loc[group["scenario_id"].eq("S0")]
        if not np.allclose(
            s0["scenario_structural_required_cost_index"].to_numpy(float),
            s0["structural_required_cost_index_s0"].to_numpy(float),
            rtol=0,
            atol=1e-8,
        ) or not np.allclose(s0["scenario_absolute_change"].to_numpy(float), 0.0, atol=1e-8):
            raise ValueError(f"S0 identity fails for {property_id}")
    costs = pd.to_numeric(frame["scenario_structural_required_cost_index"], errors="coerce")
    if costs.isna().any() or np.isinf(costs).any() or (costs < 0).any():
        raise ValueError("core scenario costs must be finite and non-negative")


def validate_oil_fact_combinations(frame: pd.DataFrame) -> None:
    _required(
        frame,
        ("property_id", "scenario_id", "price_geography", "payment_method", "scenario_structural_required_cost_index", "structural_required_cost_index_s0"),
        "oil facts",
    )
    if frame.duplicated(["property_id", "scenario_id"]).any():
        raise ValueError("oil fact keys must be unique")
    counts = frame.groupby("property_id", sort=False).size()
    if not counts.eq(2).all():
        raise ValueError("every oil property must contain S0-oil and S5 exactly once")
    for property_id, group in frame.groupby("property_id", sort=False):
        if set(group["scenario_id"].astype(str)) != set(OIL_SCENARIO_IDS):
            raise ValueError(f"oil property {property_id} lacks S0-oil or S5")
        if set(group["price_geography"].astype(str)) != {"national_oil"}:
            raise ValueError("oil facts must use national_oil geography")
        if set(group["payment_method"].astype(str)) != {"not_applicable"}:
            raise ValueError("oil facts must use not_applicable payment")
        reference = group.loc[group["scenario_id"].eq("S0-oil")].iloc[0]
        if not np.isclose(
            float(reference["scenario_structural_required_cost_index"]),
            float(reference["structural_required_cost_index_s0"]),
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(f"S0-oil identity fails for {property_id}")


def _valid_income_lsoas(lsoa_income: pd.DataFrame) -> tuple[set[str], set[str]]:
    if lsoa_income["lsoa21cd"].isna().any() or not lsoa_income["lsoa21cd"].is_unique:
        raise ValueError("income LSOA keys must be complete and unique")
    validate_income_parameters(lsoa_income, "msoa_mean")
    all_lsoas = set(lsoa_income["lsoa21cd"].astype(str))
    return all_lsoas, set(all_lsoas)


def build_property_risk_eligibility(
    baseline: pd.DataFrame,
    lsoa_income: pd.DataFrame,
    partial_fact_ids: Iterable[str],
) -> pd.DataFrame:
    """Create the sole denominator authority with one status per property."""
    _required(
        baseline,
        (
            "property_id",
            "source_lad_code",
            "ladcd",
            "ladnm",
            "lsoa21cd",
            "msoa21cd",
            "sample_coverage",
            "sample_valid10",
            "sample_strict_uprn",
            "sample_valid10_strict_uprn",
            "inferred_method_class",
            "sap_version_transition_uncertain",
            "sap_zero_cost_flag",
            "canonical_price_carrier",
            "baseline_eligible",
            "core_scenario_eligible",
            "oil_scenario_eligible",
            "partial_exposure_only",
        ),
        "baseline",
    )
    if baseline["property_id"].isna().any() or not baseline["property_id"].is_unique:
        raise ValueError("baseline property IDs must be complete and unique")
    flag_columns = ("core_scenario_eligible", "oil_scenario_eligible", "partial_exposure_only")
    flags = baseline.loc[:, flag_columns].fillna(False).astype(bool)
    if flags.sum(axis=1).gt(1).any():
        raise ValueError("upstream eligibility flags overlap")
    partial_ids = {str(value) for value in partial_fact_ids}
    upstream_partial = set(
        baseline.loc[baseline["partial_exposure_only"].fillna(False), "property_id"].astype(str)
    )
    if not partial_ids <= upstream_partial:
        raise ValueError("partial fact ID appears outside the upstream partial-only set")
    all_income_lsoas, valid_income_lsoas = _valid_income_lsoas(lsoa_income)
    property_lsoa = baseline["lsoa21cd"].astype("string")
    income_present = property_lsoa.isin(all_income_lsoas)
    income_valid = property_lsoa.isin(valid_income_lsoas)
    baseline_ok = baseline["baseline_eligible"].fillna(False).astype(bool)
    baseline_income_ok = baseline_ok & income_valid
    core = baseline_income_ok & flags["core_scenario_eligible"]
    oil = baseline_income_ok & flags["oil_scenario_eligible"]
    partial_available = baseline["property_id"].astype(str).isin(partial_ids)
    partial = baseline_income_ok & flags["partial_exposure_only"] & partial_available
    unsupported = baseline_income_ok & flags["partial_exposure_only"] & ~partial_available
    status = np.select(
        [core, oil, partial, unsupported],
        [
            "core_risk_estimable",
            "oil_risk_estimable",
            "partial_diagnostic_available_not_in_risk",
            "unsupported_or_unpriced_not_estimable",
        ],
        default="baseline_or_income_ineligible",
    )
    reason = np.select(
        [
            core,
            oil,
            partial,
            unsupported,
            ~baseline_ok,
            ~income_present,
            income_present & ~income_valid,
        ],
        [
            "core_complete",
            "oil_complete",
            "partial_fact_present",
            "unsupported_or_unpriced",
            "baseline_ineligible",
            "income_missing",
            "income_invalid",
        ],
        default="baseline_ineligible",
    )
    result = baseline.copy()
    result["partial_fact_available"] = partial_available
    result["baseline_income_eligible"] = baseline_income_ok
    result["risk_estimability_status"] = pd.Series(status, index=result.index, dtype="string")
    result["risk_estimability_reason_codes"] = pd.Series(reason, index=result.index, dtype="string")
    result["downstream_hidden_exposure_status"] = HIDDEN_EXPOSURE_STATUS
    output = result.loc[:, ELIGIBILITY_COLUMNS].copy()
    if output["risk_estimability_status"].isna().any() or len(output) != len(baseline):
        raise ValueError("eligibility classification is not exhaustive")
    return output.sort_values("property_id", kind="mergesort").reset_index(drop=True)
