"""Nested baseline, core, oil, partial, and unsupported eligibility."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    BASELINE_COLUMNS,
    CORE_SCENARIO_IDS,
    HIDDEN_EXPOSURE_STATUS,
    OFGEM_REGIONS,
    OIL_SCENARIO_IDS,
    PAYMENT_METHODS,
)


@dataclass(frozen=True)
class PriceAvailability:
    actual_complete_regions: frozenset[str]
    common_complete: bool
    oil_complete: bool
    core_scenario_ids: tuple[str, ...]
    oil_scenario_ids: tuple[str, ...]


def inspect_price_availability(
    regional_prices: pd.DataFrame,
    common_prices: pd.DataFrame,
    scenario_registry: pd.DataFrame,
) -> PriceAvailability:
    """Determine whether every locked price key is present exactly once."""
    if set(scenario_registry["scenario_id"].astype(str)) != set(
        CORE_SCENARIO_IDS + OIL_SCENARIO_IDS
    ):
        raise ValueError("scenario registry differs from the locked scenario set")
    actual = regional_prices.loc[
        regional_prices["scenario_id"].isin(CORE_SCENARIO_IDS)
        & regional_prices["fuel"].isin(["electricity", "gas"])
    ]
    common = common_prices.loc[
        common_prices["row_role"].eq("common_reference")
        & common_prices["scenario_id"].isin(CORE_SCENARIO_IDS)
        & common_prices["fuel"].isin(["electricity", "gas"])
    ]
    oil = regional_prices.loc[
        regional_prices["scenario_id"].isin(OIL_SCENARIO_IDS)
        & regional_prices["fuel"].eq("heating_oil")
    ]
    actual_key_columns = ["scenario_id", "ofgem_region", "payment_method", "fuel"]
    common_key_columns = ["scenario_id", "payment_method", "fuel"]
    if actual.duplicated(actual_key_columns).any():
        raise ValueError("regional core price keys are duplicated")
    if common.duplicated(common_key_columns).any():
        raise ValueError("common core price keys are duplicated")
    actual_keys = set(actual[actual_key_columns].itertuples(index=False, name=None))
    complete_regions = frozenset(
        region
        for region in OFGEM_REGIONS
        if all(
            (scenario, region, payment, fuel) in actual_keys
            for scenario in CORE_SCENARIO_IDS
            for payment in PAYMENT_METHODS
            for fuel in ("electricity", "gas")
        )
    )
    common_keys = set(common[common_key_columns].itertuples(index=False, name=None))
    expected_common = {
        (scenario, payment, fuel)
        for scenario in CORE_SCENARIO_IDS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    oil_keys = set(oil["scenario_id"].astype(str))
    return PriceAvailability(
        actual_complete_regions=complete_regions,
        common_complete=common_keys == expected_common,
        oil_complete=oil_keys == set(OIL_SCENARIO_IDS) and len(oil) == 2,
        core_scenario_ids=CORE_SCENARIO_IDS,
        oil_scenario_ids=OIL_SCENARIO_IDS,
    )


def _join_reason_codes(*columns: pd.Series) -> pd.Series:
    if not columns:
        return pd.Series(dtype="string")
    index = columns[0].index
    buckets = [[] for _ in range(len(index))]
    for column in columns:
        values = column.fillna("").astype(str).to_numpy()
        for position, field in enumerate(values):
            if field:
                buckets[position].extend(value for value in field.split("|") if value)
    return pd.Series(
        ["|".join(sorted(set(values))) for values in buckets],
        index=index,
        dtype="string",
    )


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


def classify_eligibility(
    baseline: pd.DataFrame,
    service_weights: pd.DataFrame,
    price_bridge: pd.DataFrame,
    availability: PriceAvailability,
) -> pd.DataFrame:
    """Classify every coverage property without listwise deletion."""
    for name, frame in (
        ("baseline", baseline),
        ("service weights", service_weights),
        ("price bridge", price_bridge),
    ):
        if frame["property_id"].isna().any() or not frame["property_id"].is_unique:
            raise ValueError(f"{name} property IDs must be complete and unique")
    service_columns = [
        "property_id",
        "component_cost_total",
        "weight_mains_gas",
        "weight_electricity",
        "weight_heating_oil",
        "weight_unsupported",
        "service_mapping_reason_codes",
    ]
    bridge_columns = ["property_id", "canonical_price_carrier", "ofgem_region"]
    result = baseline.copy().merge(
        service_weights.loc[:, service_columns],
        on="property_id",
        how="left",
        validate="one_to_one",
    ).merge(
        price_bridge.loc[:, bridge_columns],
        on="property_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_bridge"),
    )
    if "canonical_price_carrier_bridge" in result:
        result["canonical_price_carrier"] = result.pop(
            "canonical_price_carrier_bridge"
        )
    baseline_reasons = result["baseline_reason_codes"].fillna("").astype("string")
    baseline_eligible = baseline_reasons.eq("")
    carrier = result["canonical_price_carrier"].fillna("unknown").astype("string")
    component_total = pd.to_numeric(result["component_cost_total"], errors="coerce")
    weights = result[
        [
            "weight_mains_gas",
            "weight_electricity",
            "weight_heating_oil",
            "weight_unsupported",
        ]
    ].apply(pd.to_numeric, errors="coerce")
    service_reasons = result["service_mapping_reason_codes"].fillna("").astype("string")
    service_complete = service_reasons.eq("") & component_total.gt(0)
    actual_complete = result["ofgem_region"].isin(availability.actual_complete_regions)

    core = (
        baseline_eligible
        & service_complete
        & carrier.isin({"mains_gas", "electricity"})
        & weights["weight_unsupported"].fillna(1).le(1e-15)
        & weights["weight_heating_oil"].fillna(1).le(1e-15)
        & actual_complete
        & bool(availability.common_complete)
        & (tuple(availability.core_scenario_ids) == CORE_SCENARIO_IDS)
    )
    oil = (
        baseline_eligible
        & service_complete
        & carrier.eq("heating_oil")
        & weights["weight_heating_oil"].fillna(0).gt(0)
        & weights["weight_unsupported"].fillna(1).le(1e-15)
        & bool(availability.oil_complete)
        & (tuple(availability.oil_scenario_ids) == OIL_SCENARIO_IDS)
    )
    supported_weight = weights[
        ["weight_mains_gas", "weight_electricity", "weight_heating_oil"]
    ].fillna(0).sum(axis=1)
    partial = baseline_eligible & ~core & ~oil & supported_weight.gt(0)

    other_reasons = _codes_from_masks(
        [
            (
                "component_weight_total_nonpositive",
                baseline_eligible & (component_total.isna() | component_total.le(0)),
            ),
            (
                "main_carrier_unsupported_core",
                baseline_eligible
                & ~carrier.isin({"mains_gas", "electricity", "heating_oil"}),
            ),
            (
                "main_carrier_not_oil",
                baseline_eligible
                & ~carrier.eq("heating_oil")
                & ~carrier.isin({"mains_gas", "electricity"}),
            ),
            (
                "actual_region_price_missing",
                baseline_eligible
                & supported_weight.gt(0)
                & (weights["weight_mains_gas"].fillna(0).gt(0) | weights["weight_electricity"].fillna(0).gt(0))
                & ~actual_complete,
            ),
            (
                "common_reference_price_missing",
                baseline_eligible
                & supported_weight.gt(0)
                & (not availability.common_complete),
            ),
            (
                "scenario_price_incomplete",
                baseline_eligible
                & supported_weight.gt(0)
                & (tuple(availability.core_scenario_ids) != CORE_SCENARIO_IDS),
            ),
            (
                "oil_price_incomplete",
                baseline_eligible
                & carrier.eq("heating_oil")
                & (not availability.oil_complete),
            ),
        ],
        result.index,
    )
    result["baseline_eligible"] = baseline_eligible
    result["core_scenario_eligible"] = core.astype(bool)
    result["oil_scenario_eligible"] = oil.astype(bool)
    result["partial_exposure_only"] = partial.astype(bool)
    result["eligibility_partition"] = pd.Series(
        np.select(
            [~baseline_eligible, core, oil, partial],
            ["baseline_ineligible", "core_eligible", "oil_eligible", "partial_only"],
            default="unsupported_only",
        ),
        index=result.index,
        dtype="string",
    )
    result["eligibility_reason_codes"] = _join_reason_codes(
        baseline_reasons, service_reasons, other_reasons
    )
    unsupported_without_reason = result["eligibility_partition"].eq(
        "unsupported_only"
    ) & result["eligibility_reason_codes"].eq("")
    result.loc[
        unsupported_without_reason, "eligibility_reason_codes"
    ] = "service_carrier_unsupported"
    result["downstream_hidden_exposure_status"] = HIDDEN_EXPOSURE_STATUS
    result["report_type"] = result["report_type"].astype("string")
    return result.loc[:, BASELINE_COLUMNS]
