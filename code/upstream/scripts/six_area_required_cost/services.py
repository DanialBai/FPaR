"""Exact service-to-fuel mapping and within-property EPC service weights."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import SERVICE_CROSSWALK_COLUMNS, SERVICE_WEIGHT_COLUMNS


MAPPING_ACTIONS = frozenset(
    {
        "main_carrier",
        "electricity",
        "mains_gas_if_evidence",
        "heating_oil_if_main",
        "heat_network_or_community",
        "solid_fuel_or_biomass",
        "unknown",
    }
)
UNCONDITIONAL_ACTIONS = frozenset(
    {"electricity", "heat_network_or_community", "solid_fuel_or_biomass", "unknown"}
)
SUPPORTED_CARRIERS = frozenset({"mains_gas", "electricity", "heating_oil"})
MULTIRATE_VALUES = frozenset(
    {
        "dual",
        "dual (24 hour)",
        "off-peak 7 hour",
        "off-peak 10 hour",
        "off-peak 18 hour",
    }
)


def load_service_fuel_crosswalk(
    path: Path,
    *,
    observed_descriptions: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load the reviewed exact-value hot-water mapping contract."""
    crosswalk = pd.read_csv(path, dtype="string", keep_default_na=True)
    if tuple(crosswalk.columns) != SERVICE_CROSSWALK_COLUMNS:
        raise ValueError("service crosswalk schema differs from the locked contract")
    if crosswalk["raw_hotwater_description"].isna().any():
        raise ValueError("service crosswalk contains a missing description")
    if not crosswalk["raw_hotwater_description"].is_unique:
        raise ValueError("service crosswalk descriptions must be unique")
    if not crosswalk["mapping_action"].isin(MAPPING_ACTIONS).all():
        raise ValueError("service crosswalk contains an unknown mapping action")
    if not crosswalk["review_status"].eq("reviewed").all():
        raise ValueError("service crosswalk contains a non-reviewed row")
    unconditional = crosswalk["mapping_action"].isin(UNCONDITIONAL_ACTIONS)
    observed_carrier = crosswalk["unconditional_service_carrier"].fillna("")
    expected_carrier = crosswalk["mapping_action"].where(unconditional, "")
    if not observed_carrier.eq(expected_carrier).all():
        raise ValueError("unconditional service carrier disagrees with mapping action")
    if observed_descriptions is not None:
        observed = {str(value) for value in observed_descriptions}
        mapped = set(crosswalk["raw_hotwater_description"].astype(str))
        if mapped != observed:
            missing = sorted(observed - mapped)
            extra = sorted(mapped - observed)
            raise ValueError(
                "service crosswalk does not exactly cover observed descriptions; "
                f"missing={missing}; extra={extra}"
            )
    return crosswalk


def map_hot_water_service(
    description: object,
    main_carrier: object,
    mains_gas_flag: object,
    crosswalk: pd.DataFrame,
) -> str:
    """Map one description with conservative conditional fuel evidence."""
    if pd.isna(description):
        return "unknown"
    matches = crosswalk.loc[
        crosswalk["raw_hotwater_description"].eq(str(description))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"hot-water description lacks one reviewed row: {description!r}"
        )
    action = str(matches.iloc[0]["mapping_action"])
    main = "unknown" if pd.isna(main_carrier) else str(main_carrier)
    gas_flag = "" if pd.isna(mains_gas_flag) else str(mains_gas_flag).upper()
    if action == "main_carrier":
        return main
    if action == "mains_gas_if_evidence":
        return "mains_gas" if main == "mains_gas" or gas_flag == "Y" else "unknown"
    if action == "heating_oil_if_main":
        return "heating_oil" if main == "heating_oil" else "unknown"
    return action


def _reason_codes(masks: list[tuple[str, pd.Series]], index: pd.Index) -> pd.Series:
    buckets = [[] for _ in range(len(index))]
    for code, mask in masks:
        for position in np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False)):
            buckets[int(position)].append(code)
    return pd.Series(
        ["|".join(sorted(set(values))) for values in buckets],
        index=index,
        dtype="string",
    )


def build_service_weights(
    foundation: pd.DataFrame,
    price_bridge: pd.DataFrame,
    service_crosswalk: pd.DataFrame,
    *,
    hot_water_mapping_mode: str = "reviewed_crosswalk",
) -> pd.DataFrame:
    """Build service carriers and non-renormalised fuel shares."""
    if hot_water_mapping_mode not in {"reviewed_crosswalk", "main_carrier_only"}:
        raise ValueError("unknown hot-water mapping mode")
    required = {
        "property_id",
        "heating_cost_current",
        "hot_water_cost_current",
        "lighting_cost_current",
        "hotwater_description",
        "mains_gas_flag",
        "energy_tariff",
        "secondheat_description",
        "mechanical_ventilation",
        "solar_water_heating_flag",
        "photo_supply",
        "wind_turbine_count",
    }
    missing = sorted(required - set(foundation.columns))
    if missing:
        raise ValueError(f"foundation is missing service columns: {missing}")
    bridge_columns = ["property_id", "canonical_price_carrier"]
    if not set(bridge_columns).issubset(price_bridge.columns):
        raise ValueError("price bridge lacks canonical carrier")
    if not price_bridge["property_id"].is_unique:
        raise ValueError("price bridge property IDs must be unique")
    result = foundation.copy().merge(
        price_bridge.loc[:, bridge_columns],
        on="property_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_bridge"),
    )
    if "canonical_price_carrier_bridge" in result:
        existing = result.get("canonical_price_carrier")
        bridge_values = result.pop("canonical_price_carrier_bridge")
        if existing is not None and not existing.fillna(bridge_values).eq(bridge_values).all():
            raise ValueError("foundation and price bridge carrier mappings differ")
        result["canonical_price_carrier"] = bridge_values

    heating = pd.to_numeric(result["heating_cost_current"], errors="coerce")
    hot_water = pd.to_numeric(result["hot_water_cost_current"], errors="coerce")
    lighting = pd.to_numeric(result["lighting_cost_current"], errors="coerce")
    components = pd.concat([heating, hot_water, lighting], axis=1)
    finite = components.notna().all(axis=1) & np.isfinite(components).all(axis=1)
    nonnegative = components.ge(0).all(axis=1)
    valid_components = finite & nonnegative
    component_total = components.sum(axis=1, min_count=3)

    main = result["canonical_price_carrier"].fillna("unknown").astype("string")
    if hot_water_mapping_mode == "main_carrier_only":
        hot_carrier = main.copy()
    else:
        lookup = service_crosswalk.set_index("raw_hotwater_description")
        description = result["hotwater_description"].astype("string")
        action = description.map(lookup["mapping_action"]).astype("string")
        unknown_description = description.notna() & action.isna()
        if unknown_description.any():
            values = sorted(description.loc[unknown_description].dropna().unique().tolist())
            raise ValueError(f"unreviewed hot-water descriptions: {values}")
        hot_carrier = pd.Series("unknown", index=result.index, dtype="string")
        hot_carrier.loc[action.eq("main_carrier")] = main.loc[action.eq("main_carrier")]
        gas_evidence = main.eq("mains_gas") | result["mains_gas_flag"].astype("string").str.upper().eq("Y")
        gas_action = action.eq("mains_gas_if_evidence")
        hot_carrier.loc[gas_action & gas_evidence] = "mains_gas"
        oil_action = action.eq("heating_oil_if_main")
        hot_carrier.loc[oil_action & main.eq("heating_oil")] = "heating_oil"
        direct = action.isin(UNCONDITIONAL_ACTIONS)
        hot_carrier.loc[direct] = action.loc[direct]
    heating_carrier = main
    lighting_carrier = pd.Series("electricity", index=result.index, dtype="string")

    allocations = {
        "mains_gas": pd.Series(0.0, index=result.index),
        "electricity": pd.Series(0.0, index=result.index),
        "heating_oil": pd.Series(0.0, index=result.index),
        "unsupported": pd.Series(0.0, index=result.index),
    }
    for cost, carrier in (
        (heating, heating_carrier),
        (hot_water, hot_carrier),
        (lighting, lighting_carrier),
    ):
        for supported in SUPPORTED_CARRIERS:
            mask = carrier.eq(supported)
            allocations[supported] = allocations[supported] + cost.where(mask, 0.0)
        allocations["unsupported"] = allocations["unsupported"] + cost.where(
            ~carrier.isin(SUPPORTED_CARRIERS), 0.0
        )

    positive_total = valid_components & component_total.gt(0)
    weights = {
        carrier: allocations[carrier].div(component_total).where(positive_total)
        for carrier in allocations
    }
    unknown_positive = (
        heating_carrier.eq("unknown") & heating.gt(0)
    ) | (hot_carrier.eq("unknown") & hot_water.gt(0))
    unsupported_positive = (
        (~heating_carrier.isin(SUPPORTED_CARRIERS | {"unknown"})) & heating.gt(0)
    ) | ((~hot_carrier.isin(SUPPORTED_CARRIERS | {"unknown"})) & hot_water.gt(0))
    masks = [
        ("component_missing_or_nonfinite", ~finite),
        ("component_negative", finite & ~nonnegative),
        ("component_weight_total_nonpositive", valid_components & component_total.le(0)),
        ("service_mapping_unknown", valid_components & unknown_positive),
        ("service_carrier_unsupported", valid_components & unsupported_positive),
    ]
    reasons = _reason_codes(masks, result.index)
    mapping_status = pd.Series("complete_supported", index=result.index, dtype="string")
    mapping_status.loc[~valid_components | component_total.le(0)] = "invalid_components"
    mapping_status.loc[
        valid_components & component_total.gt(0) & (unknown_positive | unsupported_positive)
    ] = "partial_or_unsupported"

    secondary = result["secondheat_description"].notna() & result[
        "secondheat_description"
    ].astype("string").str.strip().ne("")
    ventilation = result["mechanical_ventilation"].notna() & ~result[
        "mechanical_ventilation"
    ].astype("string").str.lower().eq("natural")
    generation = (
        result["solar_water_heating_flag"].astype("string").str.upper().eq("Y")
        | pd.to_numeric(result["photo_supply"], errors="coerce").fillna(0).gt(0)
        | pd.to_numeric(result["wind_turbine_count"], errors="coerce").fillna(0).gt(0)
    )
    multirate = result["energy_tariff"].astype("string").isin(MULTIRATE_VALUES)

    output = pd.DataFrame(
        {
            "property_id": result["property_id"].astype("string"),
            "heating_component_cost": heating,
            "hot_water_component_cost": hot_water,
            "lighting_component_cost": lighting,
            "component_cost_total": component_total,
            "heating_service_carrier": heating_carrier,
            "hot_water_service_carrier": hot_carrier,
            "lighting_service_carrier": lighting_carrier,
            "weight_mains_gas": weights["mains_gas"],
            "weight_electricity": weights["electricity"],
            "weight_heating_oil": weights["heating_oil"],
            "weight_unsupported": weights["unsupported"],
            "service_mapping_status": mapping_status,
            "service_mapping_reason_codes": reasons,
            "electricity_meter_exposure_flag": positive_total,
            "gas_meter_exposure_flag": positive_total
            & (main.eq("mains_gas") | (hot_water.gt(0) & hot_carrier.eq("mains_gas"))),
            "secondary_heating_unallocated": secondary,
            "mechanical_ventilation_unallocated_flag": ventilation,
            "onsite_generation_unallocated_flag": generation,
            "offpeak_or_multirate_signal_flag": multirate,
            "other_regulated_service_unallocated_flag": secondary | ventilation | generation,
        }
    )
    return output.loc[:, SERVICE_WEIGHT_COLUMNS]

