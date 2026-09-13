"""Bounded structural-cost repricing for core, oil, and partial panels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from .config import (
    CORE_SCENARIO_IDS,
    OIL_SCENARIO_IDS,
    PAYMENT_METHODS,
    PRICE_GEOGRAPHIES,
    PROPERTY_BATCH_SIZE,
    SCENARIO_FACT_COLUMNS,
)


@dataclass(frozen=True)
class PriceTables:
    actual_core: pd.DataFrame
    common_core: pd.DataFrame
    oil: pd.DataFrame
    scenario_registry: pd.DataFrame


def _validate_core_prices(frame: pd.DataFrame, key: list[str], expected: set[tuple], name: str) -> None:
    if frame.duplicated(key).any():
        raise ValueError(f"{name} contains duplicate price keys")
    observed = set(frame[key].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError(f"{name} price keys differ from the locked contract")
    if frame["parser_fallback_flag"].any() or frame["proxy_flag"].any():
        raise ValueError(f"{name} contains proxy or parser-fallback rows")
    if not frame["canonical_vat_status"].eq("inc_vat").all():
        raise ValueError(f"{name} prices must include VAT")
    if not frame["unit_rate_unit"].eq("p_per_kwh_inc_vat").all():
        raise ValueError(f"{name} unit-rate unit is not locked")
    if not frame["standing_charge_unit"].eq("p_per_day_inc_vat").all():
        raise ValueError(f"{name} standing-charge unit is not locked")
    unit = pd.to_numeric(frame["unit_rate_p_per_kwh_inc_vat"], errors="coerce")
    standing = pd.to_numeric(frame["standing_p_per_day_inc_vat"], errors="coerce")
    if unit.isna().any() or standing.isna().any() or (unit <= 0).any() or (standing <= 0).any():
        raise ValueError(f"{name} contains invalid unit or standing prices")
    expected_meter = frame["fuel"].map(
        {"electricity": "electricity_single_rate", "gas": "gas"}
    )
    if not frame["meter_type"].eq(expected_meter).all():
        raise ValueError(f"{name} contains a non-single-rate or invalid meter type")


def prepare_price_tables(
    regional_prices: pd.DataFrame,
    common_prices: pd.DataFrame,
    scenario_registry: pd.DataFrame,
) -> PriceTables:
    """Select and validate the exact accepted price keys."""
    actual = regional_prices.loc[
        regional_prices["scenario_id"].isin(CORE_SCENARIO_IDS)
        & regional_prices["fuel"].isin(["electricity", "gas"])
    ].copy()
    common = common_prices.loc[
        common_prices["row_role"].eq("common_reference")
        & common_prices["scenario_id"].isin(CORE_SCENARIO_IDS)
        & common_prices["fuel"].isin(["electricity", "gas"])
    ].copy()
    oil = regional_prices.loc[
        regional_prices["scenario_id"].isin(OIL_SCENARIO_IDS)
        & regional_prices["fuel"].eq("heating_oil")
    ].copy()
    regions = tuple(sorted(actual["ofgem_region"].dropna().astype(str).unique()))
    expected_actual = {
        (scenario, region, payment, fuel)
        for scenario in CORE_SCENARIO_IDS
        for region in regions
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    expected_common = {
        (scenario, payment, fuel)
        for scenario in CORE_SCENARIO_IDS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    _validate_core_prices(
        actual,
        ["scenario_id", "ofgem_region", "payment_method", "fuel"],
        expected_actual,
        "actual-region",
    )
    _validate_core_prices(
        common,
        ["scenario_id", "payment_method", "fuel"],
        expected_common,
        "common-reference",
    )
    if set(oil["scenario_id"].astype(str)) != set(OIL_SCENARIO_IDS) or len(oil) != 2:
        raise ValueError("oil price rows differ from the locked contract")
    if oil["parser_fallback_flag"].any() or oil["proxy_flag"].any():
        raise ValueError("oil prices contain proxy or parser-fallback rows")
    oil_values = pd.to_numeric(oil["oil_p_per_litre_inc_vat"], errors="coerce")
    if oil_values.isna().any() or (oil_values <= 0).any():
        raise ValueError("oil prices must be finite and positive")
    if not oil["oil_price_unit"].eq("p_per_litre_inc_vat").all():
        raise ValueError("oil price unit differs from the locked contract")
    if oil["payment_method"].notna().any() or oil["price_geography"].notna().any():
        raise ValueError("oil rows must not carry regulated payment/geography values")
    role_map = scenario_registry.set_index("scenario_id")["scenario_role"]
    for frame in (actual, common, oil):
        expected_role = frame["scenario_id"].map(role_map)
        if expected_role.isna().any() or not frame["scenario_role"].eq(expected_role).all():
            raise ValueError("price scenario roles differ from the scenario registry")
    return PriceTables(actual, common, oil, scenario_registry.copy())


def _scenario_role(tables: PriceTables, scenario: str) -> str:
    rows = tables.scenario_registry.loc[
        tables.scenario_registry["scenario_id"].eq(scenario), "scenario_role"
    ]
    if len(rows) != 1:
        raise ValueError(f"scenario registry lacks one role for {scenario}")
    return str(rows.iloc[0])


def _actual_values(
    table: pd.DataFrame,
    regions: pd.Series,
    scenario: str,
    payment: str,
    fuel: str,
) -> tuple[np.ndarray, np.ndarray]:
    selected = table.loc[
        table["scenario_id"].eq(scenario)
        & table["payment_method"].eq(payment)
        & table["fuel"].eq(fuel)
    ].set_index("ofgem_region")
    unit = regions.map(selected["unit_rate_p_per_kwh_inc_vat"])
    standing = regions.map(selected["standing_p_per_day_inc_vat"])
    if unit.isna().any() or standing.isna().any():
        raise ValueError("property region does not resolve to complete actual prices")
    return unit.to_numpy(dtype=float), standing.to_numpy(dtype=float)


def _common_values(
    table: pd.DataFrame, scenario: str, payment: str, fuel: str
) -> tuple[float, float]:
    selected = table.loc[
        table["scenario_id"].eq(scenario)
        & table["payment_method"].eq(payment)
        & table["fuel"].eq(fuel)
    ]
    if len(selected) != 1:
        raise ValueError("common price key is not unique")
    row = selected.iloc[0]
    return float(row["unit_rate_p_per_kwh_inc_vat"]), float(
        row["standing_p_per_day_inc_vat"]
    )


def _base_fact_columns(batch: pd.DataFrame, count: int) -> dict[str, object]:
    data: dict[str, object] = {}
    for column in (
        "property_id",
        "ladcd",
        "lsoa21cd",
        "msoa21cd",
        "sample_coverage",
        "sample_valid10",
        "sample_strict_uprn",
        "sample_valid10_strict_uprn",
        "inferred_method_class",
        "canonical_price_carrier",
        "sap_zero_cost_flag",
        "weight_electricity",
        "weight_mains_gas",
        "weight_heating_oil",
        "weight_unsupported",
        "structural_required_cost_index_s0",
    ):
        data[column] = batch[column].to_numpy(copy=False)
    return data


def _core_combination(
    batch: pd.DataFrame,
    tables: PriceTables,
    scenario: str,
    geography: str,
    payment: str,
    *,
    partial: bool,
) -> pd.DataFrame:
    n = len(batch)
    regions = batch["ofgem_region"].astype("string")
    if geography == "actual_region":
        e_unit, e_standing = _actual_values(
            tables.actual_core, regions, scenario, payment, "electricity"
        )
        g_unit, g_standing = _actual_values(
            tables.actual_core, regions, scenario, payment, "gas"
        )
        e0_unit, e0_standing = _actual_values(
            tables.actual_core, regions, "S0", payment, "electricity"
        )
        g0_unit, g0_standing = _actual_values(
            tables.actual_core, regions, "S0", payment, "gas"
        )
        output_region = regions
    elif geography == "six_lad_common_reference":
        e_value, e_standing_value = _common_values(
            tables.common_core, scenario, payment, "electricity"
        )
        g_value, g_standing_value = _common_values(
            tables.common_core, scenario, payment, "gas"
        )
        e0_value, e0_standing_value = _common_values(
            tables.common_core, "S0", payment, "electricity"
        )
        g0_value, g0_standing_value = _common_values(
            tables.common_core, "S0", payment, "gas"
        )
        e_unit = np.full(n, e_value)
        g_unit = np.full(n, g_value)
        e_standing = np.full(n, e_standing_value)
        g_standing = np.full(n, g_standing_value)
        e0_unit = np.full(n, e0_value)
        g0_unit = np.full(n, g0_value)
        e0_standing = np.full(n, e0_standing_value)
        g0_standing = np.full(n, g0_standing_value)
        output_region = pd.Series(pd.NA, index=batch.index, dtype="string")
    else:
        raise ValueError(f"unknown price geography: {geography}")
    e_ratio = e_unit / e0_unit
    g_ratio = g_unit / g0_unit
    c0 = batch["structural_required_cost_index_s0"].to_numpy(dtype=float)
    w_e = batch["weight_electricity"].fillna(0).to_numpy(dtype=float)
    w_g = batch["weight_mains_gas"].fillna(0).to_numpy(dtype=float)
    delta_e = c0 * w_e * (e_ratio - 1.0)
    delta_g = c0 * w_g * (g_ratio - 1.0)
    delta_unit = delta_e + delta_g
    e_meter = batch["electricity_meter_exposure_flag"].to_numpy(dtype=bool)
    g_meter = batch["gas_meter_exposure_flag"].to_numpy(dtype=bool)
    delta_standing_e = np.where(e_meter, 3.65 * (e_standing - e0_standing), 0.0)
    delta_standing_g = np.where(g_meter, 3.65 * (g_standing - g0_standing), 0.0)
    delta_standing = delta_standing_e + delta_standing_g
    delta_pre_floor = delta_unit + delta_standing
    pre_floor = c0 + delta_pre_floor
    floor_adjustment = np.maximum(0.0, -pre_floor)
    scenario_cost = pre_floor + floor_adjustment
    absolute_change = scenario_cost - c0
    relative_change = np.full(n, np.nan)
    positive = c0 > 0
    relative_change[positive] = absolute_change[positive] / c0[positive]
    data = _base_fact_columns(batch, n)
    data.update(
        {
            "scenario_family": (
                "partial_core_supported_services" if partial else "core_gas_electricity"
            ),
            "scenario_id": scenario,
            "scenario_role": _scenario_role(tables, scenario),
            "price_geography": geography,
            "ofgem_region": output_region.to_numpy(),
            "payment_method": payment,
            "electricity_unit_ratio_vs_reference": e_ratio,
            "gas_unit_ratio_vs_reference": g_ratio,
            "oil_unit_ratio_vs_reference": (np.ones(n) if partial else np.full(n, np.nan)),
            "delta_unit_electricity": delta_e,
            "delta_unit_gas": delta_g,
            "delta_unit_oil": (np.zeros(n) if partial else np.full(n, np.nan)),
            "delta_unit_total": delta_unit,
            "delta_standing_electricity": delta_standing_e,
            "delta_standing_gas": delta_standing_g,
            "delta_standing_total": delta_standing,
            "scenario_cost_pre_floor": pre_floor,
            "delta_total_pre_floor": delta_pre_floor,
            "zero_floor_adjustment": floor_adjustment,
            "zero_floor_applied_flag": floor_adjustment > 0,
            "scenario_structural_required_cost_index": scenario_cost,
            "scenario_absolute_change": absolute_change,
            "scenario_relative_change": relative_change,
            "lower_bound_valid_flag": (
                (delta_e >= -1e-10)
                & (delta_g >= -1e-10)
                & (delta_standing_e >= -1e-10)
                & (delta_standing_g >= -1e-10)
                if partial
                else pd.array([pd.NA] * n, dtype="boolean")
            ),
            "analysis_status": (
                "supported_service_only_partial_exposure"
                if partial
                else "core_scenario_eligible"
            ),
        }
    )
    return pd.DataFrame(data).loc[:, SCENARIO_FACT_COLUMNS]


def _oil_combination(
    batch: pd.DataFrame, tables: PriceTables, scenario: str, *, partial: bool
) -> pd.DataFrame:
    prices = tables.oil.set_index("scenario_id")["oil_p_per_litre_inc_vat"]
    ratio = float(prices.loc[scenario]) / float(prices.loc["S0-oil"])
    n = len(batch)
    c0 = batch["structural_required_cost_index_s0"].to_numpy(dtype=float)
    w_oil = batch["weight_heating_oil"].fillna(0).to_numpy(dtype=float)
    delta_oil = c0 * w_oil * (ratio - 1.0)
    pre_floor = c0 + delta_oil
    adjustment = np.maximum(0.0, -pre_floor)
    scenario_cost = pre_floor + adjustment
    absolute = scenario_cost - c0
    relative = np.full(n, np.nan)
    positive = c0 > 0
    relative[positive] = absolute[positive] / c0[positive]
    data = _base_fact_columns(batch, n)
    data.update(
        {
            "scenario_family": (
                "partial_oil_supported_services" if partial else "heating_oil"
            ),
            "scenario_id": scenario,
            "scenario_role": _scenario_role(tables, scenario),
            "price_geography": "national_oil",
            "ofgem_region": pd.array([pd.NA] * n, dtype="string"),
            "payment_method": "not_applicable",
            "electricity_unit_ratio_vs_reference": np.ones(n),
            "gas_unit_ratio_vs_reference": np.ones(n),
            "oil_unit_ratio_vs_reference": np.full(n, ratio),
            "delta_unit_electricity": np.zeros(n),
            "delta_unit_gas": np.zeros(n),
            "delta_unit_oil": delta_oil,
            "delta_unit_total": delta_oil,
            "delta_standing_electricity": np.zeros(n),
            "delta_standing_gas": np.zeros(n),
            "delta_standing_total": np.zeros(n),
            "scenario_cost_pre_floor": pre_floor,
            "delta_total_pre_floor": delta_oil,
            "zero_floor_adjustment": adjustment,
            "zero_floor_applied_flag": adjustment > 0,
            "scenario_structural_required_cost_index": scenario_cost,
            "scenario_absolute_change": absolute,
            "scenario_relative_change": relative,
            "lower_bound_valid_flag": (
                delta_oil >= -1e-10
                if partial
                else pd.array([pd.NA] * n, dtype="boolean")
            ),
            "analysis_status": (
                "supported_service_only_partial_exposure"
                if partial
                else "oil_scenario_eligible"
            ),
        }
    )
    return pd.DataFrame(data).loc[:, SCENARIO_FACT_COLUMNS]


def _sorted_properties(properties: pd.DataFrame) -> pd.DataFrame:
    required = {
        "property_id",
        "structural_required_cost_index_s0",
        "ofgem_region",
        "weight_electricity",
        "weight_mains_gas",
        "weight_heating_oil",
        "weight_unsupported",
        "electricity_meter_exposure_flag",
        "gas_meter_exposure_flag",
    }
    missing = sorted(required - set(properties.columns))
    if missing:
        raise ValueError(f"scenario properties are missing columns: {missing}")
    if properties["property_id"].isna().any() or not properties["property_id"].is_unique:
        raise ValueError("scenario property IDs must be complete and unique")
    return properties.sort_values("property_id", kind="mergesort").reset_index(drop=True)


def _sort_facts(frame: pd.DataFrame) -> pd.DataFrame:
    scenario_order = {value: index for index, value in enumerate(CORE_SCENARIO_IDS + OIL_SCENARIO_IDS)}
    geography_order = {value: index for index, value in enumerate(PRICE_GEOGRAPHIES + ("national_oil",))}
    payment_order = {value: index for index, value in enumerate(PAYMENT_METHODS + ("not_applicable",))}
    result = frame.assign(
        _scenario=frame["scenario_id"].map(scenario_order),
        _geography=frame["price_geography"].map(geography_order),
        _payment=frame["payment_method"].map(payment_order),
    ).sort_values(
        ["property_id", "_scenario", "_geography", "_payment"],
        kind="mergesort",
    )
    return result.drop(columns=["_scenario", "_geography", "_payment"]).reset_index(drop=True)


def iter_core_scenario_batches(
    properties: pd.DataFrame,
    price_tables: PriceTables,
    *,
    property_batch_size: int = PROPERTY_BATCH_SIZE,
) -> Iterator[pd.DataFrame]:
    ordered = _sorted_properties(properties)
    for start in range(0, len(ordered), int(property_batch_size)):
        batch = ordered.iloc[start : start + int(property_batch_size)].reset_index(drop=True)
        frames = [
            _core_combination(batch, price_tables, scenario, geography, payment, partial=False)
            for scenario in CORE_SCENARIO_IDS
            for geography in PRICE_GEOGRAPHIES
            for payment in PAYMENT_METHODS
        ]
        yield _sort_facts(pd.concat(frames, ignore_index=True))


def iter_oil_scenario_batches(
    properties: pd.DataFrame,
    price_tables: PriceTables,
    *,
    property_batch_size: int = PROPERTY_BATCH_SIZE,
) -> Iterator[pd.DataFrame]:
    ordered = _sorted_properties(properties)
    for start in range(0, len(ordered), int(property_batch_size)):
        batch = ordered.iloc[start : start + int(property_batch_size)].reset_index(drop=True)
        frames = [
            _oil_combination(batch, price_tables, scenario, partial=False)
            for scenario in OIL_SCENARIO_IDS
        ]
        yield _sort_facts(pd.concat(frames, ignore_index=True))


def iter_partial_scenario_batches(
    properties: pd.DataFrame,
    price_tables: PriceTables,
    *,
    property_batch_size: int = PROPERTY_BATCH_SIZE,
) -> Iterator[pd.DataFrame]:
    ordered = _sorted_properties(properties)
    for start in range(0, len(ordered), int(property_batch_size)):
        batch = ordered.iloc[start : start + int(property_batch_size)].reset_index(drop=True)
        frames: list[pd.DataFrame] = []
        core = batch.loc[
            batch[["weight_electricity", "weight_mains_gas"]].fillna(0).sum(axis=1).gt(0)
            & batch["ofgem_region"].notna()
        ].reset_index(drop=True)
        if not core.empty:
            frames.extend(
                _core_combination(core, price_tables, scenario, geography, payment, partial=True)
                for scenario in CORE_SCENARIO_IDS
                for geography in PRICE_GEOGRAPHIES
                for payment in PAYMENT_METHODS
            )
        oil = batch.loc[batch["weight_heating_oil"].fillna(0).gt(0)].reset_index(drop=True)
        if not oil.empty:
            frames.extend(
                _oil_combination(oil, price_tables, scenario, partial=True)
                for scenario in OIL_SCENARIO_IDS
            )
        if frames:
            yield _sort_facts(pd.concat(frames, ignore_index=True))

