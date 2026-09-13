"""Exact WP4 pathway accounting and non-exclusive mechanism flags."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import PROPERTY_BATCH_SIZE, SCENARIO_BURDEN_COLUMNS
from .constructs import type7_quantile


CORE_SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c")
MIXTURE_SCENARIOS = ("S1", "S2", "S3")
CONTRIBUTIONS = (
    "unit_electricity_burden_contribution",
    "unit_gas_burden_contribution",
    "unit_oil_burden_contribution",
    "standing_electricity_burden_contribution",
    "standing_gas_burden_contribution",
    "standing_total_burden_contribution",
    "zero_floor_burden_contribution",
    "total_uplift_burden_contribution",
)


@dataclass(frozen=True)
class MechanismBundle:
    scenario_profile: pd.DataFrame
    mixture_profile: pd.DataFrame


def _central_scenario_rows(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column, expected in (
        ("income_anchor", "msoa_mean"),
        ("price_geography", "actual_region"),
        ("payment_method", "Direct Debit"),
    ):
        if column not in result:
            raise ValueError(f"scenario mechanism input lacks {column}")
        result = result.loc[result[column].astype(str).eq(expected)]
    if result.empty:
        raise ValueError("central scenario path is empty")
    observed = result.groupby("property_id", sort=False)["scenario_id"].agg(
        lambda values: tuple(sorted(set(values), key=CORE_SCENARIOS.index))
    )
    if not observed.map(lambda values: values == CORE_SCENARIOS).all():
        raise ValueError("central scenario rows must contain exactly S0/S1/S2/S3/S4/S6a/S6b/S6c")
    if result.duplicated(["property_id", "scenario_id"]).any():
        raise ValueError("central scenario path has duplicate property/scenario rows")
    return result


def _validate_contributions(frame: pd.DataFrame) -> None:
    missing = sorted(set(CONTRIBUTIONS) - set(frame.columns))
    if missing:
        raise ValueError(f"mechanism contributions are missing columns: {missing}")
    oil = pd.to_numeric(frame["unit_oil_burden_contribution"], errors="coerce")
    if oil.notna().any():
        raise ValueError("non-applicable oil contribution must remain null on the core path")
    standing = (
        pd.to_numeric(frame["standing_electricity_burden_contribution"], errors="coerce")
        + pd.to_numeric(frame["standing_gas_burden_contribution"], errors="coerce")
    )
    standing_total = pd.to_numeric(
        frame["standing_total_burden_contribution"], errors="coerce"
    )
    if not np.allclose(standing, standing_total, rtol=0.0, atol=1e-10):
        raise ValueError("standing-charge contributions do not reconcile")
    reconstructed = (
        pd.to_numeric(frame["unit_electricity_burden_contribution"], errors="coerce")
        + pd.to_numeric(frame["unit_gas_burden_contribution"], errors="coerce")
        + oil.fillna(0.0)
        + standing_total
        + pd.to_numeric(frame["zero_floor_burden_contribution"], errors="coerce")
    )
    total = pd.to_numeric(frame["total_uplift_burden_contribution"], errors="coerce")
    if reconstructed.isna().any() or total.isna().any() or not np.allclose(
        reconstructed, total, rtol=0.0, atol=1e-10
    ):
        raise ValueError("additive mechanism contributions do not reconcile")


def _mean_columns(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    numeric = [
        "scenario_absolute_change",
        "scenario_burden_P90",
        "scenario_new_threshold_crossing_prob_gt_10",
        "scenario_AGaR_P90",
        *CONTRIBUTIONS,
    ]
    result = frame.groupby(group_columns, sort=True, as_index=False)[numeric].mean()
    return result.rename(columns={column: f"mean_{column}" for column in numeric})


def aggregate_scenario_mechanisms(frame: pd.DataFrame) -> MechanismBundle:
    central = _central_scenario_rows(frame)
    _validate_contributions(central)
    scenario = _mean_columns(
        central, ["lsoa21cd", "ladcd", "msoa21cd", "scenario_id"]
    )
    stress = scenario.loc[scenario["scenario_id"].isin(MIXTURE_SCENARIOS)].copy()
    if not stress.groupby("lsoa21cd")["scenario_id"].nunique().eq(3).all():
        raise ValueError("each LSOA mixture profile requires S1/S2/S3")
    mean_columns = [column for column in stress.columns if column.startswith("mean_")]
    mixture = stress.groupby(
        ["lsoa21cd", "ladcd", "msoa21cd"], sort=True, as_index=False
    )[mean_columns].mean()
    mixture["mixture_scenario_count"] = 3
    reconstructed = (
        mixture["mean_unit_electricity_burden_contribution"]
        + mixture["mean_unit_gas_burden_contribution"]
        + mixture["mean_unit_oil_burden_contribution"].fillna(0.0)
        + mixture["mean_standing_total_burden_contribution"]
        + mixture["mean_zero_floor_burden_contribution"]
    )
    if not np.allclose(
        reconstructed,
        mixture["mean_total_uplift_burden_contribution"],
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("mixture mechanism contributions do not reconcile")
    return MechanismBundle(
        scenario_profile=scenario.sort_values(
            ["ladcd", "lsoa21cd", "scenario_id"], kind="mergesort"
        ).reset_index(drop=True),
        mixture_profile=mixture.sort_values(
            ["ladcd", "lsoa21cd"], kind="mergesort"
        ).reset_index(drop=True),
    )


def aggregate_scenario_mechanisms_parquet(
    path: Path,
    *,
    batch_size: int = PROPERTY_BATCH_SIZE,
) -> MechanismBundle:
    """Stream complete property/scenario groups into exact LSOA accounting means."""
    parquet = pq.ParquetFile(path)
    projection = tuple(dict.fromkeys(SCENARIO_BURDEN_COLUMNS))
    missing = sorted(set(projection) - set(parquet.schema_arrow.names))
    if missing:
        raise ValueError(f"scenario mechanism source is missing columns: {missing}")
    numeric = [
        "scenario_absolute_change",
        "scenario_burden_P90",
        "scenario_new_threshold_crossing_prob_gt_10",
        "scenario_AGaR_P90",
        *CONTRIBUTIONS,
    ]
    keys = ["lsoa21cd", "ladcd", "msoa21cd", "scenario_id"]
    partials: list[pd.DataFrame] = []
    carry = pd.DataFrame(columns=projection)
    previous_property: str | None = None

    def process(frame: pd.DataFrame) -> None:
        nonlocal previous_property
        if frame.empty:
            return
        central = _central_scenario_rows(frame)
        _validate_contributions(central)
        property_ids = central["property_id"].drop_duplicates().astype(str)
        if previous_property is not None and property_ids.iloc[0] <= previous_property:
            raise ValueError("scenario property groups are not globally ordered")
        if not property_ids.is_monotonic_increasing:
            raise ValueError("scenario property groups are not batch ordered")
        previous_property = property_ids.iloc[-1]
        pieces: list[pd.DataFrame] = []
        for column in numeric:
            values = pd.to_numeric(central[column], errors="coerce")
            if column != "unit_oil_burden_contribution" and (
                values.isna().any() or (~np.isfinite(values)).any()
            ):
                raise ValueError(f"scenario mechanism values must be finite: {column}")
            work = central[keys].copy()
            work[column] = values
            grouped = work.groupby(keys, sort=True)[column].agg(
                value_sum="sum", value_count="count"
            ).reset_index()
            grouped = grouped.rename(
                columns={
                    "value_sum": f"{column}__sum",
                    "value_count": f"{column}__count",
                }
            )
            pieces.append(grouped)
        combined = pieces[0]
        for piece in pieces[1:]:
            combined = combined.merge(piece, on=keys, validate="one_to_one")
        partials.append(combined)

    batches = parquet.iter_batches(batch_size=int(batch_size), columns=list(projection))
    for batch in batches:
        frame = batch.to_pandas()
        if not carry.empty:
            frame = pd.concat([carry, frame], ignore_index=True)
        last_property = str(frame.iloc[-1]["property_id"])
        complete_mask = ~frame["property_id"].astype(str).eq(last_property)
        process(frame.loc[complete_mask].copy())
        carry = frame.loc[~complete_mask].copy().reset_index(drop=True)
    process(carry)
    if not partials:
        raise ValueError("scenario mechanism source is empty")
    combined = pd.concat(partials, ignore_index=True)
    aggregate_columns = [
        column
        for column in combined
        if column.endswith("__sum") or column.endswith("__count")
    ]
    scenario = combined.groupby(keys, sort=True, as_index=False)[aggregate_columns].sum()
    for column in numeric:
        scenario[f"mean_{column}"] = (
            scenario[f"{column}__sum"] / scenario[f"{column}__count"]
        )
    scenario = scenario.drop(columns=aggregate_columns)
    scenario = scenario[
        keys + [f"mean_{column}" for column in numeric]
    ].sort_values(["ladcd", "lsoa21cd", "scenario_id"], kind="mergesort").reset_index(drop=True)
    stress = scenario.loc[scenario["scenario_id"].isin(MIXTURE_SCENARIOS)].copy()
    if not stress.groupby("lsoa21cd")["scenario_id"].nunique().eq(3).all():
        raise ValueError("each streamed LSOA mixture profile requires S1/S2/S3")
    mean_columns = [column for column in scenario if column.startswith("mean_")]
    mixture = stress.groupby(
        ["lsoa21cd", "ladcd", "msoa21cd"], sort=True, as_index=False
    )[mean_columns].mean()
    mixture["mixture_scenario_count"] = 3
    reconstructed = (
        mixture["mean_unit_electricity_burden_contribution"]
        + mixture["mean_unit_gas_burden_contribution"]
        + mixture["mean_unit_oil_burden_contribution"].fillna(0.0)
        + mixture["mean_standing_total_burden_contribution"]
        + mixture["mean_zero_floor_burden_contribution"]
    )
    if not np.allclose(
        reconstructed,
        mixture["mean_total_uplift_burden_contribution"],
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("streamed mixture mechanism contributions do not reconcile")
    return MechanismBundle(
        scenario_profile=scenario,
        mixture_profile=mixture.sort_values(
            ["ladcd", "lsoa21cd"], kind="mergesort"
        ).reset_index(drop=True),
    )


def add_mechanism_flags(frame: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "high_baseline_component": "core_mean_property_baseline_burden_P90",
        "high_shock_uplift_component": "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
        "high_new_crossing_component": "mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
    }
    missing = sorted(set(mapping.values()) - set(frame.columns))
    if missing:
        raise ValueError(f"mechanism flag input is missing columns: {missing}")
    result = frame.copy()
    for flag, value_column in mapping.items():
        result[flag] = pd.array([pd.NA] * len(result), dtype="boolean")
        for _, index in result.groupby("ladcd", sort=True).groups.items():
            values = pd.to_numeric(result.loc[index, value_column], errors="coerce")
            if values.isna().any() or (~np.isfinite(values)).any():
                raise ValueError(f"mechanism values must be finite: {value_column}")
            threshold = type7_quantile(values.to_numpy(), 0.75)
            result.loc[index, flag] = values.ge(threshold).to_numpy()
        result[flag] = result[flag].astype("boolean")
    return result
