"""Property bridge and geography-complete LSOA context joins."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from .config import PROPERTY_BRIDGE_COLUMNS, SAMPLE_FLAG_FIELDS


def load_property_bridge(path: Union[Path, str]) -> pd.DataFrame:
    """Read only the locked, non-identifying property bridge fields."""
    bridge = pd.read_parquet(path, columns=list(PROPERTY_BRIDGE_COLUMNS))
    if bridge["property_id"].isna().any() or bridge["property_id"].duplicated().any():
        raise ValueError("Canonical property_id must be complete and unique")
    for column in ("source_lad_code", "ladcd", "ladnm", "lsoa21cd", "msoa21cd"):
        bridge[column] = bridge[column].astype("string")
        if bridge[column].isna().any():
            raise ValueError(f"Foundation bridge has missing {column}")
    for flag in SAMPLE_FLAG_FIELDS:
        valid_flag = bridge[flag].map(
            lambda value: isinstance(value, (bool, np.bool_))
            or (
                isinstance(value, (int, np.integer))
                and value in (0, 1)
            )
        )
        if not valid_flag.all():
            raise ValueError(f"Foundation bridge has invalid {flag} values")
        bridge[flag] = bridge[flag].astype(bool)
    relationship_violations = {
        "sample_valid10_outside_coverage": int(
            (bridge["sample_valid10"] & ~bridge["sample_coverage"]).sum()
        ),
        "sample_strict_uprn_outside_coverage": int(
            (
                bridge["sample_strict_uprn"]
                & ~bridge["sample_coverage"]
            ).sum()
        ),
        "sample_valid10_strict_uprn_mismatch": int(
            (
                bridge["sample_valid10_strict_uprn"]
                != (
                    bridge["sample_valid10"]
                    & bridge["sample_strict_uprn"]
                )
            ).sum()
        ),
    }
    if any(relationship_violations.values()):
        raise ValueError(
            "Foundation sample membership relationships are invalid: "
            f"{relationship_violations}"
        )
    if not bridge["sample_coverage"].all():
        raise ValueError("Canonical master must contain coverage rows only")
    return bridge


def summarise_lsoa_geography(bridge: pd.DataFrame) -> pd.DataFrame:
    """Aggregate safe property counts after confirming stable LSOA geography."""
    stable = ["source_lad_code", "ladcd", "ladnm", "msoa21cd"]
    uniqueness = bridge.groupby("lsoa21cd", sort=False)[stable].nunique(dropna=False)
    if (uniqueness != 1).any().any():
        raise ValueError("Foundation geography is not stable within LSOA")
    grouped = (
        bridge.groupby("lsoa21cd", sort=True)
        .agg(
            source_lad_code=("source_lad_code", "first"),
            ladcd=("ladcd", "first"),
            ladnm=("ladnm", "first"),
            msoa21cd=("msoa21cd", "first"),
            coverage_property_count=("property_id", "size"),
            valid10_property_count=("sample_valid10", "sum"),
            strict_uprn_property_count=("sample_strict_uprn", "sum"),
            valid10_strict_uprn_property_count=("sample_valid10_strict_uprn", "sum"),
        )
        .reset_index()
    )
    count_columns = [column for column in grouped.columns if column.endswith("_property_count")]
    grouped[count_columns] = grouped[count_columns].astype("int64")
    return grouped


def _merge_complete(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    key: str,
    validate: str,
    label: str,
    required_columns: tuple[str, ...],
) -> pd.DataFrame:
    expected_rows = len(left)
    merged = left.merge(right, on=key, how="left", validate=validate)
    if len(merged) != expected_rows:
        raise ValueError(f"{label} changed the LSOA row count")
    missing = merged.loc[:, list(required_columns)].isna().any(axis=1)
    if missing.any():
        keys = merged.loc[missing, ["lsoa21cd", "msoa21cd"]].head(10)
        raise ValueError(f"{label} has unmatched rows:\n{keys.to_string(index=False)}")
    return merged


def join_lsoa_context(
    lsoa_geography: pd.DataFrame,
    income: pd.DataFrame,
    iod: pd.DataFrame,
    population: pd.DataFrame,
    fuel_poverty: pd.DataFrame,
) -> pd.DataFrame:
    """Join complete official context inputs and validate their geography."""
    context = _merge_complete(
        lsoa_geography, income, key="msoa21cd", validate="many_to_one",
        label="MSOA income join", required_columns=("msoa_income_mean", "msoa_income_upper", "msoa_income_lower", "income_source_ladcd"),
    )
    context = _merge_complete(
        context, iod, key="lsoa21cd", validate="one_to_one", label="IoD join",
        required_columns=("iod_income_score", "iod_source_ladcd"),
    )
    context = _merge_complete(
        context, population, key="lsoa21cd", validate="one_to_one", label="IoD population join",
        required_columns=("iod_total_population",),
    )
    context = _merge_complete(
        context, fuel_poverty, key="lsoa21cd", validate="one_to_one", label="official fuel-poverty join",
        required_columns=("official_fuel_poverty_rate", "fuel_poverty_source_ladcd"),
    )

    for column in ("ladcd", "income_source_ladcd", "iod_source_ladcd", "fuel_poverty_source_ladcd"):
        if not context[column].eq(context["source_lad_code"]).all():
            raise ValueError(f"LAD mismatch in {column}")
    if not context["iod_total_population"].eq(context["iod_total_population_file7"]).all():
        raise ValueError("IoD population files disagree")

    reconstructed_rate = context["fuel_poverty_households_in_fuel_poverty"] / context["fuel_poverty_households"]
    if not np.allclose(reconstructed_rate, context["official_fuel_poverty_rate"], rtol=0, atol=1e-10):
        raise ValueError("Official fuel-poverty percentage disagrees with counts")
    return context.sort_values(["source_lad_code", "msoa21cd", "lsoa21cd"]).reset_index(drop=True)
