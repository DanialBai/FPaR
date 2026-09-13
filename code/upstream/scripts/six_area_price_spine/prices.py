"""Canonical regional, common-reference, and reconciliation price tables.

This module is deliberately an assembly layer.  It accepts already parsed
official evidence, validates the complete locked key spaces, and never
substitutes regional means or proxy observations for missing official rows.
"""

from __future__ import annotations

import json
import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import (
    COMMON_REFERENCE_LAD_WEIGHTS,
    COMMON_REFERENCE_REGIONS,
    EXPECTED_COMMON_PRICE_ROWS,
    EXPECTED_REGIONAL_PRICE_ROWS,
    LEAVE_S3_OUT_MIXTURE_WEIGHTS,
    OFGEM_REGIONS,
    PAYMENT_METHODS,
    PRICE_SCENARIOS,
    STRESS_MIXTURE_WEIGHTS,
)
from .ofgem import ParsedOfgemPeriod


REGIONAL_COLUMNS = (
    "scenario_family",
    "scenario_id",
    "scenario_label",
    "scenario_role",
    "period_start",
    "period_end",
    "reference_period",
    "ofgem_region",
    "gsp_group",
    "ladcd",
    "lad_weight",
    "price_geography",
    "payment_method",
    "meter_type",
    "fuel",
    "unit_rate_p_per_kwh_inc_vat",
    "standing_p_per_day_inc_vat",
    "oil_p_per_litre_inc_vat",
    "oil_peak_month",
    "oil_peak_month_p_per_litre_inc_vat",
    "benchmark_kwh",
    "raw_vat_status",
    "vat_multiplier",
    "canonical_vat_status",
    "price_currency",
    "unit_rate_unit",
    "standing_charge_unit",
    "oil_price_unit",
    "price_basis",
    "source_file",
    "source_sheet",
    "source_url",
    "source_version",
    "download_date",
    "sha256",
    "parser_fallback_flag",
    "proxy_flag",
    "hybrid_source_flag",
    "notes",
)
COMMON_EXTRA_COLUMNS = (
    "row_role",
    "contribution_region",
    "weighted_unit_rate",
    "weighted_standing_charge",
)
PRICE_KEY = ("ofgem_region", "payment_method", "fuel")
SCENARIO_PRICE_KEY = ("scenario_id",) + PRICE_KEY
OFGEM_SCENARIO_IDS = ("S0", "S1", "S2", "S3", "S6a", "S6b", "S6c")
COMMON_SCENARIO_IDS = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c")
OIL_SCENARIO_IDS = ("S0-oil", "S5")
_SCENARIOS = {scenario.scenario_id: scenario for scenario in PRICE_SCENARIOS}
_OFGEM_DATE_TO_ID = {
    (_SCENARIOS[scenario_id].period_start, _SCENARIOS[scenario_id].period_end):
    scenario_id
    for scenario_id in OFGEM_SCENARIO_IDS
}
_EXPECTED_PRICE_KEYS = {
    (region, payment, fuel)
    for region in OFGEM_REGIONS
    for payment in PAYMENT_METHODS
    for fuel in ("electricity", "gas")
}
_PROVENANCE_COLUMNS = (
    "source_file",
    "source_sheet",
    "source_url",
    "sha256",
)
_GB_PROVENANCE_COLUMNS = (
    "source_file",
    "source_sheet",
    "source_url",
    "source_version",
    "sha256",
)


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _not_blank(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().ne("")


def _require_provenance(
    frame: pd.DataFrame,
    name: str,
    columns: Sequence[str] = _PROVENANCE_COLUMNS,
) -> None:
    _require_columns(frame, columns, name)
    for column in columns:
        if not _not_blank(frame[column]).all():
            raise ValueError(f"{name} has blank provenance in {column}")


def _require_false(frame: pd.DataFrame, column: str, name: str) -> None:
    _require_columns(frame, (column,), name)
    valid = frame[column].map(
        lambda value: isinstance(value, (bool, np.bool_)) and not bool(value)
    )
    if not valid.all():
        raise ValueError(f"{name} requires boolean {column}=false")


def _require_true(frame: pd.DataFrame, column: str, name: str) -> None:
    _require_columns(frame, (column,), name)
    valid = frame[column].map(
        lambda value: isinstance(value, (bool, np.bool_)) and bool(value)
    )
    if not valid.all():
        raise ValueError(f"{name} requires boolean {column}=true")


def _require_positive_finite(
    frame: pd.DataFrame, columns: Sequence[str], name: str
) -> None:
    _require_columns(frame, columns, name)
    for column in columns:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if not numeric.map(lambda value: math.isfinite(value) and value > 0).all():
            raise ValueError(f"{name} has a non-positive or non-finite {column}")


def _require_exact_price_keys(frame: pd.DataFrame, name: str) -> None:
    _require_columns(frame, PRICE_KEY, name)
    if frame.duplicated(list(PRICE_KEY)).any():
        raise ValueError(f"{name} has duplicate regional price keys")
    actual = set(frame.loc[:, PRICE_KEY].itertuples(index=False, name=None))
    if actual != _EXPECTED_PRICE_KEYS:
        missing = len(_EXPECTED_PRICE_KEYS.difference(actual))
        extra = len(actual.difference(_EXPECTED_PRICE_KEYS))
        raise ValueError(
            f"{name} does not have the exact regional key space "
            f"(missing={missing}, extra={extra})"
        )


def _scenario_values(scenario_id: str) -> dict[str, object]:
    scenario = _SCENARIOS[scenario_id]
    return {
        "scenario_id": scenario_id,
        "scenario_label": scenario.label,
        "scenario_role": scenario.role,
        "period_start": scenario.period_start,
        "period_end": scenario.period_end,
        "reference_period": (
            f"{scenario.period_start}/{scenario.period_end}"
        ),
    }


def _component_scalar(value: object) -> object:
    """Convert pandas missing scalars to the JSON null representation."""
    return None if pd.isna(value) else value


def _scalar_equal(left: object, right: object) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    if pd.isna(left) or pd.isna(right):
        return False
    return bool(left == right)


def _add_missing_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy(deep=True)
    for column in REGIONAL_COLUMNS:
        if column not in result:
            result[column] = pd.NA
    return result.loc[:, REGIONAL_COLUMNS]


def _normalise_ofgem_period(
    parsed: ParsedOfgemPeriod, scenario_id: str
) -> pd.DataFrame:
    name = f"Ofgem {scenario_id}"
    rows = parsed.regional_rows.copy(deep=True)
    if parsed.parser_fallback_flag:
        raise ValueError(f"{name} parser used a fallback")
    _require_exact_price_keys(rows, name)
    _require_positive_finite(
        rows,
        ("unit_rate_p_per_kwh_inc_vat", "standing_p_per_day_inc_vat"),
        name,
    )
    _require_false(rows, "parser_fallback_flag", name)
    _require_false(rows, "proxy_flag", name)
    _require_false(rows, "hybrid_source_flag", name)
    _require_provenance(rows, name)
    if not rows["source_version"].eq(parsed.workbook_version).all():
        raise ValueError(f"{name} source_version does not match parsed workbook")
    scenario = _SCENARIOS[scenario_id]
    if (
        parsed.period.period_start != scenario.period_start
        or parsed.period.period_end != scenario.period_end
    ):
        raise ValueError(f"{name} period does not match the locked scenario")
    for column, value in _scenario_values(scenario_id).items():
        rows[column] = value
    rows["scenario_family"] = "regulated_tariff"
    rows["gsp_group"] = pd.NA
    rows["ladcd"] = pd.NA
    rows["lad_weight"] = pd.NA
    rows["oil_p_per_litre_inc_vat"] = pd.NA
    rows["oil_peak_month"] = pd.NA
    rows["oil_peak_month_p_per_litre_inc_vat"] = pd.NA
    rows["oil_price_unit"] = pd.NA
    return _add_missing_columns(rows)


def _validate_epg_unit_provenance(epg: pd.DataFrame, name: str) -> None:
    """Bind component declarations to the parser's generic EPG evidence."""
    _require_provenance(epg, name)
    component_to_generic = {
        "unit_rate_source_file": "source_file",
        "unit_rate_source_table": "source_sheet",
        "unit_rate_source_url": "source_url",
        "unit_rate_source_sha256": "sha256",
    }
    _require_columns(epg, component_to_generic, name)
    for component, generic in component_to_generic.items():
        if not epg[component].equals(epg[generic]):
            raise ValueError(
                f"{name} component {component} does not match generic "
                f"EPG {generic}"
            )
    _require_columns(epg, ("source_version",), name)
    if epg["source_version"].notna().any():
        raise ValueError(
            f"{name} is unversioned; generic source_version must be null"
        )
    if (
        "unit_rate_source_version" in epg
        and epg["unit_rate_source_version"].notna().any()
    ):
        raise ValueError(
            f"{name} cannot claim a component-only EPG source version"
        )


def _normalise_s4(epg_rows: pd.DataFrame, s3_rows: pd.DataFrame) -> pd.DataFrame:
    name = "S4 EPG hybrid"
    epg = epg_rows.copy(deep=True)
    _require_exact_price_keys(epg, name)
    _require_positive_finite(
        epg,
        ("unit_rate_p_per_kwh_inc_vat", "standing_p_per_day_inc_vat"),
        name,
    )
    _require_false(epg, "parser_fallback_flag", name)
    _require_false(epg, "proxy_flag", name)
    _require_true(epg, "hybrid_source_flag", name)
    _validate_epg_unit_provenance(epg, name)
    component_columns = (
        "unit_rate_source_file",
        "unit_rate_source_table",
        "unit_rate_source_url",
        "unit_rate_source_sha256",
        "standing_charge_source_file",
        "standing_charge_source_sheet",
        "standing_charge_source_url",
        "standing_charge_source_version",
        "standing_charge_sha256",
    )
    _require_provenance(epg, name, component_columns)
    s3 = s3_rows.loc[
        :,
        list(PRICE_KEY)
        + [
            "standing_p_per_day_inc_vat",
            "source_file",
            "source_sheet",
            "source_url",
            "source_version",
            "sha256",
        ],
    ].copy()
    merged = epg.merge(
        s3,
        on=list(PRICE_KEY),
        how="left",
        validate="one_to_one",
        suffixes=("_epg", "_s3"),
    )
    if not merged["standing_p_per_day_inc_vat_epg"].equals(
        merged["standing_p_per_day_inc_vat_s3"]
    ):
        raise ValueError("S4 standing charges do not equal exact S3 keys")
    checks = (
        ("standing_charge_source_file", "source_file_s3"),
        ("standing_charge_source_sheet", "source_sheet_s3"),
        ("standing_charge_source_url", "source_url_s3"),
        ("standing_charge_source_version", "source_version_s3"),
        ("standing_charge_sha256", "sha256_s3"),
    )
    for declared, actual in checks:
        if not merged[declared].equals(merged[actual]):
            raise ValueError(f"S4 {declared} does not match S3 provenance")

    rows = epg.copy(deep=True)
    rows["standing_p_per_day_inc_vat"] = merged[
        "standing_p_per_day_inc_vat_s3"
    ].to_numpy()
    for column, value in _scenario_values("S4").items():
        rows[column] = value
    rows["scenario_family"] = "regulated_tariff"
    rows["gsp_group"] = pd.NA
    rows["ladcd"] = pd.NA
    rows["lad_weight"] = pd.NA
    rows["oil_p_per_litre_inc_vat"] = pd.NA
    rows["oil_peak_month"] = pd.NA
    rows["oil_peak_month_p_per_litre_inc_vat"] = pd.NA
    rows["oil_price_unit"] = pd.NA
    rows["source_file"] = [
        json.dumps(
            {"standing": standing, "unit": unit},
            sort_keys=True,
            separators=(",", ":"),
        )
        for standing, unit in zip(
            rows["standing_charge_source_file"],
            rows["unit_rate_source_file"],
        )
    ]
    rows["source_sheet"] = [
        json.dumps(
            {"standing": standing, "unit": unit},
            sort_keys=True,
            separators=(",", ":"),
        )
        for standing, unit in zip(
            rows["standing_charge_source_sheet"],
            rows["unit_rate_source_table"],
        )
    ]
    rows["source_url"] = [
        json.dumps(
            {"standing": standing, "unit": unit},
            sort_keys=True,
            separators=(",", ":"),
        )
        for standing, unit in zip(
            rows["standing_charge_source_url"],
            rows["unit_rate_source_url"],
        )
    ]
    unit_source_versions = rows["source_version"].copy()
    rows["source_version"] = [
        json.dumps(
            {
                "standing": _component_scalar(standing),
                "unit": _component_scalar(unit),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        for standing, unit in zip(
            rows["standing_charge_source_version"], unit_source_versions
        )
    ]
    rows["sha256"] = [
        json.dumps(
            {"standing": standing, "unit": unit},
            sort_keys=True,
            separators=(",", ":"),
        )
        for standing, unit in zip(
            rows["standing_charge_sha256"],
            rows["unit_rate_source_sha256"],
        )
    ]
    return _add_missing_columns(rows)


def _validate_oil_source_rows(rows: pd.DataFrame) -> None:
    name = "DESNZ oil scenarios"
    _require_columns(
        rows,
        (
            "scenario_id",
            "period_start",
            "period_end",
            "fuel",
            "oil_p_per_litre_inc_vat",
            "month_count",
            "s5_peak_month",
            "s5_peak_oil_p_per_litre_inc_vat",
            "parser_fallback_flag",
            "proxy_flag",
            "hybrid_source_flag",
        ),
        name,
    )
    if rows["scenario_id"].tolist() != list(OIL_SCENARIO_IDS):
        raise ValueError("oil rows must contain exactly S0-oil then S5")
    if rows["scenario_id"].duplicated().any() or len(rows) != 2:
        raise ValueError("oil scenario keys must be unique")
    if not rows["fuel"].eq("heating_oil").all():
        raise ValueError("oil scenarios must use heating_oil")
    _require_positive_finite(rows, ("oil_p_per_litre_inc_vat",), name)
    _require_false(rows, "parser_fallback_flag", name)
    _require_false(rows, "proxy_flag", name)
    _require_false(rows, "hybrid_source_flag", name)
    _require_provenance(rows, name)
    regulated_columns = (
        "ofgem_region",
        "price_geography",
        "payment_method",
        "meter_type",
        "unit_rate_p_per_kwh_inc_vat",
        "standing_p_per_day_inc_vat",
        "benchmark_kwh",
        "unit_rate_unit",
        "standing_charge_unit",
    )
    _require_columns(rows, regulated_columns, name)
    if not rows.loc[:, regulated_columns].isna().all().all():
        raise ValueError("oil source rows must not carry regulated-tariff fields")
    indexed = rows.set_index("scenario_id", verify_integrity=True)
    expected_counts = {"S0-oil": 6, "S5": 4}
    for scenario_id, expected_count in expected_counts.items():
        month_count = indexed.loc[scenario_id, "month_count"]
        if not isinstance(month_count, (int, np.integer)) or isinstance(
            month_count, (bool, np.bool_)
        ) or int(month_count) != expected_count:
            raise ValueError(
                f"{scenario_id} oil month_count must equal {expected_count}"
            )
    s0 = indexed.loc["S0-oil"]
    if pd.notna(s0["s5_peak_month"]) or pd.notna(
        s0["s5_peak_oil_p_per_litre_inc_vat"]
    ):
        raise ValueError("S0-oil peak fields must both be null")
    s5 = indexed.loc["S5"]
    valid_peak_months = {
        "2022-03-01",
        "2022-04-01",
        "2022-05-01",
        "2022-06-01",
    }
    if s5["s5_peak_month"] not in valid_peak_months:
        raise ValueError("S5 oil peak month is outside the locked window")
    peak = pd.to_numeric(
        pd.Series([s5["s5_peak_oil_p_per_litre_inc_vat"]]),
        errors="coerce",
    ).iloc[0]
    mean = float(s5["oil_p_per_litre_inc_vat"])
    if not math.isfinite(peak) or peak <= 0 or peak < mean:
        raise ValueError("S5 oil peak must be finite, positive, and >= mean")
    for scenario_id, record in rows.set_index("scenario_id").iterrows():
        scenario = _SCENARIOS[scenario_id]
        if (
            record["period_start"] != scenario.period_start
            or record["period_end"] != scenario.period_end
        ):
            raise ValueError(f"{scenario_id} oil period is not locked")


def _normalise_oil(oil_rows: pd.DataFrame) -> pd.DataFrame:
    rows = oil_rows.copy(deep=True)
    _validate_oil_source_rows(rows)
    rows["scenario_family"] = "heating_oil"
    rows["scenario_role"] = rows["scenario_id"].map(
        lambda value: _SCENARIOS[value].role
    )
    rows["scenario_label"] = rows["scenario_id"].map(
        lambda value: _SCENARIOS[value].label
    )
    rows["reference_period"] = rows["scenario_id"].map(
        lambda value: (
            f"{_SCENARIOS[value].period_start}/{_SCENARIOS[value].period_end}"
        )
    )
    rows["oil_peak_month"] = rows["s5_peak_month"]
    rows["oil_peak_month_p_per_litre_inc_vat"] = rows[
        "s5_peak_oil_p_per_litre_inc_vat"
    ]
    rows["source_version"] = "DESNZ petroleum table 4.1.1"
    rows["download_date"] = pd.NA
    rows["gsp_group"] = pd.NA
    rows["ladcd"] = pd.NA
    rows["lad_weight"] = pd.NA
    for column in (
        "ofgem_region",
        "price_geography",
        "payment_method",
        "meter_type",
        "unit_rate_p_per_kwh_inc_vat",
        "standing_p_per_day_inc_vat",
        "benchmark_kwh",
        "unit_rate_unit",
        "standing_charge_unit",
    ):
        rows[column] = pd.NA
    return _add_missing_columns(rows)


def assemble_regional_price_spine(
    ofgem_periods: Sequence[ParsedOfgemPeriod],
    epg_rows: pd.DataFrame,
    oil_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble the exact 674-row official regional scenario spine."""
    if len(ofgem_periods) != len(OFGEM_SCENARIO_IDS):
        raise ValueError("exactly seven Ofgem scenario periods are required")
    identified: dict[str, ParsedOfgemPeriod] = {}
    for parsed in ofgem_periods:
        key = (parsed.period.period_start, parsed.period.period_end)
        scenario_id = _OFGEM_DATE_TO_ID.get(key)
        if scenario_id is None or scenario_id in identified:
            raise ValueError(f"unknown or duplicate Ofgem period {key}")
        identified[scenario_id] = parsed
    if set(identified) != set(OFGEM_SCENARIO_IDS):
        raise ValueError("Ofgem periods do not cover the locked scenarios")
    ofgem_frames = [
        _normalise_ofgem_period(identified[scenario_id], scenario_id)
        for scenario_id in OFGEM_SCENARIO_IDS
    ]
    s3 = ofgem_frames[OFGEM_SCENARIO_IDS.index("S3")]
    s4 = _normalise_s4(epg_rows, s3)
    oil = _normalise_oil(oil_rows)
    by_id = {
        frame["scenario_id"].iloc[0]: frame
        for frame in (*ofgem_frames, s4, oil.iloc[[0]], oil.iloc[[1]])
    }
    ordered = [by_id[scenario.scenario_id] for scenario in PRICE_SCENARIOS]
    regional = pd.concat(
        [frame.dropna(axis=1, how="all") for frame in ordered],
        ignore_index=True,
    )
    regional = _add_missing_columns(regional)
    if len(regional) != EXPECTED_REGIONAL_PRICE_ROWS:
        raise ValueError(
            f"regional spine has {len(regional)} rows, expected "
            f"{EXPECTED_REGIONAL_PRICE_ROWS}"
        )
    return regional


def _validate_canonical_oil_rows(oil_rows: pd.DataFrame) -> None:
    name = "canonical oil rows"
    if len(oil_rows) != 2 or oil_rows["scenario_id"].tolist() != list(
        OIL_SCENARIO_IDS
    ):
        raise ValueError(f"{name} require exactly S0-oil then S5")
    if not oil_rows["fuel"].eq("heating_oil").all():
        raise ValueError(f"{name} must use heating_oil")
    _require_positive_finite(oil_rows, ("oil_p_per_litre_inc_vat",), name)
    _require_false(oil_rows, "parser_fallback_flag", name)
    _require_false(oil_rows, "proxy_flag", name)
    _require_false(oil_rows, "hybrid_source_flag", name)
    _require_provenance(oil_rows, name)
    if not oil_rows["source_version"].eq(
        "DESNZ petroleum table 4.1.1"
    ).all():
        raise ValueError(f"{name} have an invalid source version")
    if not oil_rows["download_date"].isna().all():
        raise ValueError(f"{name} download_date must be null")
    regulated_columns = (
        "ofgem_region",
        "gsp_group",
        "ladcd",
        "lad_weight",
        "price_geography",
        "payment_method",
        "meter_type",
        "unit_rate_p_per_kwh_inc_vat",
        "standing_p_per_day_inc_vat",
        "benchmark_kwh",
        "unit_rate_unit",
        "standing_charge_unit",
    )
    if not oil_rows.loc[:, regulated_columns].isna().all().all():
        raise ValueError(f"{name} must not carry regulated-tariff fields")
    indexed = oil_rows.set_index("scenario_id", verify_integrity=True)
    s0 = indexed.loc["S0-oil"]
    if pd.notna(s0["oil_peak_month"]) or pd.notna(
        s0["oil_peak_month_p_per_litre_inc_vat"]
    ):
        raise ValueError("canonical S0-oil peak fields must both be null")
    s5 = indexed.loc["S5"]
    if s5["oil_peak_month"] not in {
        "2022-03-01",
        "2022-04-01",
        "2022-05-01",
        "2022-06-01",
    }:
        raise ValueError("canonical S5 oil peak month is outside its window")
    peak = pd.to_numeric(
        pd.Series([s5["oil_peak_month_p_per_litre_inc_vat"]]),
        errors="coerce",
    ).iloc[0]
    mean = float(s5["oil_p_per_litre_inc_vat"])
    if not math.isfinite(peak) or peak <= 0 or peak < mean:
        raise ValueError(
            "canonical S5 oil peak must be finite, positive, and >= mean"
        )


def _validate_regional_spine(regional_spine: pd.DataFrame) -> None:
    name = "regional price spine"
    _require_columns(regional_spine, REGIONAL_COLUMNS, name)
    if tuple(regional_spine.columns) != REGIONAL_COLUMNS:
        raise ValueError("regional price spine does not have the canonical schema")
    if len(regional_spine) != EXPECTED_REGIONAL_PRICE_ROWS:
        raise ValueError("regional price spine has an invalid row count")
    if set(regional_spine["scenario_id"]) != set(_SCENARIOS):
        raise ValueError("regional price spine has unknown or missing scenarios")
    _validate_canonical_oil_rows(
        regional_spine[
            regional_spine["scenario_id"].isin(OIL_SCENARIO_IDS)
        ].copy()
    )
    regulated = regional_spine[
        regional_spine["fuel"].isin(("electricity", "gas"))
    ]
    if regulated.duplicated(list(SCENARIO_PRICE_KEY)).any():
        raise ValueError("regional price spine has duplicate canonical keys")
    expected_keys = {
        (scenario_id, *price_key)
        for scenario_id in COMMON_SCENARIO_IDS
        for price_key in _EXPECTED_PRICE_KEYS
    }
    actual_keys = set(
        regulated.loc[:, SCENARIO_PRICE_KEY].itertuples(index=False, name=None)
    )
    if actual_keys != expected_keys:
        raise ValueError("regional price spine has an incomplete canonical key space")
    _require_positive_finite(
        regulated,
        ("unit_rate_p_per_kwh_inc_vat", "standing_p_per_day_inc_vat"),
        name,
    )
    _require_false(regional_spine, "parser_fallback_flag", name)
    _require_false(regional_spine, "proxy_flag", name)
    expected_hybrid = regional_spine["scenario_id"].eq("S4")
    hybrid_valid = pd.Series(
        [
            isinstance(value, (bool, np.bool_))
            and bool(value) == bool(expected)
            for value, expected in zip(
                regional_spine["hybrid_source_flag"], expected_hybrid
            )
        ],
        index=regional_spine.index,
    )
    if not hybrid_valid.all():
        raise ValueError(
            "regional price spine requires boolean hybrid_source_flag=true "
            "only for S4"
        )
    _require_provenance(regional_spine, name)


def build_common_reference(regional_spine: pd.DataFrame) -> pd.DataFrame:
    """Build six equal-LAD contributions and one aggregate per tariff key."""
    _validate_regional_spine(regional_spine)
    source = regional_spine[
        regional_spine["scenario_id"].isin(COMMON_SCENARIO_IDS)
        & regional_spine["fuel"].isin(("electricity", "gas"))
    ].copy(deep=True)
    contributions: list[dict[str, object]] = []
    aggregates: list[dict[str, object]] = []
    scenario_order = {value: index for index, value in enumerate(COMMON_SCENARIO_IDS)}
    source["_scenario_order"] = source["scenario_id"].map(scenario_order)
    source = source.sort_values(
        ["_scenario_order", "payment_method", "fuel", "ofgem_region"],
        kind="stable",
    )
    combo_columns = ["scenario_id", "payment_method", "fuel"]
    for combo, group in source.groupby(combo_columns, sort=False):
        lookup = group.set_index("ofgem_region", verify_integrity=True)
        combo_contributions: list[dict[str, object]] = []
        for ladcd, region in COMMON_REFERENCE_REGIONS.items():
            row = lookup.loc[region].drop(labels="_scenario_order").to_dict()
            weight = float(COMMON_REFERENCE_LAD_WEIGHTS[ladcd])
            row["ofgem_region"] = region
            row["ladcd"] = ladcd
            row["lad_weight"] = weight
            row["row_role"] = "lad_contribution"
            row["contribution_region"] = region
            # Preserve the locked analytical operation exactly.  Computing
            # ``value * (1 / 6)`` can differ by one ULP from ``value / 6``.
            row["weighted_unit_rate"] = (
                row["unit_rate_p_per_kwh_inc_vat"] / 6
            )
            row["weighted_standing_charge"] = (
                row["standing_p_per_day_inc_vat"] / 6
            )
            combo_contributions.append(row)
            contributions.append(row)
        aggregate = combo_contributions[0].copy()
        aggregate["ofgem_region"] = pd.NA
        aggregate["gsp_group"] = pd.NA
        aggregate["ladcd"] = pd.NA
        aggregate["lad_weight"] = pd.NA
        aggregate["price_geography"] = "six-LAD equal-weight common reference"
        aggregate["unit_rate_p_per_kwh_inc_vat"] = math.fsum(
            row["weighted_unit_rate"] for row in combo_contributions
        )
        aggregate["standing_p_per_day_inc_vat"] = math.fsum(
            row["weighted_standing_charge"] for row in combo_contributions
        )
        aggregate["row_role"] = "common_reference"
        aggregate["contribution_region"] = pd.NA
        aggregate["weighted_unit_rate"] = pd.NA
        aggregate["weighted_standing_charge"] = pd.NA
        evidence = [
            f"{row['ladcd']}:{row['contribution_region']}"
            for row in combo_contributions
        ]
        aggregate["notes"] = (
            "Equal-LAD common reference reconstructed from "
            + "; ".join(evidence)
        )
        aggregates.append(aggregate)
    common = pd.DataFrame(contributions + aggregates)
    common = common.loc[:, REGIONAL_COLUMNS + COMMON_EXTRA_COLUMNS]
    if len(common) != EXPECTED_COMMON_PRICE_ROWS:
        raise ValueError(
            f"common reference has {len(common)} rows, expected "
            f"{EXPECTED_COMMON_PRICE_ROWS}"
        )
    return common


def _validate_common_reference(
    common_reference: pd.DataFrame,
    regional_spine: pd.DataFrame,
) -> None:
    name = "common reference"
    if tuple(common_reference.columns) != REGIONAL_COLUMNS + COMMON_EXTRA_COLUMNS:
        raise ValueError(f"{name} does not have the canonical schema")
    if len(common_reference) != EXPECTED_COMMON_PRICE_ROWS:
        raise ValueError(f"{name} does not have the canonical row count")
    if set(common_reference["row_role"]) != {
        "lad_contribution",
        "common_reference",
    }:
        raise ValueError(f"{name} has an unknown or missing row role")
    contributions = common_reference[
        common_reference["row_role"] == "lad_contribution"
    ].copy()
    aggregates = common_reference[
        common_reference["row_role"] == "common_reference"
    ].copy()
    if len(contributions) != 288 or len(aggregates) != 48:
        raise ValueError(f"{name} must contain exactly 288+48 rows")
    if not common_reference["fuel"].isin(("electricity", "gas")).all():
        raise ValueError(f"{name} may contain only regulated fuels")
    _require_positive_finite(
        common_reference,
        ("unit_rate_p_per_kwh_inc_vat", "standing_p_per_day_inc_vat"),
        name,
    )
    _require_positive_finite(
        contributions,
        ("weighted_unit_rate", "weighted_standing_charge"),
        name,
    )
    _require_false(common_reference, "parser_fallback_flag", name)
    _require_false(common_reference, "proxy_flag", name)
    expected_hybrid = common_reference["scenario_id"].eq("S4")
    hybrid_valid = pd.Series(
        [
            isinstance(value, (bool, np.bool_))
            and bool(value) == bool(expected)
            for value, expected in zip(
                common_reference["hybrid_source_flag"], expected_hybrid
            )
        ],
        index=common_reference.index,
    )
    if not hybrid_valid.all():
        raise ValueError(f"{name} has invalid boolean hybrid source flags")
    _require_provenance(common_reference, name)

    combo_columns = ["scenario_id", "payment_method", "fuel"]
    expected_combos = {
        (scenario_id, payment, fuel)
        for scenario_id in COMMON_SCENARIO_IDS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    if set(
        aggregates[combo_columns].itertuples(index=False, name=None)
    ) != expected_combos or aggregates.duplicated(combo_columns).any():
        raise ValueError(f"{name} aggregate keys are not exact")
    if set(
        contributions[combo_columns].itertuples(index=False, name=None)
    ) != expected_combos:
        raise ValueError(f"{name} contribution keys are not exact")
    if not contributions.groupby(combo_columns, dropna=False).size().eq(6).all():
        raise ValueError(f"{name} requires six LAD rows per exact key")

    expected_lads = set(COMMON_REFERENCE_REGIONS)
    for combo, group in contributions.groupby(combo_columns, sort=False):
        if (
            group["ladcd"].duplicated().any()
            or set(group["ladcd"]) != expected_lads
        ):
            raise ValueError(f"{name} key {combo} has invalid LAD codes")
        if not group["lad_weight"].map(
            lambda value: (
                math.isfinite(float(value)) and float(value) == 1 / 6
            )
        ).all():
            raise ValueError(f"{name} key {combo} has invalid LAD weights")
        for _, row in group.iterrows():
            expected_region = COMMON_REFERENCE_REGIONS[row["ladcd"]]
            if (
                row["contribution_region"] != expected_region
                or row["ofgem_region"] != expected_region
            ):
                raise ValueError(
                    f"{name} key {combo} has an invalid LAD-region mapping"
                )
            if (
                row["weighted_unit_rate"]
                != row["unit_rate_p_per_kwh_inc_vat"] / 6
                or row["weighted_standing_charge"]
                != row["standing_p_per_day_inc_vat"] / 6
            ):
                raise ValueError(
                    f"{name} key {combo} has invalid full-precision weights"
                )
        aggregate = aggregates[
            (aggregates["scenario_id"] == combo[0])
            & (aggregates["payment_method"] == combo[1])
            & (aggregates["fuel"] == combo[2])
        ].iloc[0]
        expected_unit = math.fsum(group["weighted_unit_rate"])
        expected_standing = math.fsum(group["weighted_standing_charge"])
        if (
            aggregate["unit_rate_p_per_kwh_inc_vat"] != expected_unit
            or aggregate["standing_p_per_day_inc_vat"] != expected_standing
        ):
            raise ValueError(
                f"{name} key {combo} does not equal the six weighted rows"
            )

    source = regional_spine[
        regional_spine["scenario_id"].isin(COMMON_SCENARIO_IDS)
        & regional_spine["fuel"].isin(("electricity", "gas"))
    ]
    source_columns = list(SCENARIO_PRICE_KEY) + [
        "unit_rate_p_per_kwh_inc_vat",
        "standing_p_per_day_inc_vat",
    ]
    source_check = contributions.merge(
        source[source_columns],
        on=list(SCENARIO_PRICE_KEY),
        how="left",
        validate="many_to_one",
        suffixes=("", "_regional"),
    )
    if not (
        source_check["unit_rate_p_per_kwh_inc_vat"]
        == source_check["unit_rate_p_per_kwh_inc_vat_regional"]
    ).all() or not (
        source_check["standing_p_per_day_inc_vat"]
        == source_check["standing_p_per_day_inc_vat_regional"]
    ).all():
        raise ValueError(f"{name} contributions do not match regional keys")


def build_scenario_registry() -> pd.DataFrame:
    """Return the locked scenario registry and downstream mixture metadata."""
    return pd.DataFrame(
        [
            {
                "scenario_id": scenario.scenario_id,
                "scenario_label": scenario.label,
                "scenario_role": scenario.role,
                "period_start": scenario.period_start,
                "period_end": scenario.period_end,
                "primary_stress_mixture_weight": float(
                    STRESS_MIXTURE_WEIGHTS.get(scenario.scenario_id, 0.0)
                ),
                "leave_s3_out_weight": float(
                    LEAVE_S3_OUT_MIXTURE_WEIGHTS.get(
                        scenario.scenario_id, 0.0
                    )
                ),
                "required_cost_share_status": "downstream_work_package_3",
            }
            for scenario in PRICE_SCENARIOS
        ]
    )


def _tag_gb_rows(
    rows: pd.DataFrame, *, documented_input_kind: str
) -> pd.DataFrame:
    tagged = rows.copy(deep=True)
    _require_columns(
        tagged,
        (
            "period_start",
            "period_end",
            *PRICE_KEY,
            "unit_rate_p_per_kwh_inc_vat",
            "standing_p_per_day_inc_vat",
        ),
        "official GB rows",
    )
    if not tagged["ofgem_region"].eq("GB average").all():
        raise ValueError("official GB rows must be explicit GB average rows")
    tagged["scenario_id"] = [
        _OFGEM_DATE_TO_ID.get((start, end))
        for start, end in zip(tagged["period_start"], tagged["period_end"])
    ]
    if tagged["scenario_id"].isna().any():
        raise ValueError("official GB rows contain an unknown period")
    keys = ["scenario_id", "payment_method", "fuel"]
    if tagged.duplicated(keys).any():
        raise ValueError("official GB keys must be unique; duplicate GB row")
    expected = {
        (scenario, payment, fuel)
        for scenario in OFGEM_SCENARIO_IDS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    if set(tagged[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("official GB rows do not have the exact key space")
    _require_positive_finite(
        tagged,
        ("unit_rate_p_per_kwh_inc_vat", "standing_p_per_day_inc_vat"),
        "official GB rows",
    )
    _require_provenance(
        tagged, "official GB rows", _GB_PROVENANCE_COLUMNS
    )
    tagged["documented_input_kind"] = documented_input_kind
    return tagged


def _decode_component_json(value: object, field: str) -> dict[str, object]:
    try:
        decoded = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"S4 {field} provenance is not valid JSON") from exc
    if not isinstance(decoded, dict) or set(decoded) != {"unit", "standing"}:
        raise ValueError(
            f"S4 {field} component provenance requires exact "
            "{unit, standing} keys"
        )
    return decoded


def build_price_source_reconciliation(
    ofgem_periods: Sequence[ParsedOfgemPeriod],
    epg_rows: pd.DataFrame,
    oil_rows: pd.DataFrame,
    regional_spine: pd.DataFrame,
    common_reference: pd.DataFrame,
    *,
    documented_gb_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build machine-readable checks without substituting a regional mean."""
    _validate_regional_spine(regional_spine)
    _validate_common_reference(common_reference, regional_spine)

    records: list[dict[str, object]] = []
    for scenario_id, group in regional_spine.groupby("scenario_id", sort=False):
        records.append(
            {
                "reconciliation_type": "regional_source_contract",
                "scenario_id": scenario_id,
                "expected_row_count": 84 if scenario_id not in OIL_SCENARIO_IDS else 1,
                "actual_row_count": len(group),
                "reconciles": (
                    len(group)
                    == (84 if scenario_id not in OIL_SCENARIO_IDS else 1)
                ),
                "notes": "Exact canonical source-key and provenance contract.",
            }
        )

    parsed_gb = pd.concat(
        [period.gb_average_rows.copy(deep=True) for period in ofgem_periods],
        ignore_index=True,
    )
    parsed_gb = _tag_gb_rows(
        parsed_gb, documented_input_kind="parsed_official_gb_rows"
    )
    gb_keys = ["scenario_id", "payment_method", "fuel"]
    if documented_gb_rows is None:
        for _, row in parsed_gb.iterrows():
            records.append(
                {
                    "reconciliation_type": "gb_average_comparison",
                    "scenario_id": row["scenario_id"],
                    "payment_method": row["payment_method"],
                    "fuel": row["fuel"],
                    "official_gb_unit_rate": row[
                        "unit_rate_p_per_kwh_inc_vat"
                    ],
                    "documented_gb_unit_rate": pd.NA,
                    "official_gb_standing_rate": row[
                        "standing_p_per_day_inc_vat"
                    ],
                    "documented_gb_standing_rate": pd.NA,
                    "documented_input_kind": (
                        "awaiting_independent_gb_evidence"
                    ),
                    "reconciliation_status": (
                        "pending_independent_evidence"
                    ),
                    "actual_row_count": 1,
                    "reconciles": pd.NA,
                    "notes": (
                        "Official GB key retained; independent documented "
                        "evidence is pending. No region mean."
                    ),
                }
            )
    else:
        documented = _tag_gb_rows(
            documented_gb_rows,
            documented_input_kind="explicit_official_gb_rows",
        )
        identity_check = parsed_gb[
            gb_keys + list(_GB_PROVENANCE_COLUMNS)
        ].merge(
            documented[gb_keys + list(_GB_PROVENANCE_COLUMNS)],
            on=gb_keys,
            how="inner",
            validate="one_to_one",
            suffixes=("_parsed", "_documented"),
        )
        identical_identity = pd.Series(True, index=identity_check.index)
        for column in _GB_PROVENANCE_COLUMNS:
            identical_identity &= identity_check[f"{column}_parsed"].eq(
                identity_check[f"{column}_documented"]
            )
        if identical_identity.any():
            raise ValueError(
                "documented GB evidence must have independent source "
                "provenance for every exact key"
            )
        gb_check = parsed_gb.merge(
            documented[
                gb_keys
                + [
                    "unit_rate_p_per_kwh_inc_vat",
                    "standing_p_per_day_inc_vat",
                ]
            ],
            on=gb_keys,
            how="inner",
            validate="one_to_one",
            suffixes=("_official", "_documented"),
        )
        for _, row in gb_check.iterrows():
            unit_ok = (
                row["unit_rate_p_per_kwh_inc_vat_official"]
                == row["unit_rate_p_per_kwh_inc_vat_documented"]
            )
            standing_ok = (
                row["standing_p_per_day_inc_vat_official"]
                == row["standing_p_per_day_inc_vat_documented"]
            )
            reconciles = bool(unit_ok and standing_ok)
            records.append(
                {
                    "reconciliation_type": "gb_average_comparison",
                    "scenario_id": row["scenario_id"],
                    "payment_method": row["payment_method"],
                    "fuel": row["fuel"],
                    "official_gb_unit_rate": row[
                        "unit_rate_p_per_kwh_inc_vat_official"
                    ],
                    "documented_gb_unit_rate": row[
                        "unit_rate_p_per_kwh_inc_vat_documented"
                    ],
                    "official_gb_standing_rate": row[
                        "standing_p_per_day_inc_vat_official"
                    ],
                    "documented_gb_standing_rate": row[
                        "standing_p_per_day_inc_vat_documented"
                    ],
                    "documented_input_kind": "explicit_official_gb_rows",
                    "reconciliation_status": (
                        "reconciled" if reconciles else "disagrees"
                    ),
                    "actual_row_count": 1,
                    "reconciles": reconciles,
                    "notes": (
                        "Independent official GB evidence comparison; "
                        "no region mean."
                    ),
                }
            )

    s4 = regional_spine.query("scenario_id == 'S4'").copy()
    s3 = regional_spine.query("scenario_id == 'S3'").copy()
    epg = epg_rows.copy(deep=True)
    _validate_epg_unit_provenance(epg, "S4 EPG hybrid reconciliation")
    epg_components = epg[
        list(PRICE_KEY)
        + [
            "unit_rate_p_per_kwh_inc_vat",
            "standing_p_per_day_inc_vat",
            "source_version",
            "unit_rate_source_file",
            "unit_rate_source_table",
            "unit_rate_source_url",
            "unit_rate_source_sha256",
            "standing_charge_source_file",
            "standing_charge_source_sheet",
            "standing_charge_source_url",
            "standing_charge_source_version",
            "standing_charge_sha256",
        ]
    ].rename(
        columns={
            "unit_rate_p_per_kwh_inc_vat": "epg_unit_rate",
            "standing_p_per_day_inc_vat": "epg_standing_rate",
            "source_version": "unit_rate_source_version",
        }
    )
    s3_components = s3[
        list(PRICE_KEY)
        + [
            "standing_p_per_day_inc_vat",
            "source_file",
            "source_sheet",
            "source_url",
            "source_version",
            "sha256",
        ]
    ].rename(
        columns={
            "standing_p_per_day_inc_vat": "s3_standing_rate",
            "source_file": "s3_source_file",
            "source_sheet": "s3_source_sheet",
            "source_url": "s3_source_url",
            "source_version": "s3_source_version",
            "sha256": "s3_sha256",
        }
    )
    s4_check = s4.merge(
        epg_components,
        on=list(PRICE_KEY),
        how="left",
        validate="one_to_one",
    ).merge(
        s3_components,
        on=list(PRICE_KEY),
        how="left",
        validate="one_to_one",
    )
    for _, row in s4_check.iterrows():
        standing_declarations = {
            "standing_charge_source_file": "s3_source_file",
            "standing_charge_source_sheet": "s3_source_sheet",
            "standing_charge_source_url": "s3_source_url",
            "standing_charge_source_version": "s3_source_version",
            "standing_charge_sha256": "s3_sha256",
        }
        for declared, explicit in standing_declarations.items():
            if _component_scalar(row[declared]) != _component_scalar(
                row[explicit]
            ):
                raise ValueError(
                    f"S4 {declared} does not match explicit S3 provenance"
                )
        expected_components = {
            "source_file": {
                "unit": row["unit_rate_source_file"],
                "standing": row["s3_source_file"],
            },
            "source_sheet": {
                "unit": row["unit_rate_source_table"],
                "standing": row["s3_source_sheet"],
            },
            "source_url": {
                "unit": row["unit_rate_source_url"],
                "standing": row["s3_source_url"],
            },
            "source_version": {
                "unit": _component_scalar(row["unit_rate_source_version"]),
                "standing": _component_scalar(row["s3_source_version"]),
            },
            "sha256": {
                "unit": row["unit_rate_source_sha256"],
                "standing": row["s3_sha256"],
            },
        }
        for field, expected in expected_components.items():
            if _decode_component_json(row[field], field) != expected:
                raise ValueError(
                    f"S4 {field} component provenance does not match "
                    "EPG unit and S3 standing evidence"
                )
        if (
            row["unit_rate_p_per_kwh_inc_vat"] != row["epg_unit_rate"]
            or row["standing_p_per_day_inc_vat"] != row["s3_standing_rate"]
            or row["epg_standing_rate"] != row["s3_standing_rate"]
        ):
            raise ValueError("S4 price components do not reconstruct exactly")
        records.append(
            {
                "reconciliation_type": "s4_hybrid_reconstruction",
                "scenario_id": "S4",
                "ofgem_region": row["ofgem_region"],
                "payment_method": row["payment_method"],
                "fuel": row["fuel"],
                "unit_rate_source_file": row["unit_rate_source_file"],
                "unit_rate_source_sheet": row["unit_rate_source_table"],
                "unit_rate_source_url": row["unit_rate_source_url"],
                "unit_rate_source_version": row[
                    "unit_rate_source_version"
                ],
                "unit_rate_source_sha256": row["unit_rate_source_sha256"],
                "standing_charge_source_file": row["s3_source_file"],
                "standing_charge_source_sheet": row["s3_source_sheet"],
                "standing_charge_source_url": row["s3_source_url"],
                "standing_charge_source_version": row["s3_source_version"],
                "standing_charge_source_sha256": row["s3_sha256"],
                "actual_row_count": 1,
                "reconciles": True,
                "notes": "EPG unit plus exact-key S3 standing reconstruction.",
            }
        )

    oil = oil_rows.copy(deep=True)
    _validate_oil_source_rows(oil)
    raw_oil = oil.set_index("scenario_id", verify_integrity=True)
    canonical_oil = regional_spine[
        regional_spine["scenario_id"].isin(OIL_SCENARIO_IDS)
    ].set_index("scenario_id", verify_integrity=True)
    oil_field_map = {
        "scenario_label": "scenario_label",
        "period_start": "period_start",
        "period_end": "period_end",
        "fuel": "fuel",
        "oil_p_per_litre_inc_vat": "oil_p_per_litre_inc_vat",
        "s5_peak_month": "oil_peak_month",
        "s5_peak_oil_p_per_litre_inc_vat": (
            "oil_peak_month_p_per_litre_inc_vat"
        ),
        "raw_vat_status": "raw_vat_status",
        "vat_multiplier": "vat_multiplier",
        "canonical_vat_status": "canonical_vat_status",
        "price_currency": "price_currency",
        "oil_price_unit": "oil_price_unit",
        "price_basis": "price_basis",
        "source_file": "source_file",
        "source_sheet": "source_sheet",
        "source_url": "source_url",
        "sha256": "sha256",
        "parser_fallback_flag": "parser_fallback_flag",
        "proxy_flag": "proxy_flag",
        "hybrid_source_flag": "hybrid_source_flag",
    }
    expected_month_counts = {"S0-oil": 6, "S5": 4}
    for scenario_id in OIL_SCENARIO_IDS:
        raw = raw_oil.loc[scenario_id]
        canonical = canonical_oil.loc[scenario_id]
        mismatches = [
            f"{raw_field}->{canonical_field}"
            for raw_field, canonical_field in oil_field_map.items()
            if not _scalar_equal(
                raw[raw_field], canonical[canonical_field]
            )
        ]
        expected_month_count = expected_month_counts[scenario_id]
        if int(raw["month_count"]) != expected_month_count:
            mismatches.append("month_count")
        if mismatches:
            raise ValueError(
                f"oil source/canonical mismatch for {scenario_id}: "
                f"{mismatches}"
            )
        records.append(
            {
                "reconciliation_type": "oil_window",
                "scenario_id": scenario_id,
                "fuel": "heating_oil",
                "month_count": raw["month_count"],
                "canonical_month_count": expected_month_count,
                "raw_oil_p_per_litre_inc_vat": raw[
                    "oil_p_per_litre_inc_vat"
                ],
                "oil_p_per_litre_inc_vat": canonical[
                    "oil_p_per_litre_inc_vat"
                ],
                "oil_peak_month": (
                    canonical["oil_peak_month"]
                    if pd.notna(canonical["oil_peak_month"])
                    else pd.NA
                ),
                "oil_peak_month_p_per_litre_inc_vat": canonical[
                    "oil_peak_month_p_per_litre_inc_vat"
                ],
                "source_file": canonical["source_file"],
                "source_sheet": canonical["source_sheet"],
                "source_url": canonical["source_url"],
                "source_version": canonical["source_version"],
                "sha256": canonical["sha256"],
                "actual_row_count": raw["month_count"],
                "reconciles": True,
                "notes": (
                    "Official DESNZ raw window exactly matches canonical "
                    "oil values and provenance."
                ),
            }
        )

    s6_parts = {}
    s6_columns = list(PRICE_KEY) + [
        "unit_rate_p_per_kwh_inc_vat",
        "standing_p_per_day_inc_vat",
        "source_version",
        "proxy_flag",
    ]
    for scenario_id in ("S6a", "S6b", "S6c"):
        part = regional_spine.query("scenario_id == @scenario_id")[
            s6_columns
        ].copy()
        suffix = scenario_id.casefold()
        part = part.rename(
            columns={
                column: f"{column}_{suffix}"
                for column in s6_columns
                if column not in PRICE_KEY
            }
        )
        s6_parts[scenario_id] = part
    s6 = s6_parts["S6a"].merge(
        s6_parts["S6b"],
        on=list(PRICE_KEY),
        how="inner",
        validate="one_to_one",
    ).merge(
        s6_parts["S6c"],
        on=list(PRICE_KEY),
        how="inner",
        validate="one_to_one",
    )
    for _, row in s6.iterrows():
        unit_q1_q2 = (
            row["unit_rate_p_per_kwh_inc_vat_s6b"]
            - row["unit_rate_p_per_kwh_inc_vat_s6a"]
        )
        standing_q1_q2 = (
            row["standing_p_per_day_inc_vat_s6b"]
            - row["standing_p_per_day_inc_vat_s6a"]
        )
        unit_q2_q3 = (
            row["unit_rate_p_per_kwh_inc_vat_s6c"]
            - row["unit_rate_p_per_kwh_inc_vat_s6b"]
        )
        standing_q2_q3 = (
            row["standing_p_per_day_inc_vat_s6c"]
            - row["standing_p_per_day_inc_vat_s6b"]
        )
        proxy_count = sum(
            bool(row[f"proxy_flag_{scenario_id.casefold()}"])
            for scenario_id in ("S6a", "S6b", "S6c")
        )
        records.append(
            {
                "reconciliation_type": "s6_decomposition",
                "ofgem_region": row["ofgem_region"],
                "payment_method": row["payment_method"],
                "fuel": row["fuel"],
                "unit_rate_change_q1_to_q2": unit_q1_q2,
                "standing_rate_change_q1_to_q2": standing_q1_q2,
                "annual_standing_change_gbp_per_year_q1_to_q2": (
                    standing_q1_q2 * 365.0 / 100.0
                ),
                "unit_rate_change_q2_to_q3": unit_q2_q3,
                "standing_rate_change_q2_to_q3": standing_q2_q3,
                "annual_standing_change_gbp_per_year_q2_to_q3": (
                    standing_q2_q3 * 365.0 / 100.0
                ),
                "required_cost_share_status": "downstream_work_package_3",
                "source_versions": (
                    f"S6a={row['source_version_s6a']};"
                    f"S6b={row['source_version_s6b']};"
                    f"S6c={row['source_version_s6c']}"
                ),
                "proxy_row_count": proxy_count,
                "actual_row_count": 3,
                "reconciles": proxy_count == 0,
                "notes": "Exact Q1-Q2 and Q2-Q3 tariff component changes.",
            }
        )

    aggregates = common_reference.query(
        "row_role == 'common_reference'"
    ).copy()
    contributions = common_reference.query(
        "row_role == 'lad_contribution'"
    ).copy()
    combo_columns = ["scenario_id", "payment_method", "fuel"]
    for _, aggregate in aggregates.iterrows():
        selected = contributions[
            (contributions["scenario_id"] == aggregate["scenario_id"])
            & (
                contributions["payment_method"]
                == aggregate["payment_method"]
            )
            & (contributions["fuel"] == aggregate["fuel"])
        ]
        expected_unit = math.fsum(selected["weighted_unit_rate"])
        expected_standing = math.fsum(
            selected["weighted_standing_charge"]
        )
        records.append(
            {
                "reconciliation_type": "six_lad_common_reconstruction",
                "scenario_id": aggregate["scenario_id"],
                "payment_method": aggregate["payment_method"],
                "fuel": aggregate["fuel"],
                "reconstructed_unit_rate": expected_unit,
                "reconstructed_standing_rate": expected_standing,
                "actual_row_count": len(selected),
                "reconciles": (
                    len(selected) == 6
                    and aggregate["unit_rate_p_per_kwh_inc_vat"]
                    == expected_unit
                    and aggregate["standing_p_per_day_inc_vat"]
                    == expected_standing
                ),
                "notes": "Six explicit LAD contributions at weight 1/6.",
            }
        )

    reconciliation = pd.DataFrame.from_records(records)
    if reconciliation["actual_row_count"].isna().any():
        raise ValueError("reconciliation rows require actual_row_count")
    non_gb = reconciliation[
        reconciliation["reconciliation_type"] != "gb_average_comparison"
    ]
    if not non_gb["reconciles"].eq(True).all():  # noqa: E712
        raise ValueError("one or more price-source reconciliations failed")
    return reconciliation
