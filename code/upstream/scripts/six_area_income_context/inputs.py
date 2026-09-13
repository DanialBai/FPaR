"""Official context-source readers for the six-area income layer."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Union

import numpy as np
import pandas as pd

from .config import VALID_GEOGRAPHY_CODE_PATTERN

_POUND_SIGN = "\N{POUND SIGN}"


def _require_columns(
    frame: pd.DataFrame,
    mapping: Mapping[str, str],
    label: str,
) -> pd.DataFrame:
    missing = [column for column in mapping if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")
    return frame.loc[:, list(mapping)].rename(columns=mapping).copy()


def _finalise_keyed(
    frame: pd.DataFrame,
    *,
    key: str,
    label: str,
) -> pd.DataFrame:
    frame[key] = frame[key].astype("string").str.strip()
    frame = frame.loc[
        frame[key].str.fullmatch(
            VALID_GEOGRAPHY_CODE_PATTERN,
            na=False,
        )
    ].copy()
    if frame.empty:
        raise ValueError(f"{label} has no valid English geography rows")
    duplicates = frame.loc[frame[key].duplicated(keep=False), key].unique()
    if len(duplicates):
        raise ValueError(
            f"{label} has duplicate {key} values: {duplicates[:5].tolist()}"
        )
    return frame.reset_index(drop=True)


def _coerce_numeric(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    label: str,
) -> pd.DataFrame:
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    numeric = frame.loc[:, list(columns)]
    invalid = ~np.isfinite(numeric.to_numpy(dtype=float))
    if invalid.any():
        bad = pd.Series(invalid.sum(axis=0), index=columns)
        raise ValueError(
            f"{label} has non-numeric or non-finite required values:\n{bad}"
        )
    return frame


def _finalise_source_lad_code(
    frame: pd.DataFrame,
    *,
    column: str,
    label: str,
) -> pd.DataFrame:
    frame[column] = frame[column].astype("string").str.strip()
    valid = frame[column].str.fullmatch(
        VALID_GEOGRAPHY_CODE_PATTERN,
        na=False,
    )
    if not valid.all():
        raise ValueError(f"{label} has invalid {column} values")
    return frame


def _integer_violations(series: pd.Series) -> int:
    values = series.to_numpy(dtype=float)
    return int((~np.isfinite(values) | (values != np.floor(values))).sum())


def _positive_integer_violations(series: pd.Series) -> int:
    values = series.to_numpy(dtype=float)
    return int(
        (
            ~np.isfinite(values)
            | (values <= 0)
            | (values != np.floor(values))
        ).sum()
    )


def _bounded_integer_violations(
    series: pd.Series,
    *,
    lower: int,
    upper: int,
) -> int:
    values = series.to_numpy(dtype=float)
    return int(
        (
            ~np.isfinite(values)
            | (values < lower)
            | (values > upper)
            | (values != np.floor(values))
        ).sum()
    )


def iod_deprivation_semantic_violations(
    frame: pd.DataFrame,
) -> dict[str, int]:
    """Count IoD scale violations without mutating the supplied frame."""
    imd_score = frame["imd_score"].to_numpy(dtype=float)
    return {
        "imd_score_nonfinite_or_negative": int(
            (~np.isfinite(imd_score) | (imd_score < 0)).sum()
        ),
        "imd_rank_not_positive_integer": _positive_integer_violations(
            frame["imd_rank"]
        ),
        "iod_income_rank_not_positive_integer": _positive_integer_violations(
            frame["iod_income_rank"]
        ),
        "imd_decile_outside_integer_1_10": _bounded_integer_violations(
            frame["imd_decile"],
            lower=1,
            upper=10,
        ),
        "iod_income_decile_outside_integer_1_10": _bounded_integer_violations(
            frame["iod_income_decile"],
            lower=1,
            upper=10,
        ),
        "iod_total_population_file7_not_positive_integer": (
            _positive_integer_violations(
                frame["iod_total_population_file7"]
            )
        ),
    }


def iod_population_semantic_violations(
    frame: pd.DataFrame,
) -> dict[str, int]:
    """Count IoD population scale and age-relationship violations."""
    columns = (
        "iod_total_population",
        "iod_dependent_children",
        "iod_population_16_59",
        "iod_older_population",
        "iod_working_age_population",
    )
    violations = {
        f"{column}_not_integer": _integer_violations(frame[column])
        for column in columns
    }
    violations.update(
        {
            "iod_total_population_not_positive": int(
                (frame["iod_total_population"] <= 0).sum()
            ),
            "iod_population_components_negative": int(
                (
                    frame[
                        [
                            "iod_dependent_children",
                            "iod_population_16_59",
                            "iod_older_population",
                            "iod_working_age_population",
                        ]
                    ]
                    < 0
                )
                .any(axis=1)
                .sum()
            ),
            "iod_age_bands_do_not_sum_to_total": int(
                (
                    frame["iod_dependent_children"]
                    + frame["iod_population_16_59"]
                    + frame["iod_older_population"]
                    != frame["iod_total_population"]
                ).sum()
            ),
            "iod_working_age_population_exceeds_total": int(
                (
                    frame["iod_working_age_population"]
                    > frame["iod_total_population"]
                ).sum()
            ),
        }
    )
    return violations


def load_msoa_income(path: Union[Path, str]) -> pd.DataFrame:
    raw = pd.read_excel(
        path,
        sheet_name="Net income after housing costs",
        header=3,
        dtype={"MSOA code": "string"},
    )
    frame = _require_columns(
        raw,
        {
            "MSOA code": "msoa21cd",
            "MSOA name": "msoa21nm",
            "Local authority code": "income_source_ladcd",
            "Local authority name": "income_source_ladnm",
            "Region code": "income_region_code",
            "Region name": "income_region_name",
            f"Disposable (net) annual income after housing costs ({_POUND_SIGN})": (
                "msoa_income_mean"
            ),
            f"Upper confidence limit ({_POUND_SIGN})": "msoa_income_upper",
            f"Lower confidence limit ({_POUND_SIGN})": "msoa_income_lower",
        },
        "MSOA income",
    )
    frame = _finalise_keyed(frame, key="msoa21cd", label="MSOA income")
    frame = _finalise_source_lad_code(
        frame,
        column="income_source_ladcd",
        label="MSOA income",
    )
    frame = _coerce_numeric(
        frame,
        ("msoa_income_mean", "msoa_income_upper", "msoa_income_lower"),
        "MSOA income",
    )
    anchors = frame[
        ["msoa_income_mean", "msoa_income_upper", "msoa_income_lower"]
    ]
    if (anchors <= 0).any().any():
        raise ValueError("MSOA income anchors must be positive")
    if not (
        (frame["msoa_income_upper"] >= frame["msoa_income_mean"])
        & (frame["msoa_income_mean"] >= frame["msoa_income_lower"])
    ).all():
        raise ValueError("MSOA income anchors must satisfy upper >= mean >= lower")
    return frame


def load_iod_deprivation(path: Union[Path, str]) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype={"LSOA code (2021)": "string"})
    frame = _require_columns(
        raw,
        {
            "LSOA code (2021)": "lsoa21cd",
            "LSOA name (2021)": "lsoa21nm",
            "Local Authority District code (2024)": "iod_source_ladcd",
            "Local Authority District name (2024)": "iod_source_ladnm",
            "Index of Multiple Deprivation (IMD) Score": "imd_score",
            "Index of Multiple Deprivation (IMD) Rank (where 1 is most deprived)": (
                "imd_rank"
            ),
            "Index of Multiple Deprivation (IMD) Decile (where 1 is most deprived 10% of LSOAs)": (
                "imd_decile"
            ),
            "Income Score (rate)": "iod_income_score",
            "Income Rank (where 1 is most deprived)": "iod_income_rank",
            "Income Decile (where 1 is most deprived 10% of LSOAs)": (
                "iod_income_decile"
            ),
            "Total population: mid 2022": "iod_total_population_file7",
        },
        "IoD deprivation",
    )
    frame = _finalise_keyed(frame, key="lsoa21cd", label="IoD deprivation")
    frame = _finalise_source_lad_code(
        frame,
        column="iod_source_ladcd",
        label="IoD deprivation",
    )
    frame = _coerce_numeric(
        frame,
        (
            "imd_score",
            "imd_rank",
            "imd_decile",
            "iod_income_score",
            "iod_income_rank",
            "iod_income_decile",
            "iod_total_population_file7",
        ),
        "IoD deprivation",
    )
    if not ((frame["iod_income_score"] > 0) & (frame["iod_income_score"] < 1)).all():
        raise ValueError("IoD Income Score must be strictly between zero and one")
    violations = iod_deprivation_semantic_violations(frame)
    if any(violations.values()):
        raise ValueError(f"IoD deprivation has invalid field scales: {violations}")
    return frame


def load_iod_population(path: Union[Path, str]) -> pd.DataFrame:
    raw = pd.read_excel(
        path,
        sheet_name="ID 2025 Population Denominators",
        header=0,
        dtype={"LSOA code (2021)": "string"},
    )
    frame = _require_columns(
        raw,
        {
            "LSOA code (2021)": "lsoa21cd",
            "Total population: mid 2022": "iod_total_population",
            "Dependent Children aged 0-15: mid 2022": "iod_dependent_children",
            "Population aged 16-59: mid 2022": "iod_population_16_59",
            "Older population aged 60 and over: mid 2022": (
                "iod_older_population"
            ),
            "Working age population 18-66 (for use with Employment Deprivation Domain): mid 2022": (
                "iod_working_age_population"
            ),
        },
        "IoD population",
    )
    frame = _finalise_keyed(frame, key="lsoa21cd", label="IoD population")
    frame = _coerce_numeric(
        frame,
        (
            "iod_total_population",
            "iod_dependent_children",
            "iod_population_16_59",
            "iod_older_population",
            "iod_working_age_population",
        ),
        "IoD population",
    )
    violations = iod_population_semantic_violations(frame)
    if any(violations.values()):
        raise ValueError(
            f"IoD population has invalid counts or age relationships: {violations}"
        )
    return frame


def load_official_fuel_poverty(path: Union[Path, str]) -> pd.DataFrame:
    raw = pd.read_excel(
        path,
        sheet_name="Table 4",
        header=2,
        dtype={"LSOA Code": "string"},
    )
    frame = _require_columns(
        raw,
        {
            "LSOA Code": "lsoa21cd",
            "LSOA Name": "fuel_poverty_lsoa_name",
            "Local Authority Code": "fuel_poverty_source_ladcd",
            "Local Authority Name": "fuel_poverty_source_ladnm",
            "Region": "fuel_poverty_region",
            "Number of households": "fuel_poverty_households",
            "Number of households in fuel poverty": (
                "fuel_poverty_households_in_fuel_poverty"
            ),
            "Proportion of households fuel poor (%)": (
                "official_fuel_poverty_percent"
            ),
        },
        "official fuel poverty",
    )
    frame = _finalise_keyed(frame, key="lsoa21cd", label="official fuel poverty")
    frame = _finalise_source_lad_code(
        frame,
        column="fuel_poverty_source_ladcd",
        label="official fuel poverty",
    )
    frame = _coerce_numeric(
        frame,
        (
            "fuel_poverty_households",
            "fuel_poverty_households_in_fuel_poverty",
            "official_fuel_poverty_percent",
        ),
        "official fuel poverty",
    )
    frame["official_fuel_poverty_rate"] = (
        frame["official_fuel_poverty_percent"] / 100.0
    )
    if not frame["official_fuel_poverty_rate"].between(0, 1).all():
        raise ValueError("Official fuel-poverty rate must lie in [0, 1]")
    return frame
