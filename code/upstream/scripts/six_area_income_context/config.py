"""Locked configuration for Paper 1 Work Package 1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from epc_foundation.config import AREA_SPECS, SAMPLE_FLAG_FIELDS

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FOUNDATION_MASTER = (
    REPO_ROOT
    / "outputs"
    / "epc_data_foundation_v1"
    / "run_20260717_03"
    / "analytical"
    / "epc_property_master.parquet"
)
DEFAULT_MSOA_INCOME = REPO_ROOT / "data" / "datasetfinal.xlsx"
DEFAULT_IOD = (
    REPO_ROOT
    / "data"
    / "File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv"
)
DEFAULT_IOD_POPULATION = (
    REPO_ROOT / "data" / "File_6_IoD2025_Population_Denominators.xlsx"
)
DEFAULT_FUEL_POVERTY = (
    REPO_ROOT / "data" / "fuel-poverty-sub-regional-2026-2024-data-tables.xlsx"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "six_area_income_context_v1"

IOD_TAIL_THRESHOLD = 22_177.0
SIGMA_LOWER = 0.10
SIGMA_UPPER = 1.40
LOSS_TIE_TOLERANCE = 1e-12
EXACT_TAIL_TOLERANCE = 1e-6
BOUND_TOLERANCE = 1e-6
INDEPENDENT_LOSS_TOLERANCE = 1e-10
EXTREME_SIGMA_LOWER = 0.15
EXTREME_SIGMA_UPPER = 1.35
QUANTILE_PROBS = (0.10, 0.25, 0.50, 0.75, 0.90)
VALID_GEOGRAPHY_CODE_PATTERN = r"^E\d{8}$"

FORBIDDEN_OUTPUT_COLUMN_TOKENS = (
    "address",
    "postcode",
    "uprn",
    "certificate_number",
    "intervention",
    "de_risking",
    "derisking",
    "de-risking",
)
ALLOWED_UPRN_DERIVED_COLUMNS = (
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
    "strict_uprn_property_count",
    "valid10_strict_uprn_property_count",
)

PROPERTY_BRIDGE_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAG_FIELDS,
)


@dataclass(frozen=True)
class IncomeScenario:
    name: str
    source_column: str


INCOME_SCENARIOS = (
    IncomeScenario("msoa_mean", "msoa_income_mean"),
    IncomeScenario("msoa_upper", "msoa_income_upper"),
    IncomeScenario("msoa_lower", "msoa_income_lower"),
)


@dataclass(frozen=True)
class GeographyExpectations:
    property_rows: int
    lad_count: int
    lsoa_count: int
    msoa_count: int
    sample_counts: Mapping[str, int]
    lsoa_by_lad: Mapping[str, int]
    msoa_by_lad: Mapping[str, int]


CANONICAL_EXPECTATIONS = GeographyExpectations(
    property_rows=1_033_255,
    lad_count=6,
    lsoa_count=1_781,
    msoa_count=362,
    sample_counts={
        "sample_coverage": 1_033_255,
        "sample_valid10": 795_327,
        "sample_strict_uprn": 1_014_995,
        "sample_valid10_strict_uprn": 780_029,
    },
    lsoa_by_lad={
        "E06000023": 268,
        "E08000003": 295,
        "E08000012": 302,
        "E08000025": 659,
        "E08000029": 134,
        "E09000033": 123,
    },
    msoa_by_lad={
        "E06000023": 57,
        "E08000003": 59,
        "E08000012": 61,
        "E08000025": 132,
        "E08000029": 29,
        "E09000033": 24,
    },
)

EXPECTED_LAD_CODES = tuple(area.lad_code for area in AREA_SPECS)
