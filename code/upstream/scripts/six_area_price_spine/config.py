"""Locked configuration contracts for the six-area official price spine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]


def _freeze_mapping(values: Mapping[str, object]) -> Mapping[str, object]:
    """Return a recursively immutable mapping while retaining mapping-style reads."""
    return MappingProxyType(
        {
            key: _freeze_mapping(value) if isinstance(value, Mapping) else value
            for key, value in values.items()
        }
    )

PRICE_PACKAGE_VERSION = "1.0.0"
VAT_MULTIPLIER = 1.05
BOUNDARY_AMBIGUITY_METRES = 100.0
NUMERIC_ABS_TOLERANCE = 1e-8
NUMERIC_REL_TOLERANCE = 1e-10
EXPECTED_REGIONAL_PRICE_ROWS = 674
EXPECTED_COMMON_PRICE_ROWS = 336
EXPECTED_CONTEXT_ROWS = 38

DEFAULT_FOUNDATION_MASTER = (
    REPO_ROOT / "outputs" / "epc_data_foundation_v1" / "run_20260717_03"
    / "analytical" / "epc_property_master.parquet"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "six_area_price_spine_v1"
EXTERNAL_DATA_ROOT = REPO_ROOT / "data" / "external" / "six_area_price_spine"
SOURCE_CATALOG_PATH = REPO_ROOT / "materials" / "fuel_price_work" / "data" / "processed" / "six_area_price_source_catalog.csv"
GSP_CROSSWALK_PATH = REPO_ROOT / "materials" / "fuel_price_work" / "data" / "processed" / "gsp_ofgem_region_crosswalk.csv"
all_configured_input_paths = "\n".join(path.as_posix() for path in (DEFAULT_FOUNDATION_MASTER, EXTERNAL_DATA_ROOT, SOURCE_CATALOG_PATH, GSP_CROSSWALK_PATH))

OFGEM_REGIONS = (
    "Eastern", "East Midlands", "London", "N Wales and Mersey", "Midlands",
    "Northern", "North West", "Southern", "South East", "South Wales",
    "Southern Western", "Yorkshire", "Southern Scotland", "Northern Scotland",
)
PAYMENT_METHODS = ("Direct Debit", "Standard Credit", "Prepayment")
GSP_OFGEM_REGION_CROSSWALK = _freeze_mapping({
    "_A": "Eastern", "_B": "East Midlands", "_C": "London",
    "_D": "N Wales and Mersey", "_E": "Midlands", "_F": "Northern",
    "_G": "North West", "_H": "Southern", "_J": "South East",
    "_K": "South Wales", "_L": "Southern Western", "_M": "Yorkshire",
    "_N": "Southern Scotland", "_P": "Northern Scotland",
})
COMMON_REFERENCE_REGIONS = _freeze_mapping({
    "E06000023": "Southern Western", "E08000003": "North West",
    "E08000012": "N Wales and Mersey", "E08000025": "Midlands",
    "E08000029": "Midlands", "E09000033": "London",
})
COMMON_REFERENCE_LAD_WEIGHTS = _freeze_mapping(
    {lad_code: 1 / 6 for lad_code in COMMON_REFERENCE_REGIONS}
)


@dataclass(frozen=True)
class PriceScenario:
    scenario_id: str
    period_start: str
    period_end: str
    role: str
    label: str


@dataclass(frozen=True)
class CapPeriod:
    period_start: str
    period_end: str
    parser_family: str


@dataclass(frozen=True)
class CanonicalExpectations:
    property_rows: int
    lsoa_count: int
    msoa_count: int
    lad_count: int
    unique_postcodes: int


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    source_family: str
    source_role: str
    period_start: str
    period_end: str
    parser_family: str
    landing_url: str
    attachment_title_contract: str
    source_url: str
    local_relative_path: str
    expected_file_type: str
    raw_vat_status: str
    tracked_in_git: bool
    restricted_source: bool
    accepted_bytes: str = ""
    accepted_sha256: str = ""
    retrieved_at_utc: str = ""
    notes: str = ""


PRICE_SCENARIOS = (
    PriceScenario("S0", "2021-04-01", "2021-09-30", "core reference", "pre_crisis_retail_reference_2021_apr_sep"),
    PriceScenario("S1", "2021-10-01", "2022-03-31", "primary stress", "post_pandemic_gas_price_pass_through_2021_oct_2022_mar"),
    PriceScenario("S2", "2022-04-01", "2022-09-30", "primary stress", "first_major_energy_crisis_cap_2022_apr_sep"),
    PriceScenario("S3", "2022-10-01", "2022-12-31", "primary extreme stress", "unmitigated_underlying_cap_2022_oct_dec"),
    PriceScenario("S4", "2022-10-01", "2022-12-31", "historical tariff-price buffering", "epg_buffered_tariff_2022_oct_dec"),
    PriceScenario("S0-oil", "2021-04-01", "2021-09-30", "oil reference", "heating_oil_reference_2021_apr_sep"),
    PriceScenario("S5", "2022-03-01", "2022-06-30", "oil stress", "heating_oil_spike_2022_mar_jun"),
    PriceScenario("S6a", "2026-01-01", "2026-03-31", "contemporary sensitivity", "contemporary_tariff_reference_2026q1"),
    PriceScenario("S6b", "2026-04-01", "2026-06-30", "contemporary sensitivity", "policy_cost_adjusted_tariff_2026q2"),
    PriceScenario("S6c", "2026-07-01", "2026-09-30", "contemporary sensitivity", "renewed_wholesale_price_shock_2026q3"),
)
CAP_PERIODS = (
    CapPeriod("2021-04-01", "2021-09-30", "DTC model v1.8"), CapPeriod("2021-10-01", "2022-03-31", "DTC model v1.9"),
    CapPeriod("2022-04-01", "2022-09-30", "DTC model v1.10"), CapPeriod("2022-10-01", "2022-12-31", "DTC model v1.13"),
    CapPeriod("2023-01-01", "2023-03-31", "DTC model v1.14"), CapPeriod("2023-04-01", "2023-06-30", "DTC model v1.15"),
    CapPeriod("2023-07-01", "2023-09-30", "DTC model v1.18"), CapPeriod("2023-10-01", "2023-12-31", "DTC model v1.19"),
    CapPeriod("2024-01-01", "2024-03-31", "DTC model v1.20"), CapPeriod("2024-04-01", "2024-06-30", "final Annex 9 v1.1"),
    CapPeriod("2024-07-01", "2024-09-30", "final Annex 9 v1.2"), CapPeriod("2024-10-01", "2024-12-31", "final Annex 9 v1.3"),
    CapPeriod("2025-01-01", "2025-03-31", "final Annex 9 v1.4"), CapPeriod("2025-04-01", "2025-06-30", "final Annex 9 v1.5"),
    CapPeriod("2025-07-01", "2025-09-30", "final Annex 9 v1.6"), CapPeriod("2025-10-01", "2025-12-31", "final Annex 9 v1.7"),
    CapPeriod("2026-01-01", "2026-03-31", "final Annex 9 v1.8"), CapPeriod("2026-04-01", "2026-06-30", "final Annex 9 v1.9"),
    CapPeriod("2026-07-01", "2026-09-30", "final Annex 9 v1.10"),
)
STRESS_MIXTURE_WEIGHTS = _freeze_mapping({"S1": 1 / 3, "S2": 1 / 3, "S3": 1 / 3})
LEAVE_S3_OUT_MIXTURE_WEIGHTS = _freeze_mapping(
    {"S1": 1 / 2, "S2": 1 / 2, "S3": 0.0}
)
CANONICAL_EXPECTATIONS = CanonicalExpectations(1_033_255, 1_781, 362, 6, 60_279)

# Extraction guards only: official values are never altered by these bounds.
PRICE_PLAUSIBILITY_BOUNDS: Mapping[str, Mapping[str, tuple[float, float]]] = _freeze_mapping({
    "gas": {"unit_rate_p_per_kwh_inc_vat": (0.01, 200.0), "standing_p_per_day_inc_vat": (0.01, 1_000.0)},
    "electricity": {"unit_rate_p_per_kwh_inc_vat": (0.01, 200.0), "standing_p_per_day_inc_vat": (0.01, 1_000.0)},
    "heating_oil": {"oil_p_per_litre_inc_vat": (0.01, 500.0)},
})  # type: ignore[assignment]
SOURCE_CATALOG_COLUMNS = (
    "source_id", "source_family", "source_role", "period_start", "period_end", "parser_family", "landing_url", "attachment_title_contract", "source_url", "local_relative_path", "expected_file_type", "raw_vat_status", "tracked_in_git", "restricted_source", "accepted_bytes", "accepted_sha256", "retrieved_at_utc", "notes",
)
OFGEM_LANDING_URL = "https://www.ofgem.gov.uk/energy-regulation/domestic-and-non-domestic/energy-pricing-rules/energy-price-cap/energy-price-cap-default-tariff-levels"
OFGEM_ATTACHMENT_CONTRACTS = _freeze_mapping({
    "2021-04-01": (
        "DTC model v1.8",
        "https://www.ofgem.gov.uk/sites/default/files/docs/2021/02/default_tariff_cap_level_v1.8.xlsx",
    ),
    "2021-10-01": (
        "DTC model v1.9",
        "https://www.ofgem.gov.uk/sites/default/files/2021-08/Default_tariff_cap_level_v1.9.xlsx",
    ),
    "2022-04-01": (
        "DTC model v1.10",
        "https://www.ofgem.gov.uk/sites/default/files/2022-02/Default_tarif_cap_level_v1.10.xlsx",
    ),
    "2022-10-01": (
        "DTC model v1.13",
        "https://www.ofgem.gov.uk/sites/default/files/2022-08/Default_tariff_cap_level_v1.13.xlsx",
    ),
    "2023-01-01": (
        "DTC model v1.14",
        "https://www.ofgem.gov.uk/sites/default/files/2022-11/Default_tariff_cap_level_v1.14.xlsx",
    ),
    "2023-04-01": (
        "DTC model v1.15",
        "https://www.ofgem.gov.uk/sites/default/files/2023-02/Default_tariff_cap_level_v1.15.xlsx",
    ),
    "2023-07-01": (
        "DTC model v1.18",
        "https://www.ofgem.gov.uk/sites/default/files/2023-05/Default_tariff_cap_level_v1.18_0.xlsx",
    ),
    "2023-10-01": (
        "DTC model v1.19",
        "https://www.ofgem.gov.uk/sites/default/files/2023-08/Default_tariff_cap_level_v1.19.xlsx",
    ),
    "2024-01-01": (
        "DTC model",
        "https://www.ofgem.gov.uk/sites/default/files/2023-11/Default_tariff_cap_level_v1.20.xlsx",
    ),
    "2024-04-01": (
        "final Annex 9",
        "https://www.ofgem.gov.uk/sites/default/files/2024-03/Annex_9_-_Levelisation%20allowance%20methodology%20and%20levelised%20cap%20levels_v1.1.xlsx",
    ),
    "2024-07-01": (
        "final Annex 9",
        "https://www.ofgem.gov.uk/sites/default/files/2024-05/Annex%209%20-%20Levelisation%20allowance%20methodology%20and%20levelised%20cap%20levels%20v1.2.xlsx",
    ),
    "2024-10-01": (
        "final Annex 9",
        "https://www.ofgem.gov.uk/sites/default/files/2024-08/Annex_9_-_Levelisation_allowance_methodology_and_levelised_cap_levels_v1.3.xlsx",
    ),
    "2025-01-01": (
        "final Annex 9",
        "https://www.ofgem.gov.uk/sites/default/files/2024-11/Annex_9_-_Levelisation_allowance_methodology_and_levelised_cap_levels_v1.4.xlsx",
    ),
    "2025-04-01": (
        "final Annex 9",
        "https://www.ofgem.gov.uk/sites/default/files/2025-02/Annex-9-Levelisation-allowance-methodology-and-levelised-cap-levels-v1.5.xlsx",
    ),
    "2025-07-01": (
        "final Annex 9",
        "https://www.ofgem.gov.uk/sites/default/files/2025-05/Final%20levelised%20cap%20rates%20model%20%28Annex%209%29%201%20July%20to%2030%20September%202025_0.xlsx",
    ),
    "2025-10-01": (
        "final Annex 9",
        "https://www.ofgem.gov.uk/sites/default/files/2025-08/levelisation-allowance-methodology-and-levelised-cap-levels-annex-9.xlsx",
    ),
    "2026-01-01": (
        "final Annex 9 v1.8",
        "https://www.ofgem.gov.uk/sites/default/files/2025-11/Annex-9-Levelisation-allowance-methodology-and-levelised-cap-levels-v1.8.xlsx",
    ),
    "2026-04-01": (
        "final Annex 9 v1.9",
        "https://www.ofgem.gov.uk/sites/default/files/2026-02/Annex-9-Levelisation-allowance-methodology-and-levelised-cap-levels-v1.9.xlsx",
    ),
    "2026-07-01": (
        "final Annex 9 v1.10",
        "https://www.ofgem.gov.uk/sites/default/files/2026-05/Annex-9-Levelisation-allowance-methodology-and-levelised-cap-levels-v1.10-July-September-2026.xlsx",
    ),
})


def _ofgem_source_spec(period: CapPeriod) -> SourceSpec:
    attachment_title, source_url = OFGEM_ATTACHMENT_CONTRACTS[period.period_start]
    return SourceSpec(
        source_id=f"ofgem_cap_{period.period_start}", source_family="ofgem_cap",
        source_role="regional gas and electricity cap inputs and contextual timeline",
        period_start=period.period_start, period_end=period.period_end, parser_family=period.parser_family,
        landing_url=OFGEM_LANDING_URL, attachment_title_contract=attachment_title, source_url=source_url,
        local_relative_path=("materials/fuel_price_work/data/raw/ofgem/" f"ofgem_cap_{period.period_start}_{period.period_end}.xlsx"),
        expected_file_type="xlsx", raw_vat_status="source_documented", tracked_in_git=True, restricted_source=False,
        notes="Official attachment URL and accepted local identity locked after Task 10 review.",
    )


SOURCE_SPECS = tuple(_ofgem_source_spec(period) for period in CAP_PERIODS) + (
    SourceSpec("govuk_epg_2022_oct_dec", "govuk_epg", "S4 regional unit rates", "2022-10-01", "2022-12-31", "govuk_epg_html", "https://www.gov.uk/government/publications/energy-price-guarantee-regional-rates", "Energy Price Guarantee regional rates", "https://www.gov.uk/government/publications/energy-price-guarantee-regional-rates/energy-price-guarantee-regional-rates", "materials/fuel_price_work/data/raw/govuk/govuk_epg_regional_rates_2022-10_2022-12.html", "html", "ex_vat", True, False, notes="Official HTML snapshot; S3 Ofgem standing charges complete S4."),
    SourceSpec("desnz_heating_oil", "desnz_oil", "S0-oil and S5 heating-oil inputs", "2021-04-01", "2022-06-30", "desnz_petroleum_workbook", "https://www.gov.uk/government/statistical-data-sets/oil-and-petroleum-products-monthly-statistics", "DESNZ petroleum price table 4.1.1", "https://assets.publishing.service.gov.uk/media/6a4247e07ac6fd9c6a94aaed/table_411_413__8_.xlsx", "materials/fuel_price_work/data/raw/desnz/desnz_petroleum_prices_qep_4_1_1.xlsx", "xlsx", "source_documented", True, False, notes="Standard-grade burning oil for domestic heating."),
    SourceSpec("onspd_may_2026", "onspd", "postcode coordinates and 2021 geography", "", "", "onspd_archive", "https://www.arcgis.com/sharing/rest/content/items/6fff67d204fd4f339591ed667a6e3642", "May 2026 ONS Postcode Directory", "https://www.arcgis.com/sharing/rest/content/items/6fff67d204fd4f339591ed667a6e3642/data", "data/external/six_area_price_spine/raw/ons/onspd_may_2026.zip", "zip", "not_applicable", False, True, notes="Restricted local geography input."),
    SourceSpec("neso_dno_20240503", "neso_dno", "primary Ofgem-region overlay", "", "", "geojson_overlay", "https://www.neso.energy/data-portal/gis-boundaries-gb-dno-license-areas", "GB DNO Licence Areas 20240503 with GeoJson", "https://api.neso.energy/dataset/0e377f16-95e9-4c15-a1fc-49e06a39cfa0/resource/1c6a7dc0-1b6c-443a-bc67-5f7125649434/download/gb-dno-license-areas-20240503-as-geojson.geojson", "data/external/six_area_price_spine/raw/neso/gb_dno_license_areas_20240503.geojson", "geojson", "not_applicable", False, True, notes="Primary overlay in EPSG:27700."),
    SourceSpec("neso_gsp_20251204", "neso_gsp", "independent regional cross-check", "", "", "geojson_overlay", "https://www.neso.energy/data-portal/gis-boundaries-gb-grid-supply-points/gsp_regions_20251204", "GSP Regions 20251204", "https://api.neso.energy/dataset/2810092e-d4b2-472f-b955-d8bea01f9ec0/resource/c5647312-afab-4a58-8158-2f1efed1d7fc/download/gsp_regions_20251204.zip", "data/external/six_area_price_spine/raw/neso/gsp_regions_20251204.zip", "zip", "not_applicable", False, True, notes="Independent region cross-check."),
    SourceSpec("ons_lsoa_2021_bgc_v5", "ons_boundary", "six-area spatial QA", "", "", "arcgis_featureserver", "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BGC_V5/FeatureServer/0", "December 2021 LSOA BGC V5", "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BGC_V5/FeatureServer/0/query", "data/external/six_area_price_spine/filtered/lsoa_2021_six_area.geojson", "geojson", "not_applicable", False, True, notes="Query only the canonical 1,781 LSOA codes."),
    SourceSpec("ons_lad_2024_bgc", "ons_boundary", "six-LAD spatial QA", "", "", "arcgis_featureserver", "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Local_Authority_Districts_December_2024_Boundaries_UK_BGC/FeatureServer/0", "December 2024 UK LAD BGC", "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Local_Authority_Districts_December_2024_Boundaries_UK_BGC/FeatureServer/0/query", "data/external/six_area_price_spine/filtered/lad_2024_six_area.geojson", "geojson", "not_applicable", False, True, notes="Query only the six canonical LAD codes."),
)
PUBLICATION_FORBIDDEN_COLUMN_TOKENS = ("address", "postcode", "uprn", "certificate_number", "easting", "northing", "latitude", "longitude")
