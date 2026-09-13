"""Locked configuration for the six-area EPC certificate foundation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class AreaSpec:
    """One source download and its expected local-authority geography."""

    lad_code: str
    label: str
    folder_name: str


AREA_SPECS = (
    AreaSpec("E06000023", "Bristol, City of", "E06000023_Bristol"),
    AreaSpec("E08000003", "Manchester", "E08000003_Manchester"),
    AreaSpec("E08000012", "Liverpool", "E08000012_Liverpool"),
    AreaSpec("E08000025", "Birmingham", "E08000025_Birmingham"),
    AreaSpec("E08000029", "Solihull", "E08000029_Solihull"),
    AreaSpec("E09000033", "Westminster", "E09000033_Westminster"),
)

SNAPSHOT_DATE = date(2026, 6, 30)
EXPECTED_RAW_CERTIFICATE_ROWS = 1_349_920
EXPECTED_CERTIFICATE_COLUMN_COUNT = 93

CERTIFICATE_SOURCE_COLUMNS = (
    "certificate_number",
    "address1",
    "address2",
    "address3",
    "postcode",
    "posttown",
    "address",
    "constituency",
    "constituency_label",
    "local_authority",
    "local_authority_label",
    "built_form",
    "co2_emiss_curr_per_floor_area",
    "co2_emissions_current",
    "co2_emissions_potential",
    "construction_age_band",
    "current_energy_efficiency",
    "current_energy_rating",
    "energy_consumption_current",
    "energy_consumption_potential",
    "energy_tariff",
    "environment_impact_current",
    "environment_impact_potential",
    "extension_count",
    "fixed_lighting_outlets_count",
    "flat_storey_count",
    "flat_top_storey",
    "floor_description",
    "floor_energy_eff",
    "floor_height",
    "floor_level",
    "glazed_area",
    "glazed_type",
    "heat_loss_corridor",
    "heating_cost_current",
    "heating_cost_potential",
    "hot_water_cost_current",
    "hot_water_cost_potential",
    "hot_water_energy_eff",
    "hot_water_env_eff",
    "hotwater_description",
    "inspection_date",
    "lighting_cost_current",
    "lighting_cost_potential",
    "lighting_description",
    "lighting_energy_eff",
    "lighting_env_eff",
    "lodgement_date",
    "lodgement_datetime",
    "low_energy_lighting",
    "low_energy_fixed_lighting_outlets_count",
    "main_fuel",
    "mainheat_description",
    "mainheat_energy_eff",
    "mainheat_env_eff",
    "mainheatc_energy_eff",
    "mainheatc_env_eff",
    "mainheatcont_description",
    "main_heating_controls",
    "mains_gas_flag",
    "mechanical_ventilation",
    "multi_glaze_proportion",
    "number_habitable_rooms",
    "number_heated_rooms",
    "number_open_fireplaces",
    "photo_supply",
    "potential_energy_efficiency",
    "potential_energy_rating",
    "property_type",
    "report_type",
    "roof_description",
    "roof_energy_eff",
    "roof_env_eff",
    "secondheat_description",
    "sheating_energy_eff",
    "sheating_env_eff",
    "solar_water_heating_flag",
    "tenure",
    "total_floor_area",
    "transaction_type",
    "unheated_corridor_length",
    "walls_description",
    "walls_energy_eff",
    "walls_env_eff",
    "wind_turbine_count",
    "windows_description",
    "windows_energy_eff",
    "windows_env_eff",
    "floor_env_eff",
    "region",
    "country",
    "uprn",
    "uprn_source",
)

COMPONENT_COST_FIELDS = (
    "heating_cost_current",
    "heating_cost_potential",
    "hot_water_cost_current",
    "hot_water_cost_potential",
    "lighting_cost_current",
    "lighting_cost_potential",
)
CURRENT_COST_FIELDS = (
    "heating_cost_current",
    "hot_water_cost_current",
    "lighting_cost_current",
)
POTENTIAL_COST_FIELDS = (
    "heating_cost_potential",
    "hot_water_cost_potential",
    "lighting_cost_potential",
)
EFFICIENCY_SCORE_FIELDS = (
    "current_energy_efficiency",
    "potential_energy_efficiency",
)
ENERGY_CONSUMPTION_FIELDS = (
    "energy_consumption_current",
    "energy_consumption_potential",
)

NUMERIC_FIELDS = tuple(
    dict.fromkeys(
        COMPONENT_COST_FIELDS
        + EFFICIENCY_SCORE_FIELDS
        + ENERGY_CONSUMPTION_FIELDS
        + ("total_floor_area",)
    )
)

MAX_COMPONENT_OR_TOTAL_COST_GBP = 10_000.0
MAX_FLOOR_AREA_M2 = 1_000.0
MAX_RETAINED_EFFICIENCY_SCORE = 100.0

REQUIRED_ANALYTICAL_FIELDS = (
    "property_id",
    "certificate_number",
    "source_lad_code",
    "postcode_norm",
    "lsoa21cd",
    "msoa21cd",
    "ladcd",
    "effective_lodgement_date",
    "total_floor_area",
    "current_energy_efficiency",
    "current_energy_rating",
    "energy_consumption_current",
    "heating_cost_current",
    "hot_water_cost_current",
    "lighting_cost_current",
    "main_fuel",
    "property_type",
)

WESTMINSTER_LAD_CODE = "E09000033"
WESTMINSTER_EXPECTED_LSOA_COUNT = 123
WESTMINSTER_EXPECTED_MSOA_COUNT = 24
WESTMINSTER_EXTERNAL_LSOAS = frozenset(
    {"E01000586", "E01002885", "E01002886"}
)

SAMPLE_FLAG_FIELDS = (
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
)
