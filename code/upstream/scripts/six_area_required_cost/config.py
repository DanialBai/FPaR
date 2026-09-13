"""Locked contracts for the six-area required-cost pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_COST_PACKAGE_VERSION = "1.0.0"

DEFAULT_FOUNDATION_RUN = (
    REPO_ROOT / "outputs" / "epc_data_foundation_v1" / "run_20260717_03"
)
DEFAULT_PRICE_RUN = (
    REPO_ROOT / "outputs" / "six_area_price_spine_v1" / "run_20260729_05"
)
DEFAULT_METHOD_REGISTRY = (
    REPO_ROOT
    / "materials"
    / "required_cost_work"
    / "data"
    / "processed"
    / "required_cost_method_registry.csv"
)
DEFAULT_SERVICE_CROSSWALK = (
    REPO_ROOT
    / "materials"
    / "required_cost_work"
    / "data"
    / "processed"
    / "epc_hot_water_service_fuel_crosswalk.csv"
)
DEFAULT_OUTPUT_ROOT = (
    REPO_ROOT / "outputs" / "six_area_required_cost_scenarios_v1"
)
DESIGN_PATH = (
    REPO_ROOT
    / "docs"
    / "superpowers"
    / "specs"
    / "2026-07-30-six-area-required-cost-scenario-repricing-design.md"
)
PLAN_PATH = (
    REPO_ROOT
    / "docs"
    / "superpowers"
    / "plans"
    / "2026-07-30-six-area-required-cost-scenario-repricing.md"
)

CORE_SCENARIO_IDS = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c")
OIL_SCENARIO_IDS = ("S0-oil", "S5")
PRICE_GEOGRAPHIES = ("actual_region", "six_lad_common_reference")
PAYMENT_METHODS = ("Direct Debit", "Standard Credit", "Prepayment")
OFGEM_REGIONS = (
    "Eastern",
    "East Midlands",
    "London",
    "N Wales and Mersey",
    "Midlands",
    "Northern",
    "North West",
    "Southern",
    "South East",
    "South Wales",
    "Southern Western",
    "Yorkshire",
    "Southern Scotland",
    "Northern Scotland",
)
SAMPLE_FLAGS = (
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
)
METHOD_CLASSES = (
    "rdsap_2012_inferred",
    "rdsap_10_inferred",
    "sap_2012_inferred",
    "sap_10_inferred",
)
ELIGIBILITY_PARTITIONS = (
    "baseline_ineligible",
    "core_eligible",
    "oil_eligible",
    "partial_only",
    "unsupported_only",
)

PROPERTY_BATCH_SIZE = 10_000
PARQUET_ROW_GROUP_SIZE = 100_000
WEIGHT_TOLERANCE = 1e-12
PRICE_TOLERANCE = 1e-10
COST_TOLERANCE_GBP = 1e-8

STRUCTURAL_COST_BASIS = "method_specific_sap_reference_gbp_per_year"
HIDDEN_EXPOSURE_STATUS = "not_evaluated_wp3"

METHOD_REGISTRY_COLUMNS = (
    "method_class",
    "report_type",
    "date_start_inclusive",
    "date_end_exclusive",
    "formula_family",
    "linear_rating_min",
    "linear_intercept",
    "linear_slope",
    "log_intercept",
    "log_denominator",
    "energy_cost_deflator",
    "source_url",
    "review_status",
    "notes",
)

SERVICE_CROSSWALK_COLUMNS = (
    "raw_hotwater_description",
    "mapping_action",
    "unconditional_service_carrier",
    "mapping_rationale",
    "review_status",
)

BASELINE_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAGS,
    "report_type",
    "effective_lodgement_date",
    "inferred_method_class",
    "sap_version_transition_uncertain",
    "published_eer_integer",
    "total_floor_area",
    "eer_formula_family",
    "eer_branch",
    "eer_break_value",
    "energy_cost_factor",
    "energy_cost_deflator",
    "structural_required_cost_index_s0",
    "structural_cost_basis",
    "sap_zero_cost_flag",
    "canonical_price_carrier",
    "baseline_eligible",
    "core_scenario_eligible",
    "oil_scenario_eligible",
    "partial_exposure_only",
    "eligibility_partition",
    "eligibility_reason_codes",
    "downstream_hidden_exposure_status",
)

SERVICE_WEIGHT_COLUMNS = (
    "property_id",
    "heating_component_cost",
    "hot_water_component_cost",
    "lighting_component_cost",
    "component_cost_total",
    "heating_service_carrier",
    "hot_water_service_carrier",
    "lighting_service_carrier",
    "weight_mains_gas",
    "weight_electricity",
    "weight_heating_oil",
    "weight_unsupported",
    "service_mapping_status",
    "service_mapping_reason_codes",
    "electricity_meter_exposure_flag",
    "gas_meter_exposure_flag",
    "secondary_heating_unallocated",
    "mechanical_ventilation_unallocated_flag",
    "onsite_generation_unallocated_flag",
    "offpeak_or_multirate_signal_flag",
    "other_regulated_service_unallocated_flag",
)

SCENARIO_FACT_COLUMNS = (
    "property_id",
    "ladcd",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAGS,
    "inferred_method_class",
    "canonical_price_carrier",
    "sap_zero_cost_flag",
    "scenario_family",
    "scenario_id",
    "scenario_role",
    "price_geography",
    "ofgem_region",
    "payment_method",
    "electricity_unit_ratio_vs_reference",
    "gas_unit_ratio_vs_reference",
    "oil_unit_ratio_vs_reference",
    "weight_electricity",
    "weight_mains_gas",
    "weight_heating_oil",
    "weight_unsupported",
    "delta_unit_electricity",
    "delta_unit_gas",
    "delta_unit_oil",
    "delta_unit_total",
    "delta_standing_electricity",
    "delta_standing_gas",
    "delta_standing_total",
    "structural_required_cost_index_s0",
    "scenario_cost_pre_floor",
    "delta_total_pre_floor",
    "zero_floor_adjustment",
    "zero_floor_applied_flag",
    "scenario_structural_required_cost_index",
    "scenario_absolute_change",
    "scenario_relative_change",
    "lower_bound_valid_flag",
    "analysis_status",
)

FORBIDDEN_PUBLIC_COLUMN_TOKENS = (
    "address",
    "postcode",
    "uprn",
    "certificate",
    "easting",
    "northing",
    "latitude",
    "longitude",
    "fuel_poverty",
    "fpar",
    "hidden_exposure_eligible",
)

LEGACY_PATH_TOKENS = (
    "all_splits_income_scenarios.xlsx",
    "baseline_modelling_extract",
    "fuel_price_shock_scenarios_v1",
    "fuel_price_shock_scenarios_v2",
    "risk_metric_layer_v1",
    "risk_metric_layer_lambda_free_v2",
    "paper1_core_results_v1",
    "paper1_core_results_v2",
)


@dataclass(frozen=True)
class CanonicalExpectations:
    property_rows: int
    lad_count: int
    lsoa_count: int
    msoa_count: int
    sample_counts: Mapping[str, int]
    method_counts: Mapping[str, int]
    transition_uncertain: int
    score_100: int


CANONICAL_EXPECTATIONS = CanonicalExpectations(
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
    method_counts={
        "rdsap_2012_inferred": 846_338,
        "rdsap_10_inferred": 92_097,
        "sap_2012_inferred": 67_977,
        "sap_10_inferred": 26_843,
    },
    transition_uncertain=7_271,
    score_100=23,
)

