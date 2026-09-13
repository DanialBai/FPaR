"""Immutable contracts for Work Package 5.

The module pins accepted upstream bytes and predeclares every central or
sensitivity choice before joint fuel-poverty/risk outcomes are built.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_VERSION = "2.0.0"

DESIGN_PATH = REPO_ROOT / "docs" / "superpowers" / "specs" / (
    "2026-09-04-six-area-mqd-income-risk-rebuild-design.md"
)
PLAN_PATH = REPO_ROOT / "docs" / "superpowers" / "plans" / (
    "2026-09-04-six-area-mqd-income-risk-rebuild.md"
)
DESIGN_SHA256 = "3dabe94c1b7ab21f47923780c6bb8568307489cd6d0659a3d408072ce17b5de4"
PLAN_SHA256 = "c4a2b192cce4b3749f575a87ae27f6e25573266788fbaf36b5b04400bb5f46dc"

DEFAULT_WP4_POINTER = (
    REPO_ROOT / "outputs" / "six_area_income_linked_risk_v2" / "canonical_run.json"
)
DEFAULT_WP4_RUN = (
    REPO_ROOT
    / "outputs"
    / "six_area_income_linked_risk_v2"
    / "run_20260904_01"
)
DEFAULT_WP1_RUN = (
    REPO_ROOT / "outputs" / "six_area_income_context_v2" / "run_20260904_02"
)
DEFAULT_EPC_RUN = (
    REPO_ROOT / "outputs" / "epc_data_foundation_v1" / "run_20260717_03"
)
DEFAULT_OFFICIAL_WORKBOOK = (
    REPO_ROOT / "data" / "fuel-poverty-sub-regional-2026-2024-data-tables.xlsx"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "six_area_hidden_fuel_price_exposure_v2"
DEFAULT_GEOMETRY_ROOT = REPO_ROOT / "data" / "spatial" / "ons_lsoa_2021_bgc_v5"
DEFAULT_GEOMETRY_FILE = DEFAULT_GEOMETRY_ROOT / "LSOA_2021_EW_BGC_V5.gpkg"
DEFAULT_GEOMETRY_RECEIPT = (
    REPO_ROOT
    / "materials"
    / "hidden_fuel_price_exposure_work"
    / "data"
    / "source_receipts"
    / "ons_lsoa_2021_bgc_v5.json"
)
GEOMETRY_SOURCE_ID = "ons_lsoa_2021_ew_bgc_v5"
GEOMETRY_SHA256 = "9f549e33f46bb880b3ada4b54a24874cabceef3d7113ac53b07a07341e51431b"
GEOMETRY_RECEIPT_SHA256 = (
    "5a99cb14409f40b1617f7e4d28f21df70857fe74d53cedac568f8f3a79fcdbdc"
)
GEOMETRY_LAYER = "LSOA_2021_EW_BGC_V5"
GEOMETRY_CRS = "EPSG:27700"

REGISTRY_ROOT = (
    REPO_ROOT / "materials" / "hidden_fuel_price_exposure_work" / "data" / "processed"
)
CONSTRUCT_REGISTRY = REGISTRY_ROOT / "construct_registry.csv"
SUPPORT_REGISTRY = REGISTRY_ROOT / "support_registry.csv"
THRESHOLD_REGISTRY = REGISTRY_ROOT / "threshold_registry.csv"
PROPERTY_TYPE_REGISTRY = REGISTRY_ROOT / "property_type_registry.csv"
BUILT_FORM_REGISTRY = REGISTRY_ROOT / "built_form_registry.csv"
TENURE_PROXY_REGISTRY = REGISTRY_ROOT / "tenure_proxy_registry.csv"
EPC_GROUP_REGISTRY = REGISTRY_ROOT / "epc_group_registry.csv"
CONSTRUCTION_AGE_REGISTRY = REGISTRY_ROOT / "construction_age_registry.csv"
FABRIC_REGISTRY = REGISTRY_ROOT / "fabric_registry.csv"
MECHANISM_REGISTRY = REGISTRY_ROOT / "mechanism_registry.csv"
SENSITIVITY_REGISTRY = REGISTRY_ROOT / "sensitivity_registry.csv"
OFFICIAL_STATISTICS_CAUTION = REGISTRY_ROOT / "official_statistics_caution.md"

LAD_CODES = (
    "E06000023",
    "E08000003",
    "E08000012",
    "E08000025",
    "E08000029",
    "E09000033",
)

PINNED_WP4_RUN_NAME = "run_20260904_01"
PINNED_INPUT_HASHES: Mapping[str, str] = {
    "wp4_run_manifest": "469af0535ce9e4d41be0a7408ffd9957911cfc54510d5d156166dbc6f81a0bc1",
    "wp4_lsoa_handoff": "11e9604457956eca52fa0a6fff3a317e4b6134ea9981e39642bf57e067555942",
    "wp4_eligibility": "12b606d89ae60e5c48153827c30cd784045f69464c76081894c69eede1023f6f",
    "wp4_core_risk": "5528526d5939136221ea18586f0d0e315aeb6556121cfbbde9bc5338894c1c0b",
    "wp4_scenario_burdens": "ac40ee47f1dfad1c63ec394cad38fd095ce748428b05de37dcabf714ef0fa170",
    "wp4_income_sensitivity": "59819e2517e4fc3a12d4d150111a3da095fd5f4b9200509d4ceacc71c3dbcce6",
    "wp4_payment_sensitivity": "c32923fde31b9050d74ffbaa249f514b33c75507596f698b19b3d859181ee64d",
    "wp4_price_geography": "7059947207fb094bb2e366a62d0868add4a53bab08e7f7e72c39bfe8adfcbe61",
    "wp4_method_diagnostics": "8d5cc87c273d5541527f3f7e8ab2432eaf9b7549d3c9e1cbb6901fb3e7d2a28b",
    "wp1_run_manifest": "6a456d14ad465ea428b2a86adabd2667097df3d99a6c1b79a8c67a105db178e0",
    "wp1_lsoa_context": "8cb2858b4a44543182548d06b78a82010d43741f2b63523f01a29344746b488d",
    "official_fuel_poverty_workbook": "3716dbf207cddffa400491de37b85b912f25a701ff0cc55efd93c54152aae30a",
    "epc_run_manifest": "674acb8450d995af1f61f0bcd2f878dcc5f35df24587070f5f11276363215f20",
    "epc_property_master": "a5fcb27110aad64622c1beff00a6ed6def320cdf3bb130cb2e80eadf1e7f8922",
}

SUPPORT_CLASSIFICATION_FLOOR = 0.50
HIGH_SUPPORT_FLOOR = 0.80
SUPPORT_SENSITIVITY_FLOORS = (0.80, 0.90)
HIGH_RISK_QUANTILE = 0.75
NOT_HIGH_FP_QUANTILE = 0.75
STRICT_LOW_FP_QUANTILE = 0.25
RISK_SENSITIVITY_QUANTILES = (0.70, 0.80)
NOT_HIGH_FP_SENSITIVITY_QUANTILES = (0.70, 0.80)
STRICT_LOW_FP_SENSITIVITY_QUANTILES = (0.20, 0.30)
QUANTILE_METHOD = "linear"
PUBLIC_CELL_MINIMUM = 30
MORAN_PERMUTATIONS = 999
RANDOM_SEED = 20260804
CV_FOLDS = 5
BOOTSTRAP_DRAWS = 1000
PROPERTY_BATCH_SIZE = 100_000
PARQUET_ROW_GROUP_SIZE = 100_000

BLOCK_NAMES = (
    "income_tail",
    "housing_need_fabric",
    "fuel_price_transmission",
    "tenure_limited_control_proxy",
)
COMPOSITION_REFERENCE_CATEGORIES = {
    "property_type": "house",
    "built_form": "terrace",
    "tenure_proxy": "owner_occupied",
    "epc_band": "D",
    "construction_age": "1967_1990",
    "wall_efficiency": "average",
    "roof_efficiency": "average",
    "window_efficiency": "average",
    "floor_efficiency": "average",
    "price_carrier": "mains_gas",
    "method": "rdsap_2012_inferred",
    "transition_flag": "False",
}
FORBIDDEN_RANK_FIELDS = (
    "fuel_poverty_rank",
    "fuel_poverty_percentile_rank",
    "divergence_rank",
    "top_fuel_poverty_lsoa",
    "bottom_fuel_poverty_lsoa",
)
FORBIDDEN_PUBLIC_COLUMN_TOKENS = (
    "address",
    "postcode",
    "uprn",
    "certificate",
    "source_row",
)
LEGACY_PATH_TOKENS = (
    "paper1_core_results_v1",
    "paper1_core_results_v2",
    "risk_metric_layer_lambda_free",
    "fuel_price_shock_scenarios_v2",
    "baseline_modelling_extract",
    "all_splits_income_scenarios",
)

CENTRAL_PATH = {
    "unit": "LSOA",
    "sample": "sample_coverage",
    "income_anchor": "msoa_mean",
    "price_geography": "actual_region",
    "payment_method": "Direct Debit",
    "risk_scenario_set": "equal_weight_S1_S2_S3",
    "risk_metric": "FPaR_P90",
    "lsoa_aggregation": "unweighted_property_mean",
    "official_year": "2024",
    "comparison_reference": "within_lad",
}


@dataclass(frozen=True)
class CanonicalExpectations:
    coverage_properties: int
    core_properties: int
    oil_properties: int
    partial_properties: int
    unsupported_properties: int
    lads: int
    lsoas: int
    msoas: int
    classifiable_lsoas: int
    high_support_lsoas: int
    bounded_support_lsoas: int
    not_assessable_lsoas: int


CANONICAL_EXPECTATIONS = CanonicalExpectations(
    coverage_properties=1_033_255,
    core_properties=962_869,
    oil_properties=723,
    partial_properties=10_255,
    unsupported_properties=59_408,
    lads=6,
    lsoas=1_781,
    msoas=362,
    classifiable_lsoas=1_754,
    high_support_lsoas=1_663,
    bounded_support_lsoas=91,
    not_assessable_lsoas=27,
)

WP4_HANDOFF_COLUMNS = (
    "lsoa21cd",
    "ladcd",
    "ladnm",
    "coverage_property_count",
    "core_risk_eligible_count",
    "oil_risk_eligible_count",
    "partial_diagnostic_available_count",
    "unsupported_or_unpriced_not_estimable_count",
    "baseline_or_income_ineligible_count",
    "coverage_mean_property_baseline_burden_P90",
    "baseline_burden_eligible_count",
    "core_mean_property_baseline_burden_P90",
    "mean_property_FPaR_P90_core_eligible",
    "median_property_FPaR_P90_core_eligible",
    "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
    "mean_property_threshold_crossing_risk_gt_10_core_eligible",
    "mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
    "mean_property_AGaR_P90_core_eligible",
    "core_metric_property_count",
    "P90_across_property_FPaR_P90_core_eligible",
    "core_eligible_share_of_coverage",
    "oil_eligible_share_of_coverage",
    "not_estimable_share_of_coverage",
    "structural_cost_basis",
    "risk_metric_cost_basis",
    "metric_interpretation",
    "method_scope",
)

WP1_LSOA_COLUMNS = (
    "lsoa21cd",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "msoa21cd",
    "coverage_property_count",
    "fuel_poverty_households",
    "fuel_poverty_households_in_fuel_poverty",
    "official_fuel_poverty_percent",
    "official_fuel_poverty_rate",
    "income_dist_msoa_mean_distribution_family",
    "income_dist_msoa_mean_distribution_representation",
    "income_dist_msoa_mean_component_count",
    "income_dist_msoa_mean_mean_income",
    "income_dist_msoa_mean_q10",
    "income_dist_msoa_mean_q50",
    "income_dist_msoa_mean_q90",
    "income_dist_msoa_mean_source_fit_mape_pct_weighted",
    "income_dist_msoa_mean_abis_income_coverage_pct_weighted",
    "income_dist_msoa_mean_variance_constraint_binding_any",
    "income_dist_msoa_mean_raw_mean_to_fitted_p50_ratio",
    "income_dist_msoa_mean_mapping_method",
    "income_dist_msoa_mean_change_indicator",
)

ELIGIBILITY_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
    "inferred_method_class",
    "sap_version_transition_uncertain",
    "sap_zero_cost_flag",
    "canonical_price_carrier",
    "baseline_eligible",
    "core_scenario_eligible",
    "oil_scenario_eligible",
    "partial_exposure_only",
    "partial_fact_available",
    "baseline_income_eligible",
    "risk_estimability_status",
    "risk_estimability_reason_codes",
    "downstream_hidden_exposure_status",
)

CORE_RISK_COLUMNS = (
    "property_id",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
    "inferred_method_class",
    "sap_version_transition_uncertain",
    "sap_zero_cost_flag",
    "canonical_price_carrier",
    "income_anchor",
    "income_distribution_family",
    "income_distribution_representation",
    "income_component_count",
    "income_mean",
    "income_q10",
    "income_q50",
    "income_common_scale_factor",
    "income_source_fit_mape_pct_weighted",
    "income_abis_income_coverage_pct_weighted",
    "income_variance_constraint_binding_any",
    "income_raw_mean_to_fitted_p50_ratio",
    "income_mapping_method",
    "income_change_indicator",
    *(f"income_component_{slot}_{field}" for slot in (1, 2) for field in ("weight", "a", "b_gbp", "p")),
    "price_geography",
    "payment_method",
    "risk_scenario_set",
    "baseline_burden_P90",
    "FPaR_P90",
    "threshold_crossing_risk_gt_10",
    "new_threshold_crossing_prob_gt_10",
    "AGaR_P90",
    "BurdenUpliftAtRisk_P90",
)

INCOME_SENSITIVITY_COLUMNS = CORE_RISK_COLUMNS
PAYMENT_SENSITIVITY_COLUMNS = CORE_RISK_COLUMNS
PRICE_GEOGRAPHY_COLUMNS = (
    "property_id",
    "ladcd",
    "lsoa21cd",
    "msoa21cd",
    "actual_minus_common_FPaR_P90",
    "actual_minus_common_BurdenUpliftAtRisk_P90",
    "actual_minus_common_AGaR_P90",
    "actual_minus_common_threshold_crossing_risk_gt_10",
    "actual_minus_common_new_threshold_crossing_prob_gt_10",
    "structural_cost_basis",
    "risk_metric_cost_basis",
    "metric_interpretation",
    "downstream_hidden_exposure_status",
)
METHOD_DIAGNOSTIC_COLUMNS = (
    "diagnostic_scope",
    "ladcd",
    "lsoa21cd",
    "inferred_method_class",
    "group_value",
    "property_count",
    "mean_property_FPaR_P90",
    "structural_cost_basis",
    "risk_metric_cost_basis",
    "metric_interpretation",
)

SCENARIO_BURDEN_COLUMNS = (
    "property_id",
    "ladcd",
    "lsoa21cd",
    "msoa21cd",
    "inferred_method_class",
    "canonical_price_carrier",
    "income_anchor",
    "price_geography",
    "payment_method",
    "scenario_id",
    "scenario_absolute_change",
    "scenario_burden_P90",
    "scenario_new_threshold_crossing_prob_gt_10",
    "scenario_AGaR_P90",
    "unit_electricity_burden_contribution",
    "unit_gas_burden_contribution",
    "unit_oil_burden_contribution",
    "standing_electricity_burden_contribution",
    "standing_gas_burden_contribution",
    "standing_total_burden_contribution",
    "zero_floor_burden_contribution",
    "total_uplift_burden_contribution",
)

EPC_PROJECTION_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
    "property_type_group",
    "built_form_group",
    "tenure_group",
    "current_energy_rating",
    "current_energy_efficiency",
    "energy_consumption_current",
    "total_floor_area",
    "construction_age_band",
    "walls_energy_eff",
    "roof_energy_eff",
    "windows_energy_eff",
    "floor_energy_eff",
)

LSOA_CORE_OUTPUT_COLUMNS = (
    "lsoa21cd",
    "msoa21cd",
    "ladcd",
    "ladnm",
    "official_fuel_poverty_rate_2024",
    "official_fuel_poverty_households_2024",
    "official_fuel_poor_households_2024",
    "coverage_property_count",
    "core_risk_eligible_count",
    "core_eligible_share_of_coverage",
    "hidden_exposure_assessability_status",
    "mean_property_FPaR_P90_core_eligible",
    "robust_risk_scale",
    "robust_official_visibility_scale",
    "robust_visibility_misalignment",
    "risk_P75_threshold",
    "official_FP_P25_threshold",
    "official_FP_P75_threshold",
    "risk_margin_P75",
    "not_high_fp_margin_P75",
    "strict_low_fp_margin_P25",
    "joint_not_high_margin",
    "joint_strict_margin",
    "high_future_risk",
    "not_high_official_fuel_poverty",
    "low_official_fuel_poverty",
    "hidden_fuel_price_exposure_broad",
    "hidden_fuel_price_exposure_strict",
    "threshold_stability_status",
    "high_baseline_component",
    "high_shock_uplift_component",
    "high_new_crossing_component",
    "metric_interpretation",
    "official_statistics_caution",
)

AGGREGATE_ARTIFACTS = (
    "lsoa_hidden_exposure_core",
    "msoa_hidden_exposure_sensitivity",
    "lsoa_mechanism_profile",
    "lsoa_housing_composition",
    "lsoa_support_composition_diagnostics",
    "lad_hidden_exposure_summary",
    "archetype_hidden_exposure_summary",
    "mechanism_association_results",
    "classification_sensitivity_summary",
    "spatial_autocorrelation_summary",
)

REGISTRY_CONTRACTS = (
    (CONSTRUCT_REGISTRY, ("construct_id", "definition", "role", "review_status"), "construct_id"),
    (SUPPORT_REGISTRY, ("support_id", "lower_bound_inclusive", "upper_bound_exclusive", "status", "review_status"), "support_id"),
    (THRESHOLD_REGISTRY, ("threshold_id", "variable", "quantile", "comparison", "central_or_sensitivity", "review_status"), "threshold_id"),
    (PROPERTY_TYPE_REGISTRY, ("source_value_normalized", "target_group", "interpretation", "review_status"), "source_value_normalized"),
    (BUILT_FORM_REGISTRY, ("source_value_normalized", "target_group", "interpretation", "review_status"), "source_value_normalized"),
    (TENURE_PROXY_REGISTRY, ("source_value_normalized", "target_group", "interpretation", "review_status"), "source_value_normalized"),
    (EPC_GROUP_REGISTRY, ("source_value_normalized", "target_group", "interpretation", "review_status"), "source_value_normalized"),
    (CONSTRUCTION_AGE_REGISTRY, ("source_value_normalized", "target_group", "interpretation", "review_status"), "source_value_normalized"),
    (FABRIC_REGISTRY, ("source_value_normalized", "target_group", "interpretation", "review_status"), "source_value_normalized"),
    (MECHANISM_REGISTRY, ("mechanism_id", "block_id", "measure_role", "interpretation", "review_status"), "mechanism_id"),
    (SENSITIVITY_REGISTRY, ("sensitivity_id", "family", "reference_value", "comparison_value", "cross_product_allowed", "review_status"), "sensitivity_id"),
)
