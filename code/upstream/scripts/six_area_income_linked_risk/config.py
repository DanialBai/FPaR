"""Immutable Work Package 4 contracts.

The constants in this module deliberately pin accepted upstream bytes and
prevent data-dependent changes to the central model or sensitivity matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]
RISK_PACKAGE_VERSION = "2.0.0"

DEFAULT_INCOME_RUN = (
    REPO_ROOT / "outputs" / "six_area_income_context_v2" / "run_20260904_02"
)
DEFAULT_REQUIRED_COST_RUN = (
    REPO_ROOT
    / "outputs"
    / "six_area_required_cost_scenarios_v1"
    / "run_20260803_02"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "six_area_income_linked_risk_v2"
DESIGN_PATH = (
    REPO_ROOT
    / "docs"
    / "superpowers"
    / "specs"
    / "2026-09-04-six-area-mqd-income-risk-rebuild-design.md"
)
PLAN_PATH = (
    REPO_ROOT
    / "docs"
    / "superpowers"
    / "plans"
    / "2026-09-04-six-area-mqd-income-risk-rebuild.md"
)
REGISTRY_ROOT = (
    REPO_ROOT / "materials" / "income_linked_risk_work" / "data" / "processed"
)
DEFAULT_METRIC_REGISTRY = REGISTRY_ROOT / "metric_registry.csv"
DEFAULT_SCENARIO_MIXTURE_REGISTRY = REGISTRY_ROOT / "scenario_mixture_registry.csv"
DEFAULT_INCOME_ANCHOR_REGISTRY = REGISTRY_ROOT / "income_anchor_registry.csv"
DEFAULT_ELIGIBILITY_REASON_REGISTRY = REGISTRY_ROOT / "eligibility_reason_registry.csv"

PINNED_INPUT_HASHES: Mapping[str, str] = {
    "wp1_run_manifest": "6a456d14ad465ea428b2a86adabd2667097df3d99a6c1b79a8c67a105db178e0",
    "wp1_property_bridge": "1b354f6ac3ff94c0b2921993ecad9361494b4e37f2459aaeb9cd4362f3f8a776",
    "wp1_lsoa_context": "8cb2858b4a44543182548d06b78a82010d43741f2b63523f01a29344746b488d",
    "wp3_run_manifest": "2e2c51694956d1123bef4c40a93aa7720f93e726f8901935f27a33fa4562650d",
    "wp3_baseline": "0418639d4e0b4dcfeb6f6516ac4f3f43de472a1ff75e9cdbedf8adb75db0af7c",
    "wp3_service_weights": "89d8cd6017607472c5733c8d9c434b5d3d163bb1185ba891a2bb99c1c88d71a0",
    "wp3_core_facts": "88a4c63825ad1dec354ff75021461ef338a03420006a1826e97db0168f37790f",
    "wp3_oil_facts": "c8a4021d9dddb45964f2ab6c26ef3cd4c5d4049355ec13403e616533371185e6",
    "wp3_partial_facts": "a548b20efd02c4cfa97f10b36e318c3296f05148aa570ea23487560b8c8a2f86",
}

CORE_SCENARIO_IDS = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c")
MIXTURE_SCENARIO_IDS = ("S1", "S2", "S3")
MIXTURE_WEIGHTS: Mapping[str, float] = {scenario: 1.0 / 3.0 for scenario in MIXTURE_SCENARIO_IDS}
OIL_SCENARIO_IDS = ("S0-oil", "S5")
PRICE_GEOGRAPHIES = ("actual_region", "six_lad_common_reference")
PAYMENT_METHODS = ("Direct Debit", "Standard Credit", "Prepayment")
INCOME_ANCHORS = ("msoa_mean", "msoa_upper", "msoa_lower")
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
RISK_ESTIMABILITY_STATUSES = (
    "core_risk_estimable",
    "oil_risk_estimable",
    "partial_diagnostic_available_not_in_risk",
    "unsupported_or_unpriced_not_estimable",
    "baseline_or_income_ineligible",
)

BURDEN_THRESHOLD = 0.10
RISK_QUANTILES = (0.90, 0.95)
DOMINANT_METHOD = "rdsap_2012_inferred"
DOMINANT_METHOD_MIN_LSOA_SUPPORT = 20
SUPPORT_BANDS = (0.50, 0.80, 0.90)
RANK_CORRELATION_WARN = 0.95
TOP_DECILE_OVERLAP_WARN = 0.80
LAD_SAMPLE_LOSS_WARN = 0.25
OIL_SPARSE_COUNT_WARN = 30

PROPERTY_BATCH_SIZE = 10_000
PARQUET_ROW_GROUP_SIZE = 100_000
MAX_BRACKET_EXPANSIONS = 200
MAX_BISECTION_ITERATIONS = 200
BISECTION_ABS_TOLERANCE = 1e-12
BISECTION_REL_TOLERANCE = 1e-10
BURDEN_REFERENCE_TOLERANCE = 1e-9
STRUCTURAL_REFERENCE_TOLERANCE = 1e-6
VALUE_TOLERANCE = 1e-10

STRUCTURAL_COST_BASIS = "method_specific_sap_reference_gbp_per_year"
RISK_METRIC_COST_BASIS = STRUCTURAL_COST_BASIS
METRIC_INTERPRETATION = "structural_required_cost_not_observed_bill"
HIDDEN_EXPOSURE_STATUS = "not_evaluated_wp4"
RISK_SCENARIO_SET = "equal_weight_S1_S2_S3"


@dataclass(frozen=True)
class CanonicalExpectations:
    coverage_properties: int
    core_properties: int
    oil_properties: int
    partial_fact_properties: int
    unsupported_no_fact_properties: int
    lad_count: int
    lsoa_count: int
    msoa_count: int
    sample_counts: Mapping[str, int]
    core_sample_counts: Mapping[str, int]
    transition_uncertain: int
    score_100: int

    @property
    def core_risk_rows(self) -> int:
        return self.core_properties * len(PRICE_GEOGRAPHIES)

    @property
    def core_scenario_rows(self) -> int:
        return self.core_properties * len(CORE_SCENARIO_IDS)


CANONICAL_EXPECTATIONS = CanonicalExpectations(
    coverage_properties=1_033_255,
    core_properties=962_869,
    oil_properties=723,
    partial_fact_properties=10_255,
    unsupported_no_fact_properties=59_408,
    lad_count=6,
    lsoa_count=1_781,
    msoa_count=362,
    sample_counts={
        "sample_coverage": 1_033_255,
        "sample_valid10": 795_327,
        "sample_strict_uprn": 1_014_995,
        "sample_valid10_strict_uprn": 780_029,
    },
    core_sample_counts={
        "sample_coverage": 962_869,
        "sample_valid10": 739_852,
        "sample_strict_uprn": 946_807,
        "sample_valid10_strict_uprn": 726_388,
    },
    transition_uncertain=7_271,
    score_100=23,
)

WP1_PROPERTY_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAGS,
)


def income_columns(anchor: str) -> tuple[str, ...]:
    if anchor not in INCOME_ANCHORS:
        raise ValueError(f"unknown income anchor: {anchor}")
    prefix = f"income_dist_{anchor}_"
    return (
        f"{prefix}distribution_family",
        f"{prefix}distribution_representation",
        f"{prefix}component_count",
        f"{prefix}mean_income",
        f"{prefix}common_scale_factor",
        f"{prefix}source_fit_mape_pct_weighted",
        f"{prefix}abis_income_coverage_pct_weighted",
        f"{prefix}variance_constraint_binding_any",
        f"{prefix}raw_mean_to_fitted_p50_ratio",
        f"{prefix}mapping_method",
        f"{prefix}change_indicator",
        f"{prefix}q10",
        f"{prefix}q20",
        f"{prefix}q25",
        f"{prefix}q30",
        f"{prefix}q40",
        f"{prefix}q50",
        f"{prefix}q60",
        f"{prefix}q70",
        f"{prefix}q75",
        f"{prefix}q80",
        f"{prefix}q90",
        *(f"{prefix}component_{slot}_{field}" for slot in (1, 2) for field in ("weight", "a", "b_gbp", "p")),
    )


WP1_LSOA_COLUMNS = (
    "lsoa21cd",
    "msoa21cd",
    "ladcd",
    "ladnm",
    *(column for anchor in INCOME_ANCHORS for column in income_columns(anchor)),
)

WP3_BASELINE_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAGS,
    "inferred_method_class",
    "sap_version_transition_uncertain",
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
)

WP3_FACT_COLUMNS = (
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
    "delta_unit_electricity",
    "delta_unit_gas",
    "delta_unit_oil",
    "delta_unit_total",
    "delta_standing_electricity",
    "delta_standing_gas",
    "delta_standing_total",
    "structural_required_cost_index_s0",
    "zero_floor_adjustment",
    "zero_floor_applied_flag",
    "scenario_structural_required_cost_index",
    "scenario_absolute_change",
    "analysis_status",
)

FORBIDDEN_INPUT_TOKENS = (
    "official_fuel_poverty",
    "fuel_poverty_households",
    "fuel_poverty_households_in_fuel_poverty",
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
    "official_fuel_poverty",
    "fuel_poverty_households",
    "divergence_rank",
    "fuel_poverty_percentile_rank",
    "hidden_exposure_rank",
    "hidden_exposure_class",
    "hidden_exposure_quadrant",
    "policy_priority",
    "intervention_effect",
    "de_risking_dividend",
    "total_AGaR",
)
LEGACY_PATH_TOKENS = (
    "all_splits_income_scenarios.xlsx",
    "baseline_modelling_extract",
    "fuel_price_shock_scenarios_v1",
    "fuel_price_shock_scenarios_v2",
    "risk_metric_layer_v1",
    "risk_metric_layer_lambda_free_v1",
    "risk_metric_layer_lambda_free_v2",
    "paper1_core_results_v1",
    "paper1_core_results_v2",
)

IDENTITY_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAGS,
)
METHOD_COLUMNS = (
    "inferred_method_class",
    "sap_version_transition_uncertain",
    "sap_zero_cost_flag",
    "canonical_price_carrier",
)
BASIS_COLUMNS = (
    "structural_cost_basis",
    "risk_metric_cost_basis",
    "metric_interpretation",
)
INCOME_OUTPUT_COLUMNS = (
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
)
BASELINE_METRIC_COLUMNS = (
    "baseline_burden_at_mean_income",
    "baseline_burden_P50",
    "baseline_burden_P90",
    "baseline_threshold_prob_gt_10",
)
CORE_METRIC_COLUMNS = (
    "FPaR_P90",
    "FPaR_P95",
    "threshold_crossing_risk_gt_10",
    "new_threshold_crossing_prob_gt_10",
    "AGaR_P90",
    "AGaR_P95",
    "BurdenUpliftAtRisk_P90",
)

ELIGIBILITY_COLUMNS = (
    *IDENTITY_COLUMNS,
    *METHOD_COLUMNS,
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
BASELINE_BURDEN_COLUMNS = (
    *IDENTITY_COLUMNS,
    *METHOD_COLUMNS,
    "structural_required_cost_index_s0",
    *BASIS_COLUMNS,
    *INCOME_OUTPUT_COLUMNS,
    *BASELINE_METRIC_COLUMNS,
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
    *SAMPLE_FLAGS,
    *METHOD_COLUMNS,
    *BASIS_COLUMNS,
    *INCOME_OUTPUT_COLUMNS,
    "price_geography",
    "payment_method",
    "risk_scenario_set",
    "risk_scenario_count",
    *BASELINE_METRIC_COLUMNS,
    *CORE_METRIC_COLUMNS,
    "core_risk_status",
    "core_risk_reason_codes",
    "downstream_hidden_exposure_status",
)
SCENARIO_BURDEN_COLUMNS = (
    "property_id",
    "ladcd",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAGS,
    "inferred_method_class",
    "sap_version_transition_uncertain",
    "sap_zero_cost_flag",
    "canonical_price_carrier",
    *BASIS_COLUMNS,
    "income_anchor",
    "price_geography",
    "payment_method",
    "scenario_id",
    "scenario_role",
    "scenario_structural_required_cost_index",
    "scenario_absolute_change",
    "scenario_burden_at_mean_income",
    "scenario_burden_P50",
    "scenario_burden_P90",
    "scenario_threshold_prob_gt_10",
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
    "zero_floor_applied_flag",
    "downstream_hidden_exposure_status",
)
PRICE_GEOGRAPHY_COMPARISON_COLUMNS = (
    "property_id",
    "ladcd",
    "lsoa21cd",
    "msoa21cd",
    "actual_minus_common_FPaR_P90",
    "actual_minus_common_BurdenUpliftAtRisk_P90",
    "actual_minus_common_AGaR_P90",
    "actual_minus_common_threshold_crossing_risk_gt_10",
    "actual_minus_common_new_threshold_crossing_prob_gt_10",
    *BASIS_COLUMNS,
    "downstream_hidden_exposure_status",
)
OIL_RISK_COLUMNS = (
    "property_id",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAGS,
    *METHOD_COLUMNS,
    *BASIS_COLUMNS,
    *INCOME_OUTPUT_COLUMNS,
    "price_geography",
    "payment_method",
    "oil_baseline_burden_at_mean_income",
    "oil_baseline_burden_P50",
    "oil_baseline_burden_P90",
    "oil_baseline_threshold_prob_gt_10",
    "oil_S5_burden_at_mean_income",
    "oil_S5_burden_P50",
    "oil_S5_burden_P90",
    "oil_S5_threshold_prob_gt_10",
    "oil_S5_new_threshold_crossing_prob_gt_10",
    "oil_S5_AGaR_P90",
    "oil_S5_BurdenUpliftAtRisk_P90",
    "oil_risk_status",
    "oil_risk_reason_codes",
    "downstream_hidden_exposure_status",
)

PROPERTY_ARTIFACTS = (
    "property_risk_eligibility.parquet",
    "property_baseline_burden_metrics.parquet",
    "property_core_risk_metrics.parquet",
    "property_core_scenario_burdens.parquet",
    "property_income_sensitivity_metrics.parquet",
    "property_payment_path_sensitivity_metrics.parquet",
    "property_price_geography_comparison.parquet",
    "property_oil_risk_metrics.parquet",
)
PROPERTY_OUTPUT_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "property_risk_eligibility.parquet": ELIGIBILITY_COLUMNS,
    "property_baseline_burden_metrics.parquet": BASELINE_BURDEN_COLUMNS,
    "property_core_risk_metrics.parquet": CORE_RISK_COLUMNS,
    "property_core_scenario_burdens.parquet": SCENARIO_BURDEN_COLUMNS,
    "property_income_sensitivity_metrics.parquet": CORE_RISK_COLUMNS,
    "property_payment_path_sensitivity_metrics.parquet": CORE_RISK_COLUMNS,
    "property_price_geography_comparison.parquet": PRICE_GEOGRAPHY_COMPARISON_COLUMNS,
    "property_oil_risk_metrics.parquet": OIL_RISK_COLUMNS,
}
AGGREGATE_ARTIFACTS = (
    "lsoa_core_risk_handoff",
    "lsoa_oil_risk_handoff",
    "lad_risk_eligibility_summary",
    "risk_sensitivity_summary",
    "method_risk_diagnostics",
    "scenario_mechanism_summary",
)

METRIC_REGISTRY_COLUMNS = (
    "metric_id",
    "formula_id",
    "threshold",
    "quantile",
    "scenario_family",
    "income_anchor",
    "price_geography",
    "payment_method",
    "units",
    "cost_basis",
    "eligible_population",
    "interpretation",
    "review_status",
)
SCENARIO_MIXTURE_REGISTRY_COLUMNS = (
    "scenario_id",
    "weight",
    "role",
    "included_in_core_mixture",
    "review_status",
)
INCOME_ANCHOR_REGISTRY_COLUMNS = (
    "income_anchor",
    "role",
    "central",
    "source_prefix",
    "review_status",
)
ELIGIBILITY_REASON_REGISTRY_COLUMNS = (
    "reason_code",
    "status",
    "description",
    "review_status",
)
REGISTRY_CONTRACTS = (
    (DEFAULT_METRIC_REGISTRY, METRIC_REGISTRY_COLUMNS, "metric_id"),
    (
        DEFAULT_SCENARIO_MIXTURE_REGISTRY,
        SCENARIO_MIXTURE_REGISTRY_COLUMNS,
        "scenario_id",
    ),
    (DEFAULT_INCOME_ANCHOR_REGISTRY, INCOME_ANCHOR_REGISTRY_COLUMNS, "income_anchor"),
    (
        DEFAULT_ELIGIBILITY_REASON_REGISTRY,
        ELIGIBILITY_REASON_REGISTRY_COLUMNS,
        "reason_code",
    ),
)
