"""Production hard-QA gates for the six-area required-cost run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import (
    CORE_SCENARIO_IDS,
    COST_TOLERANCE_GBP,
    FORBIDDEN_PUBLIC_COLUMN_TOKENS,
    OIL_SCENARIO_IDS,
    PAYMENT_METHODS,
    PRICE_GEOGRAPHIES,
    SAMPLE_FLAGS,
    WEIGHT_TOLERANCE,
)


@dataclass(frozen=True)
class QACheck:
    check_id: str
    status: str
    actual: str
    expected: str
    message: str
    tolerance: str = ""


@dataclass(frozen=True)
class QAExpectations:
    property_rows: int
    lad_count: int
    lsoa_count: int
    msoa_count: int
    sample_counts: Mapping[str, int]
    method_counts: Mapping[str, int]
    transition_uncertain: int
    score_100: int


def _check(
    check_id: str,
    passed: bool,
    actual: object,
    expected: object,
    message: str,
    tolerance: str = "",
    *,
    warn: bool = False,
) -> QACheck:
    status = "PASS" if passed else ("WARN" if warn else "FAIL")
    return QACheck(check_id, status, str(actual), str(expected), message, tolerance)


def checks_frame(checks: list[QACheck]) -> pd.DataFrame:
    return pd.DataFrame(
        [check.__dict__ for check in checks],
        columns=("check_id", "status", "actual", "expected", "message", "tolerance"),
    )


def qa_summary(checks: list[QACheck]) -> pd.DataFrame:
    counts = pd.Series([check.status for check in checks]).value_counts()
    return pd.DataFrame(
        {"status": ["PASS", "WARN", "FAIL"], "count": [int(counts.get(value, 0)) for value in ("PASS", "WARN", "FAIL")]}
    )


def _max_or_zero(values: pd.Series) -> float:
    return float(values.max()) if len(values) else 0.0


def _schema_privacy_violations(run_dir: Path) -> list[str]:
    exceptions = {"samplestrictuprn", "samplevalid10strictuprn"}
    violations = []
    for path in sorted((Path(run_dir) / "analytical").glob("*.parquet")):
        for field in pq.ParquetFile(path).schema_arrow:
            name = "".join(character for character in field.name.casefold() if character.isalnum())
            if name in exceptions:
                continue
            if any("".join(character for character in token.casefold() if character.isalnum()) in name for token in FORBIDDEN_PUBLIC_COLUMN_TOKENS):
                violations.append(f"{path.name}:{field.name}")
    return violations


def _fact_scan(path: Path, *, core: bool) -> dict:
    columns = [
        "property_id",
        "scenario_id",
        "price_geography",
        "payment_method",
        "analysis_status",
        "structural_required_cost_index_s0",
        "delta_unit_electricity",
        "delta_unit_gas",
        "delta_unit_oil",
        "delta_unit_total",
        "delta_standing_electricity",
        "delta_standing_gas",
        "delta_standing_total",
        "scenario_cost_pre_floor",
        "delta_total_pre_floor",
        "zero_floor_adjustment",
        "scenario_structural_required_cost_index",
        "zero_floor_applied_flag",
        "lower_bound_valid_flag",
    ]
    counts: dict[tuple, int] = {}
    property_sets: dict[tuple, set[str]] = {}
    max_decomposition = 0.0
    max_unit = 0.0
    max_standing = 0.0
    max_s0 = 0.0
    max_delta_pre = 0.0
    min_cost = np.inf
    finite = True
    zero_floor = 0
    statuses = set()
    lower_bound_false = 0
    lower_bound_nonnull = 0
    lower_bound_mismatch = 0
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=500_000, columns=columns):
        frame = batch.to_pandas()
        statuses.update(frame["analysis_status"].dropna().astype(str).unique())
        numeric_columns = [
            column
            for column in columns
            if column.startswith("delta_")
            or column in {
                "structural_required_cost_index_s0",
                "scenario_cost_pre_floor",
                "zero_floor_adjustment",
                "scenario_structural_required_cost_index",
            }
        ]
        finite &= bool(np.isfinite(frame[numeric_columns].fillna(0).to_numpy()).all())
        unit_sum = frame[["delta_unit_electricity", "delta_unit_gas", "delta_unit_oil"]].fillna(0).sum(axis=1)
        standing_sum = frame[["delta_standing_electricity", "delta_standing_gas"]].fillna(0).sum(axis=1)
        decomposition = (
            frame["scenario_structural_required_cost_index"]
            - (
                frame["structural_required_cost_index_s0"]
                + frame["delta_unit_total"]
                + frame["delta_standing_total"]
                + frame["zero_floor_adjustment"]
            )
        ).abs()
        delta_pre_error = (
            frame["delta_total_pre_floor"]
            - (frame["delta_unit_total"] + frame["delta_standing_total"])
        ).abs()
        max_unit = max(max_unit, _max_or_zero((unit_sum - frame["delta_unit_total"]).abs()))
        max_standing = max(max_standing, _max_or_zero((standing_sum - frame["delta_standing_total"]).abs()))
        max_decomposition = max(max_decomposition, _max_or_zero(decomposition))
        max_delta_pre = max(max_delta_pre, _max_or_zero(delta_pre_error))
        s0 = frame["scenario_id"].isin(["S0", "S0-oil"])
        if s0.any():
            max_s0 = max(
                max_s0,
                _max_or_zero(
                    (
                        frame.loc[s0, "scenario_structural_required_cost_index"]
                        - frame.loc[s0, "structural_required_cost_index_s0"]
                    ).abs()
                ),
            )
        min_cost = min(min_cost, float(frame["scenario_structural_required_cost_index"].min()))
        zero_floor += int(frame["zero_floor_applied_flag"].sum())
        lower = frame["lower_bound_valid_flag"].astype("boolean")
        lower_bound_false += int(lower.eq(False).sum())
        lower_bound_nonnull += int(lower.notna().sum())
        partial = frame["analysis_status"].eq(
            "supported_service_only_partial_exposure"
        )
        if partial.any():
            expected_lower = (
                frame["delta_unit_electricity"].fillna(0).ge(-COST_TOLERANCE_GBP)
                & frame["delta_unit_gas"].fillna(0).ge(-COST_TOLERANCE_GBP)
                & frame["delta_unit_oil"].fillna(0).ge(-COST_TOLERANCE_GBP)
                & frame["delta_standing_electricity"].fillna(0).ge(-COST_TOLERANCE_GBP)
                & frame["delta_standing_gas"].fillna(0).ge(-COST_TOLERANCE_GBP)
            )
            lower_bound_mismatch += int(lower.loc[partial].isna().sum())
            comparable = partial & lower.notna()
            lower_bound_mismatch += int(
                (
                    lower.loc[comparable].to_numpy(dtype=bool)
                    != expected_lower.loc[comparable].to_numpy(dtype=bool)
                ).sum()
            )
        grouped = frame.groupby(["scenario_id", "price_geography", "payment_method"], dropna=False).size()
        for key, value in grouped.items():
            counts[tuple(key)] = counts.get(tuple(key), 0) + int(value)
        if core:
            selected = frame.loc[
                frame["scenario_id"].eq("S0")
                & frame["payment_method"].eq("Direct Debit")
            ]
            for geography, group in selected.groupby("price_geography"):
                property_sets.setdefault((str(geography),), set()).update(group["property_id"].astype(str))
    return {
        "row_count": parquet.metadata.num_rows,
        "counts": counts,
        "property_sets": property_sets,
        "max_decomposition": max_decomposition,
        "max_unit": max_unit,
        "max_standing": max_standing,
        "max_s0": max_s0,
        "max_delta_pre": max_delta_pre,
        "min_cost": min_cost,
        "finite": finite,
        "zero_floor": zero_floor,
        "statuses": statuses,
        "lower_bound_false": lower_bound_false,
        "lower_bound_nonnull": lower_bound_nonnull,
        "lower_bound_mismatch": lower_bound_mismatch,
    }


def run_hard_qa(run_dir: Path, expectations: QAExpectations) -> list[QACheck]:
    root = Path(run_dir)
    analytical = root / "analytical"
    baseline = pd.read_parquet(analytical / "property_required_cost_baseline.parquet")
    weights = pd.read_parquet(analytical / "property_service_fuel_weights.parquet")
    checks: list[QACheck] = []
    checks.append(_check("baseline_identity", len(baseline) == expectations.property_rows and baseline["property_id"].is_unique and baseline["property_id"].notna().all(), len(baseline), expectations.property_rows, "Baseline must contain every unique coverage property."))
    weight_identity = (
        len(weights) == expectations.property_rows
        and weights["property_id"].is_unique
        and weights["property_id"].notna().all()
        and set(weights["property_id"].astype(str)) == set(baseline["property_id"].astype(str))
    )
    checks.append(_check("service_property_identity", weight_identity, len(weights), expectations.property_rows, "Service weights must contain exactly the baseline property IDs."))
    checks.append(_check("geography_counts", (baseline["ladcd"].nunique(), baseline["lsoa21cd"].nunique(), baseline["msoa21cd"].nunique()) == (expectations.lad_count, expectations.lsoa_count, expectations.msoa_count), f"{baseline['ladcd'].nunique()}|{baseline['lsoa21cd'].nunique()}|{baseline['msoa21cd'].nunique()}", f"{expectations.lad_count}|{expectations.lsoa_count}|{expectations.msoa_count}", "All locked geographies must remain represented."))
    observed_samples = {flag: int(baseline[flag].sum()) for flag in SAMPLE_FLAGS}
    checks.append(_check("sample_counts", observed_samples == dict(expectations.sample_counts), observed_samples, dict(expectations.sample_counts), "Four sample denominators must be unchanged."))
    method_counts = baseline["inferred_method_class"].value_counts().to_dict()
    checks.append(_check("method_counts", method_counts == dict(expectations.method_counts), method_counts, dict(expectations.method_counts), "Method inference must reconcile to preflight."))
    transition = int(baseline["sap_version_transition_uncertain"].sum())
    checks.append(_check("transition_count", transition == expectations.transition_uncertain, transition, expectations.transition_uncertain, "Full SAP transition flag count is locked."))
    score = int(baseline["sap_zero_cost_flag"].sum())
    score_ok = score == expectations.score_100 and baseline.loc[baseline["sap_zero_cost_flag"], "structural_required_cost_index_s0"].eq(0).all()
    checks.append(_check("score_100", score_ok, score, expectations.score_100, "Score-100 rows must remain with zero baseline."))
    partition_counts = baseline["eligibility_partition"].value_counts().to_dict()
    checks.append(_check("eligibility_partition", sum(partition_counts.values()) == expectations.property_rows and set(partition_counts) <= {"baseline_ineligible", "core_eligible", "oil_eligible", "partial_only", "unsupported_only"}, partition_counts, expectations.property_rows, "Eligibility partitions must be disjoint and exhaustive."))
    flag_partition_ok = (
        baseline["core_scenario_eligible"].eq(baseline["eligibility_partition"].eq("core_eligible")).all()
        and baseline["oil_scenario_eligible"].eq(baseline["eligibility_partition"].eq("oil_eligible")).all()
        and baseline["partial_exposure_only"].eq(baseline["eligibility_partition"].eq("partial_only")).all()
        and not (baseline["core_scenario_eligible"] & baseline["oil_scenario_eligible"]).any()
        and baseline["downstream_hidden_exposure_status"].eq("not_evaluated_wp3").all()
    )
    checks.append(_check("eligibility_flag_identity", flag_partition_ok, flag_partition_ok, True, "Eligibility flags, partitions, and the WP3 hidden-exposure boundary must agree."))
    ineligible = ~baseline["eligibility_partition"].isin(["core_eligible", "oil_eligible"])
    checks.append(_check("reason_code_coverage", baseline.loc[ineligible, "eligibility_reason_codes"].fillna("").ne("").all(), int(baseline.loc[ineligible, "eligibility_reason_codes"].fillna("").eq("").sum()), 0, "Every noncanonical record needs deterministic reasons."))
    weight_total = weights[["weight_mains_gas", "weight_electricity", "weight_heating_oil", "weight_unsupported"]].sum(axis=1)
    valid_weight = weights["component_cost_total"].gt(0)
    max_weight_error = _max_or_zero((weight_total.loc[valid_weight] - 1).abs())
    checks.append(_check("service_weight_identity", max_weight_error <= WEIGHT_TOLERANCE, max_weight_error, f"<= {WEIGHT_TOLERANCE}", "All positive component totals retain a unit weight sum.", str(WEIGHT_TOLERANCE)))
    component_error = _max_or_zero(
        (
            weights[["heating_component_cost", "hot_water_component_cost", "lighting_component_cost"]].sum(axis=1)
            - weights["component_cost_total"]
        ).abs()
    )
    checks.append(_check("service_component_identity", component_error <= COST_TOLERANCE_GBP, component_error, f"<= {COST_TOLERANCE_GBP}", "Published component totals must reconcile exactly."))
    crosswalk = pd.read_csv(root / "qa" / "service_fuel_crosswalk.csv")
    checks.append(_check("service_crosswalk_review", len(crosswalk) == 68 and crosswalk["review_status"].eq("reviewed").all() and crosswalk["raw_hotwater_description"].is_unique, len(crosswalk), 68, "Every observed hot-water description needs one reviewed row."))

    core_path = analytical / "property_core_scenario_costs.parquet"
    oil_path = analytical / "property_oil_scenario_costs.parquet"
    partial_path = analytical / "property_partial_supported_service_costs.parquet"
    core_scan = _fact_scan(core_path, core=True)
    core_count = int(partition_counts.get("core_eligible", 0))
    checks.append(_check("core_scenario_completeness", core_scan["row_count"] == core_count * 48, core_scan["row_count"], core_count * 48, "Every core property requires exactly 48 facts."))
    expected_core_combos = {
        (scenario, geography, payment)
        for scenario in CORE_SCENARIO_IDS
        for geography in PRICE_GEOGRAPHIES
        for payment in PAYMENT_METHODS
    }
    combo_ok = (
        set(core_scan["counts"]) == expected_core_combos
        and all(value == core_count for value in core_scan["counts"].values())
    )
    checks.append(_check("core_combo_cardinality", combo_ok, len(core_scan["counts"]), 48, "Every scenario/geography/payment combination must have one row per core property."))
    actual_ids = core_scan["property_sets"].get(("actual_region",), set())
    common_ids = core_scan["property_sets"].get(("six_lad_common_reference",), set())
    checks.append(_check("actual_common_denominator", actual_ids == common_ids and len(actual_ids) == core_count, f"{len(actual_ids)}|{len(common_ids)}", core_count, "Actual and common S0 paths must use identical property IDs."))
    algebra_ok = core_scan["max_decomposition"] <= COST_TOLERANCE_GBP and core_scan["max_unit"] <= COST_TOLERANCE_GBP and core_scan["max_standing"] <= COST_TOLERANCE_GBP and core_scan["max_delta_pre"] <= COST_TOLERANCE_GBP
    checks.append(_check("cost_decomposition", algebra_ok, f"{core_scan['max_decomposition']}|{core_scan['max_unit']}|{core_scan['max_standing']}|{core_scan['max_delta_pre']}", f"<= {COST_TOLERANCE_GBP}", "Fuel, standing, and pre-floor contributions must reconcile."))
    checks.append(_check("s0_identity", core_scan["max_s0"] <= COST_TOLERANCE_GBP, core_scan["max_s0"], f"<= {COST_TOLERANCE_GBP}", "Every core S0 row must equal the structural baseline."))
    checks.append(_check("nonnegative_costs", core_scan["finite"] and core_scan["min_cost"] >= -COST_TOLERANCE_GBP, f"finite={core_scan['finite']}; min={core_scan['min_cost']}", "finite and non-negative", "Canonical scenario costs must be finite and non-negative."))
    checks.append(_check("core_status", core_scan["statuses"] == {"core_scenario_eligible"}, core_scan["statuses"], {"core_scenario_eligible"}, "Only core-eligible facts may enter the canonical panel."))
    checks.append(_check("core_lower_bound_scope", core_scan["lower_bound_nonnull"] == 0, core_scan["lower_bound_nonnull"], 0, "Canonical facts must not be labelled as partial lower bounds."))

    oil_scan = _fact_scan(oil_path, core=False)
    oil_count = int(partition_counts.get("oil_eligible", 0))
    expected_oil_combos = {
        (scenario, "national_oil", "not_applicable") for scenario in OIL_SCENARIO_IDS
    }
    oil_complete = (
        oil_scan["row_count"] == oil_count * 2
        and set(oil_scan["counts"]) == expected_oil_combos
        and all(value == oil_count for value in oil_scan["counts"].values())
    )
    checks.append(_check("oil_scenario_completeness", oil_complete, oil_scan["row_count"], oil_count * 2, "Every oil property requires exactly S0-oil and S5."))
    checks.append(_check("oil_s0_identity", oil_scan["max_s0"] <= COST_TOLERANCE_GBP, oil_scan["max_s0"], f"<= {COST_TOLERANCE_GBP}", "Every oil S0 row must equal the structural baseline."))
    oil_algebra_ok = (
        oil_scan["max_decomposition"] <= COST_TOLERANCE_GBP
        and oil_scan["max_unit"] <= COST_TOLERANCE_GBP
        and oil_scan["max_standing"] <= COST_TOLERANCE_GBP
        and oil_scan["max_delta_pre"] <= COST_TOLERANCE_GBP
        and oil_scan["finite"]
        and oil_scan["min_cost"] >= -COST_TOLERANCE_GBP
    )
    checks.append(_check("oil_cost_decomposition", oil_algebra_ok, f"{oil_scan['max_decomposition']}|{oil_scan['max_unit']}|{oil_scan['max_standing']}|{oil_scan['max_delta_pre']}|{oil_scan['min_cost']}", f"<= {COST_TOLERANCE_GBP}; nonnegative", "Oil facts must reconcile and remain non-negative."))
    checks.append(_check("oil_status", oil_scan["statuses"] == {"oil_scenario_eligible"} and oil_scan["lower_bound_nonnull"] == 0, f"{oil_scan['statuses']}|lower={oil_scan['lower_bound_nonnull']}", "oil_scenario_eligible|lower=0", "Only oil-eligible facts may enter the canonical oil panel."))

    partial_metadata = pq.ParquetFile(partial_path).metadata.num_rows
    partial_ids = set()
    partial_statuses = set()
    partial_scenarios = set()
    for batch in pq.ParquetFile(partial_path).iter_batches(batch_size=500_000, columns=["property_id", "analysis_status", "scenario_id"]):
        frame = batch.to_pandas()
        partial_ids.update(frame["property_id"].astype(str))
        partial_statuses.update(frame["analysis_status"].dropna().astype(str))
        partial_scenarios.update(frame["scenario_id"].dropna().astype(str))
    expected_partial_ids = set(baseline.loc[baseline["eligibility_partition"].eq("partial_only"), "property_id"].astype(str))
    checks.append(_check("eligibility_isolation", partial_ids <= expected_partial_ids and partial_statuses == {"supported_service_only_partial_exposure"}, f"rows={partial_metadata}; ids={len(partial_ids)}", f"ids subset of {len(expected_partial_ids)}", "Partial facts must remain physically isolated."))
    partial_scan = _fact_scan(partial_path, core=False)
    partial_algebra_ok = (
        partial_scan["max_decomposition"] <= COST_TOLERANCE_GBP
        and partial_scan["max_unit"] <= COST_TOLERANCE_GBP
        and partial_scan["max_standing"] <= COST_TOLERANCE_GBP
        and partial_scan["max_delta_pre"] <= COST_TOLERANCE_GBP
        and partial_scan["finite"]
        and partial_scan["min_cost"] >= -COST_TOLERANCE_GBP
        and partial_scan["lower_bound_nonnull"] == partial_scan["row_count"]
        and partial_scan["lower_bound_mismatch"] == 0
    )
    checks.append(_check("partial_lower_bound_validity", partial_algebra_ok, f"errors={partial_scan['max_decomposition']}|{partial_scan['max_unit']}|{partial_scan['max_standing']}|{partial_scan['max_delta_pre']}; labelled={partial_scan['lower_bound_nonnull']}; false={partial_scan['lower_bound_false']}; mismatch={partial_scan['lower_bound_mismatch']}", f"algebra <= tolerance; labelled={partial_scan['row_count']}; mismatch=0", "Every partial row must state correctly whether its supported-service response is a valid lower bound; false is legitimate for signed negative-delta scenarios."))
    checks.append(_check("scenario_applicability", "S5" not in set(key[0] for key in core_scan["counts"]) and partial_scenarios <= set(CORE_SCENARIO_IDS + OIL_SCENARIO_IDS), sorted(partial_scenarios), "locked scenario IDs", "Oil stress must never leak into the core panel."))
    violations = _schema_privacy_violations(root)
    checks.append(_check("public_privacy", not violations, violations, "none", "No direct identifier or downstream construct may appear in analytical schemas."))
    checks.append(_check("zero_floor_disclosure", True, core_scan["zero_floor"] + oil_scan["zero_floor"], "reported", "Zero-floor applications are retained as a bounded diagnostic."))
    partial_count = int(partition_counts.get("partial_only", 0)) + int(partition_counts.get("unsupported_only", 0))
    checks.append(_check("unsupported_coverage_warning", partial_count == 0, partial_count, 0, "Partial and unsupported exposure remains outside canonical risk eligibility.", warn=True))
    checks.append(_check("method_composition_warning", False, method_counts, "method-stratified sensitivity required", "Different SAP/RdSAP methods remain a construct sensitivity.", warn=True))
    checks.append(_check("transition_warning", transition == 0, transition, 0, "Full SAP transition-window inference remains a sensitivity.", warn=True))
    return checks
