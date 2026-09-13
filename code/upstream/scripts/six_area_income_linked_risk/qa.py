"""Production hard-QA and predeclared WP4 warning diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .artifacts import assert_public_schema
from .config import (
    AGGREGATE_ARTIFACTS,
    CANONICAL_EXPECTATIONS,
    CORE_SCENARIO_IDS,
    HIDDEN_EXPOSURE_STATUS,
    PARQUET_ROW_GROUP_SIZE,
    PROPERTY_OUTPUT_COLUMNS,
    RISK_SCENARIO_SET,
    SUPPORT_BANDS,
)


@dataclass(frozen=True)
class QACheck:
    check_id: str
    status: str
    actual: object
    expected: object
    message: str
    tolerance: object = ""


def _check(
    check_id: str,
    condition: bool,
    actual: object,
    expected: object,
    message: str,
    tolerance: object = "",
) -> QACheck:
    return QACheck(
        check_id,
        "PASS" if bool(condition) else "FAIL",
        actual,
        expected,
        message,
        tolerance,
    )


def _warning(check_id: str, count: int, message: str) -> QACheck:
    return QACheck(
        check_id,
        "WARN" if int(count) > 0 else "PASS",
        int(count),
        0,
        message,
        "diagnostic",
    )


def checks_frame(checks: Iterable[QACheck]) -> pd.DataFrame:
    return pd.DataFrame(
        [check.__dict__ for check in checks],
        columns=("check_id", "status", "actual", "expected", "message", "tolerance"),
    )


def qa_summary(checks: Iterable[QACheck]) -> pd.DataFrame:
    frame = checks_frame(checks)
    return pd.DataFrame(
        {
            "status": ("PASS", "WARN", "FAIL"),
            "count": tuple(int(frame["status"].eq(status).sum()) for status in ("PASS", "WARN", "FAIL")),
        }
    )


def _expected_rows(expectations) -> dict[str, int]:
    return {
        "property_risk_eligibility.parquet": int(expectations.coverage_properties),
        "property_baseline_burden_metrics.parquet": int(expectations.coverage_properties),
        "property_core_risk_metrics.parquet": int(expectations.core_properties) * 2,
        "property_core_scenario_burdens.parquet": int(expectations.core_properties) * 8,
        "property_income_sensitivity_metrics.parquet": int(expectations.core_properties) * 2,
        "property_payment_path_sensitivity_metrics.parquet": int(expectations.core_properties) * 2,
        "property_price_geography_comparison.parquet": int(expectations.core_properties),
        "property_oil_risk_metrics.parquet": int(expectations.oil_properties),
    }


def _scenario_scan(path: Path) -> dict[str, object]:
    parquet = pq.ParquetFile(path)
    columns = (
        "property_id",
        "scenario_id",
        "scenario_structural_required_cost_index",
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
    scenarios: set[str] = set()
    max_total_error = 0.0
    max_standing_error = 0.0
    bounds_ok = True
    hidden_ok = True
    zero_floor = 0
    nonpositive_uplift = 0
    order_ok = True
    group_ok = True
    last_property: str | None = None
    last_scenario: str | None = None
    group_count = 0
    for batch in parquet.iter_batches(
        batch_size=PARQUET_ROW_GROUP_SIZE, columns=list(columns), use_threads=False
    ):
        frame = batch.to_pandas()
        if frame.empty:
            continue
        scenarios.update(frame["scenario_id"].astype(str).unique())
        standing_error = np.abs(
            frame["standing_electricity_burden_contribution"].to_numpy(float)
            + frame["standing_gas_burden_contribution"].to_numpy(float)
            - frame["standing_total_burden_contribution"].to_numpy(float)
        )
        # Non-applicable core oil is published as null.  It is zero only for
        # the local additive-identity check and must remain null in the table.
        total_error = np.abs(
            frame["unit_electricity_burden_contribution"].fillna(0.0).to_numpy(float)
            + frame["unit_gas_burden_contribution"].fillna(0.0).to_numpy(float)
            + frame["unit_oil_burden_contribution"].fillna(0.0).to_numpy(float)
            + frame["standing_total_burden_contribution"].fillna(0.0).to_numpy(float)
            + frame["zero_floor_burden_contribution"].fillna(0.0).to_numpy(float)
            - frame["total_uplift_burden_contribution"].to_numpy(float)
        )
        max_standing_error = max(max_standing_error, float(standing_error.max(initial=0)))
        max_total_error = max(max_total_error, float(total_error.max(initial=0)))
        numeric = frame.loc[
            :,
            [
                "scenario_structural_required_cost_index",
                "scenario_burden_at_mean_income",
                "scenario_burden_P50",
                "scenario_burden_P90",
                "scenario_AGaR_P90",
            ],
        ].to_numpy(float)
        probabilities = frame.loc[
            :,
            [
                "scenario_threshold_prob_gt_10",
                "scenario_new_threshold_crossing_prob_gt_10",
            ],
        ].to_numpy(float)
        bounds_ok &= bool(
            np.isfinite(numeric).all()
            and (numeric >= 0).all()
            and np.isfinite(probabilities).all()
            and ((probabilities >= 0) & (probabilities <= 1)).all()
        )
        hidden_ok &= bool(
            frame["downstream_hidden_exposure_status"].eq(HIDDEN_EXPOSURE_STATUS).all()
        )
        zero_floor += int(frame["zero_floor_applied_flag"].fillna(False).sum())
        nonpositive_uplift += int(
            frame["total_uplift_burden_contribution"].le(0).sum()
        )
        for property_id, scenario_id in frame.loc[:, ["property_id", "scenario_id"]].astype(str).itertuples(index=False, name=None):
            if last_property is None:
                last_property, last_scenario, group_count = property_id, scenario_id, 1
                continue
            if property_id < last_property:
                order_ok = False
            if property_id == last_property:
                if scenario_id == last_scenario:
                    group_ok = False
                group_count += 1
            else:
                group_ok &= group_count == 8
                last_property, group_count = property_id, 1
            last_scenario = scenario_id
    if last_property is not None:
        group_ok &= group_count == 8
    return {
        "scenarios": scenarios,
        "max_total_error": max_total_error,
        "max_standing_error": max_standing_error,
        "bounds_ok": bounds_ok,
        "hidden_ok": hidden_ok,
        "zero_floor": zero_floor,
        "nonpositive_uplift": nonpositive_uplift,
        "order_ok": order_ok,
        "group_ok": group_ok,
    }


def run_hard_qa(run_dir: Path, expectations=CANONICAL_EXPECTATIONS) -> list[QACheck]:
    run_dir = Path(run_dir)
    analytical = run_dir / "analytical"
    checks: list[QACheck] = []
    expected_rows = _expected_rows(expectations)
    schemas_ok = True
    rows_ok = True
    row_groups_ok = True
    privacy_ok = True
    observed_rows = {}
    for name, columns in PROPERTY_OUTPUT_COLUMNS.items():
        path = analytical / name
        if not path.is_file():
            schemas_ok = rows_ok = row_groups_ok = privacy_ok = False
            observed_rows[name] = -1
            continue
        parquet = pq.ParquetFile(path)
        observed_rows[name] = parquet.metadata.num_rows
        rows_ok &= parquet.metadata.num_rows == expected_rows[name]
        schemas_ok &= tuple(parquet.schema_arrow.names) == tuple(columns)
        row_groups_ok &= all(
            parquet.metadata.row_group(index).num_rows <= PARQUET_ROW_GROUP_SIZE
            for index in range(parquet.metadata.num_row_groups)
        )
        try:
            assert_public_schema(pd.DataFrame(columns=parquet.schema_arrow.names), name)
        except ValueError:
            privacy_ok = False
    checks.extend(
        [
            _check("property_artifact_rows", rows_ok, observed_rows, expected_rows, "Every property artifact has its locked cardinality."),
            _check("property_artifact_schemas", schemas_ok, schemas_ok, True, "Every property artifact has its locked field order."),
            _check("parquet_row_group_bounds", row_groups_ok, row_groups_ok, True, "Every property row group is bounded."),
            _check("public_schema_privacy", privacy_ok, privacy_ok, True, "Public schemas contain no direct identifier or downstream construct."),
        ]
    )

    eligibility = pd.read_parquet(analytical / "property_risk_eligibility.parquet")
    status_counts = eligibility["risk_estimability_status"].value_counts().to_dict()
    expected_status = {
        "core_risk_estimable": int(expectations.core_properties),
        "oil_risk_estimable": int(expectations.oil_properties),
        "partial_diagnostic_available_not_in_risk": int(expectations.partial_fact_properties),
        "unsupported_or_unpriced_not_estimable": int(expectations.unsupported_no_fact_properties),
    }
    expected_ineligible = int(expectations.coverage_properties) - sum(expected_status.values())
    if expected_ineligible:
        expected_status["baseline_or_income_ineligible"] = expected_ineligible
    checks.extend(
        [
            _check("eligibility_unique_ids", eligibility["property_id"].is_unique and eligibility["property_id"].notna().all(), eligibility["property_id"].nunique(), expectations.coverage_properties, "Eligibility is one row per property."),
            _check("eligibility_partition", status_counts == expected_status, status_counts, expected_status, "Eligibility statuses reconcile exactly."),
            _check("eligibility_hidden_status", eligibility["downstream_hidden_exposure_status"].eq(HIDDEN_EXPOSURE_STATUS).all(), eligibility["downstream_hidden_exposure_status"].value_counts().to_dict(), HIDDEN_EXPOSURE_STATUS, "Hidden exposure remains unevaluated."),
        ]
    )

    baseline = pd.read_parquet(
        analytical / "property_baseline_burden_metrics.parquet",
        columns=[
            "property_id", "inferred_method_class", "sap_version_transition_uncertain",
            "sap_zero_cost_flag", "income_distribution_family",
            "income_component_count", "income_source_fit_mape_pct_weighted",
            "income_variance_constraint_binding_any",
            "baseline_burden_at_mean_income", "baseline_burden_P50",
            "baseline_burden_P90", "baseline_threshold_prob_gt_10",
            "downstream_hidden_exposure_status",
        ],
    )
    baseline_numeric = baseline.loc[:, [
        "baseline_burden_at_mean_income", "baseline_burden_P50", "baseline_burden_P90",
    ]].to_numpy(float)
    baseline_probability = baseline["baseline_threshold_prob_gt_10"].to_numpy(float)
    baseline_bounds = (
        np.isfinite(baseline_numeric).all()
        and (baseline_numeric >= 0).all()
        and np.isfinite(baseline_probability).all()
        and ((baseline_probability >= 0) & (baseline_probability <= 1)).all()
    )
    checks.append(_check("baseline_metric_bounds", baseline_bounds, baseline_bounds, True, "Baseline metrics are finite and bounded."))

    core = pd.read_parquet(
        analytical / "property_core_risk_metrics.parquet",
        columns=[
            "property_id", "price_geography", "payment_method", "income_anchor",
            "risk_scenario_set", "risk_scenario_count", "FPaR_P90", "FPaR_P95",
            "threshold_crossing_risk_gt_10", "new_threshold_crossing_prob_gt_10",
            "AGaR_P90", "AGaR_P95", "BurdenUpliftAtRisk_P90",
            "downstream_hidden_exposure_status",
        ],
    )
    core_bounds = bool(
        np.isfinite(core.loc[:, ["FPaR_P90", "FPaR_P95", "AGaR_P90", "AGaR_P95", "BurdenUpliftAtRisk_P90"]].to_numpy(float)).all()
        and (core[["FPaR_P90", "FPaR_P95", "AGaR_P90", "AGaR_P95"]].to_numpy(float) >= 0).all()
        and core["FPaR_P95"].ge(core["FPaR_P90"] - 1e-10).all()
        and core["AGaR_P95"].ge(core["AGaR_P90"] - 1e-6).all()
        and core["threshold_crossing_risk_gt_10"].between(0, 1).all()
        and core["new_threshold_crossing_prob_gt_10"].between(0, 1).all()
        and core["new_threshold_crossing_prob_gt_10"].le(core["threshold_crossing_risk_gt_10"] + 1e-10).all()
    )
    central_contract = bool(
        set(core["price_geography"]) == {"actual_region", "six_lad_common_reference"}
        and set(core["payment_method"]) == {"Direct Debit"}
        and set(core["income_anchor"]) == {"msoa_mean"}
        and set(core["risk_scenario_set"]) == {RISK_SCENARIO_SET}
        and core["risk_scenario_count"].eq(3).all()
        and core.groupby("property_id").size().eq(2).all()
    )
    checks.extend(
        [
            _check("core_metric_bounds", core_bounds, core_bounds, True, "Core metric quantiles and probabilities satisfy bounds."),
            _check("core_sparse_path_contract", central_contract, central_contract, True, "Central core output contains only two price geographies on DD/mean income."),
            _check("core_hidden_status", core["downstream_hidden_exposure_status"].eq(HIDDEN_EXPOSURE_STATUS).all(), core["downstream_hidden_exposure_status"].nunique(), 1, "Core risk does not classify hidden exposure."),
        ]
    )

    income_sensitivity = pd.read_parquet(
        analytical / "property_income_sensitivity_metrics.parquet",
        columns=["property_id", "income_anchor", "price_geography", "payment_method"],
    )
    payment_sensitivity = pd.read_parquet(
        analytical / "property_payment_path_sensitivity_metrics.parquet",
        columns=["property_id", "income_anchor", "price_geography", "payment_method"],
    )
    sparse_income = bool(
        set(income_sensitivity["income_anchor"]) == {"msoa_upper", "msoa_lower"}
        and set(income_sensitivity["price_geography"]) == {"actual_region"}
        and set(income_sensitivity["payment_method"]) == {"Direct Debit"}
        and income_sensitivity.groupby("property_id").size().eq(2).all()
    )
    sparse_payment = bool(
        set(payment_sensitivity["income_anchor"]) == {"msoa_mean"}
        and set(payment_sensitivity["price_geography"]) == {"actual_region"}
        and set(payment_sensitivity["payment_method"]) == {"Standard Credit", "Prepayment"}
        and payment_sensitivity.groupby("property_id").size().eq(2).all()
    )
    checks.extend(
        [
            _check("income_sensitivity_sparse_contract", sparse_income, sparse_income, True, "Income sensitivities change only income anchor."),
            _check("payment_sensitivity_sparse_contract", sparse_payment, sparse_payment, True, "Payment sensitivities change only payment path."),
        ]
    )

    comparison = pd.read_parquet(
        analytical / "property_price_geography_comparison.parquet",
        columns=["property_id", "downstream_hidden_exposure_status"],
    )
    actual_ids = set(core.loc[core["price_geography"].eq("actual_region"), "property_id"].astype(str))
    common_ids = set(core.loc[core["price_geography"].eq("six_lad_common_reference"), "property_id"].astype(str))
    checks.append(_check("price_geography_paired_ids", actual_ids == common_ids == set(comparison["property_id"].astype(str)), (len(actual_ids), len(common_ids), len(comparison)), expectations.core_properties, "Actual/common price paths use identical IDs."))

    oil = pd.read_parquet(analytical / "property_oil_risk_metrics.parquet")
    oil_contract = bool(
        len(oil) == int(expectations.oil_properties)
        and set(oil["price_geography"]) == {"national_oil"}
        and set(oil["payment_method"]) == {"not_applicable"}
        and not any("FPaR" in column for column in oil.columns)
    )
    checks.append(_check("oil_isolation", oil_contract, oil_contract, True, "Oil remains a separate S0-oil/S5 output without core FPaR."))

    scenario_scan = _scenario_scan(analytical / "property_core_scenario_burdens.parquet")
    checks.extend(
        [
            _check("scenario_membership", scenario_scan["scenarios"] == set(CORE_SCENARIO_IDS), sorted(scenario_scan["scenarios"]), list(CORE_SCENARIO_IDS), "Scenario output contains the eight registered scenarios."),
            _check("scenario_property_groups", scenario_scan["order_ok"] and scenario_scan["group_ok"], (scenario_scan["order_ok"], scenario_scan["group_ok"]), (True, True), "Scenario rows are ordered unique eight-row property groups."),
            _check("scenario_metric_bounds", scenario_scan["bounds_ok"], scenario_scan["bounds_ok"], True, "Scenario metrics are finite and bounded."),
            _check("mechanism_reconciliation", scenario_scan["max_total_error"] <= 1e-10 and scenario_scan["max_standing_error"] <= 1e-10, (scenario_scan["max_total_error"], scenario_scan["max_standing_error"]), "<=1e-10", "Scenario burden contributions reconcile exactly enough.", 1e-10),
            _check("scenario_hidden_status", scenario_scan["hidden_ok"], scenario_scan["hidden_ok"], True, "Scenario output does not classify hidden exposure."),
        ]
    )

    aggregate_equal = True
    for name in AGGREGATE_ARTIFACTS:
        csv = pd.read_csv(analytical / f"{name}.csv")
        parquet = pd.read_parquet(analytical / f"{name}.parquet")
        try:
            pd.testing.assert_frame_equal(csv, parquet, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
        except AssertionError:
            aggregate_equal = False
    checks.append(_check("aggregate_pair_equivalence", aggregate_equal, aggregate_equal, True, "Every aggregate CSV/Parquet pair has equal values."))
    lsoa = pd.read_parquet(analytical / "lsoa_core_risk_handoff.parquet")
    lad = pd.read_parquet(analytical / "lad_risk_eligibility_summary.parquet")
    checks.extend(
        [
            _check("lsoa_handoff_count", len(lsoa) == int(expectations.lsoa_count), len(lsoa), expectations.lsoa_count, "All LSOAs remain represented."),
            _check("lad_handoff_count", len(lad) == int(expectations.lad_count), len(lad), expectations.lad_count, "All LADs remain represented."),
            _check("aggregate_no_total_agar", not any("total_AGaR" in column for column in lsoa.columns), [column for column in lsoa if "total_AGaR" in column], [], "No non-additive property AGaR quantile is summed."),
        ]
    )

    checks.extend(
        [
            _warning("partial_unsupported_coverage", int(expectations.partial_fact_properties) + int(expectations.unsupported_no_fact_properties), "Partial and unsupported properties remain outside canonical risk."),
            _warning("method_composition", max(0, baseline["inferred_method_class"].nunique() - 1), "Multiple inferred SAP/RdSAP methods require stratification."),
            _warning("transition_window", int(baseline["sap_version_transition_uncertain"].sum()), "Full SAP transition-window records require disclosure."),
            _warning("score_100_zero_baseline", int(baseline["sap_zero_cost_flag"].sum()), "Zero structural baselines remain in the central analysis."),
            _warning("zero_floor_facts", int(scenario_scan["zero_floor"]), "Inherited WP3 zero-floor facts remain visible."),
            _warning("nonpositive_uplift_facts", int(scenario_scan["nonpositive_uplift"]), "Non-positive scenario uplifts remain signed and visible."),
            _warning("income_source_fit_mape_over_5pct", int(baseline["income_source_fit_mape_pct_weighted"].gt(5.0).sum()), "Administrative-decile fit diagnostics are retained."),
            _warning("income_finite_variance_constraint_binding", int(baseline["income_variance_constraint_binding_any"].fillna(False).sum()), "Finite-variance boundary cases are retained."),
            _warning("income_merged_mixture", int(baseline["income_component_count"].eq(2).sum()), "Merged-LSOA mixtures are evaluated explicitly."),
        ]
    )
    for band in SUPPORT_BANDS:
        checks.append(
            _warning(
                f"lsoa_core_support_below_{int(band * 100)}pct",
                int(lsoa["core_eligible_share_of_coverage"].lt(band).sum()),
                "Weak LSOA core support is a diagnostic and not a WP5 cutoff.",
            )
        )
    sensitivity = pd.read_parquet(analytical / "risk_sensitivity_summary.parquet")
    checks.append(
        _warning(
            "rank_instability",
            int(sensitivity["qa_status"].eq("WARN").sum()),
            "Registered sensitivity rank instability crossed a predeclared threshold.",
        )
    )
    oil_by_lad = eligibility.loc[
        eligibility["risk_estimability_status"].eq("oil_risk_estimable")
    ].groupby("ladcd").size()
    all_lads = eligibility["ladcd"].drop_duplicates()
    sparse_lads = sum(int(oil_by_lad.get(ladcd, 0)) < 30 for ladcd in all_lads)
    checks.append(_warning("sparse_oil_lads", sparse_lads, "LAD oil denominators below 30 require sparse interpretation."))
    return checks
