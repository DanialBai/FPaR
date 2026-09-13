"""Atomic WP5 candidate build, validation and separate pointer promotion."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from hashlib import sha256
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import uuid

import numpy as np
import pandas as pd

from .aggregates import (
    build_lad_summary,
    build_lsoa_core,
    build_msoa_sensitivity,
    reconstruct_central_lsoa_fpar,
)
from .artifacts import (
    assert_final_run_identity,
    build_data_dictionary,
    build_source_manifest,
    hash_tree,
    sha256_file,
    write_candidate_artifacts,
    write_csv,
    write_run_manifest,
)
from .composition import aggregate_housing_composition, build_archetype_summary
from .composition import (
    aggregate_housing_composition_parquet,
    build_archetype_summary_parquet,
    publish_housing_composition,
)
from .config import (
    BOOTSTRAP_DRAWS,
    COMPOSITION_REFERENCE_CATEGORIES,
    CORE_RISK_COLUMNS,
    GEOMETRY_CRS,
    GEOMETRY_LAYER,
    GEOMETRY_SHA256,
    DEFAULT_OUTPUT_ROOT,
    ELIGIBILITY_COLUMNS,
    EPC_PROJECTION_COLUMNS,
    REGISTRY_CONTRACTS,
    SCENARIO_BURDEN_COLUMNS,
)
from .independent import checks_frame as independent_checks_frame
from .independent import validate_independently
from .inputs import (
    HiddenExposureInputs,
    load_accepted_inputs,
    load_geometry_input_receipt,
)
from .constructs import threshold_stability
from .mechanisms import (
    add_mechanism_flags,
    aggregate_scenario_mechanisms_parquet,
)
from .models import (
    build_class_comparator_profiles,
    build_composition_design_matrix,
    build_fixed_effect_design_matrix,
    deterministic_full_rank_predictors,
    deterministic_group_folds,
    fit_binary_association_diagnostic,
    fit_clustered_linear_association,
    fit_pathway_associations,
    order_invariant_block_contributions,
    robust_standardise,
)
from .qa import checks_frame, run_hard_qa, summarise_checks
from .sensitivities import (
    assemble_registered_sensitivity_summary,
    build_equal_lad_pooled_sensitivity,
    build_pathway_only_sensitivity_row,
    build_support_sensitivity_summary,
    build_threshold_sensitivity_summary,
    build_unpaired_geography_sensitivity,
    build_variant_sensitivity_summary,
)
from .spatial import (
    build_spatial_summary,
    load_approved_geometry,
    spatial_not_built_status,
)
from .streaming import (
    aggregate_lsoa_denominators_parquet,
    aggregate_lsoa_metric_parquet,
    aggregate_price_geography_parquet,
    scan_epc_property_ids_equal,
)


_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}
_LOCK_NAME = ".six_area_hidden_fuel_price_exposure.publication.lock"


class HiddenExposurePipelineError(RuntimeError):
    """A hard WP5 gate prevented publication or promotion."""


def _validate_run_id(run_id: str) -> None:
    if (
        not isinstance(run_id, str)
        or not _RUN_ID.fullmatch(run_id)
        or run_id.startswith(".")
        or run_id.endswith((".", " "))
        or run_id.upper().split(".", 1)[0] in _WINDOWS_RESERVED
    ):
        raise ValueError("run_id must be a non-empty filesystem-safe identifier")


def _trusted_output(output_root: Path, trusted_root: Path, *, create: bool) -> Path:
    root = Path(trusted_root)
    if not root.exists() or not root.is_dir() or root.is_symlink():
        raise ValueError("trusted root must be a regular directory")
    root = root.resolve(strict=True)
    output = Path(output_root)
    if output.exists() and output.is_symlink():
        raise ValueError("output root must not be a symbolic link")
    output = output.resolve(strict=False)
    try:
        output.relative_to(root)
    except ValueError as exc:
        raise ValueError("output root is outside the trusted root") from exc
    if create:
        output.mkdir(parents=True, exist_ok=True)
    elif output.exists() and not output.is_dir():
        raise ValueError("output root must be a directory")
    return output


def _acquire_lock(output: Path) -> tuple[Path, bytes]:
    lock = output / _LOCK_NAME
    token = secrets.token_hex(32).encode("ascii")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(lock, flags, 0o600)
    except FileExistsError as exc:
        raise HiddenExposurePipelineError("publication lock is already held") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(token)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if lock.is_file() and not lock.is_symlink() and lock.read_bytes() == token:
            lock.unlink()
        raise
    return lock, token


def _release_lock(lock: Path, token: bytes) -> None:
    observed = os.lstat(lock)
    if not stat.S_ISREG(observed.st_mode) or stat.S_ISLNK(observed.st_mode):
        raise HiddenExposurePipelineError("publication lock ownership is unsafe")
    if lock.read_bytes() != token:
        raise HiddenExposurePipelineError("publication lock token does not prove ownership")
    lock.unlink()


def _model_results(
    lsoa: pd.DataFrame,
    handoff: pd.DataFrame,
    context: pd.DataFrame,
    housing: pd.DataFrame,
    numeric_stock: pd.DataFrame,
    mechanism_profile: pd.DataFrame,
) -> pd.DataFrame:
    del handoff, context  # the published mechanism profile is the model input contract
    profile = mechanism_profile.drop(
        columns=[
            "ladcd",
            "ladnm",
            "msoa21cd",
            "mean_property_FPaR_P90_core_eligible",
            "core_eligible_share_of_coverage",
            "hidden_exposure_assessability_status",
        ],
        errors="ignore",
    )
    model = lsoa.merge(profile, on="lsoa21cd", validate="one_to_one")
    composition_matrix = build_composition_design_matrix(
        housing,
        references=COMPOSITION_REFERENCE_CATEGORIES,
        population="core",
    )
    stock = numeric_stock.loc[numeric_stock["population"].eq("core")].copy()
    stock["stock_column"] = "stock__" + stock["variable"].astype(str) + "__mean"
    stock_matrix = stock.pivot(
        index="lsoa21cd", columns="stock_column", values="mean"
    ).reset_index()
    model = (
        model.merge(composition_matrix, on="lsoa21cd", how="left", validate="one_to_one")
        .merge(stock_matrix, on="lsoa21cd", how="left", validate="one_to_one")
    )
    model = model.loc[model["robust_visibility_misalignment"].notna()].copy()
    if model[["ladcd", "msoa21cd"]].isna().any().any():
        raise HiddenExposurePipelineError("model geography is incomplete")
    model["income_log_mean"] = np.log(
        pd.to_numeric(model["income_dist_msoa_mean_mean_income"], errors="coerce")
    )
    model["income_q10_share_of_mean"] = (
        model["income_dist_msoa_mean_q10"]
        / model["income_dist_msoa_mean_mean_income"]
    )
    model["income_log_q90_q10_ratio"] = np.log(
        model["income_dist_msoa_mean_q90"]
        / model["income_dist_msoa_mean_q10"]
    )
    raw_controls = ["core_eligible_share_of_coverage"] + sorted(
        column
        for column in composition_matrix.columns
        if column.startswith("method__") or column.startswith("transition_flag__")
    )
    raw_blocks = {
        "income_tail": [
            "income_log_mean",
            "income_q10_share_of_mean",
            "income_log_q90_q10_ratio",
        ],
        "housing_need_fabric": sorted(
            [
                column
                for column in composition_matrix.columns
                if column.split("__", 1)[0]
                in {
                    "property_type",
                    "built_form",
                    "epc_band",
                    "construction_age",
                    "wall_efficiency",
                    "roof_efficiency",
                    "window_efficiency",
                    "floor_efficiency",
                }
            ]
            + [column for column in stock_matrix.columns if column != "lsoa21cd"]
        ),
        "fuel_price_transmission": sorted(
            [
                column
                for column in composition_matrix.columns
                if column.startswith("price_carrier__")
            ]
            + [
                "mean_unit_electricity_burden_contribution",
                "mean_unit_gas_burden_contribution",
                "mean_standing_total_burden_contribution",
                "mean_zero_floor_burden_contribution",
                "mean_actual_minus_common_FPaR_P90",
            ]
        ),
        "tenure_limited_control_proxy": sorted(
            column
            for column in composition_matrix.columns
            if column.startswith("tenure_proxy__")
        ),
    }
    missing_raw = sorted(
        {
            *raw_controls,
            *(column for columns in raw_blocks.values() for column in columns),
        }
        - set(model.columns)
    )
    if missing_raw:
        raise HiddenExposurePipelineError(f"registered model columns are missing: {missing_raw}")

    dropped_rows: list[dict[str, object]] = []

    def scale_columns(columns: list[str], block_id: str) -> list[str]:
        scaled: list[str] = []
        for column in columns:
            target = f"z__{column}"
            try:
                model[target] = robust_standardise(model[column])
            except ValueError as exc:
                if "IQR" not in str(exc):
                    raise
                dropped_rows.append(
                    {
                        "model_id": "registered_model_matrix",
                        "model_family": "model_matrix_diagnostic",
                        "outcome": "not_applicable",
                        "term": column,
                        "coefficient": np.nan,
                        "std_error": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "p_value": np.nan,
                        "model_role": "zero_iqr_predictor_diagnostic",
                        "model_status": "registered_predictor_omitted_zero_iqr",
                        "block_id": block_id,
                    }
                )
                continue
            scaled.append(target)
        return scaled

    controls_unpruned = scale_columns(raw_controls, "always_included_controls")
    blocks_unpruned = {
        block_id: tuple(scale_columns(columns, block_id))
        for block_id, columns in raw_blocks.items()
    }
    if not controls_unpruned or any(not columns for columns in blocks_unpruned.values()):
        raise HiddenExposurePipelineError("registered model block became empty after scaling")

    def record_rank_drops(columns: tuple[str, ...], block_id: str) -> None:
        for column in columns:
            dropped_rows.append(
                {
                    "model_id": "registered_model_matrix",
                    "model_family": "model_matrix_diagnostic",
                    "outcome": "not_applicable",
                    "term": column,
                    "coefficient": np.nan,
                    "std_error": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "p_value": np.nan,
                    "model_role": "exact_collinearity_diagnostic",
                    "model_status": "registered_predictor_omitted_exact_collinearity",
                    "block_id": block_id,
                }
            )

    control_selection = deterministic_full_rank_predictors(
        model,
        predictors=tuple(controls_unpruned),
        fixed_effect="ladcd",
    )
    controls = control_selection.kept
    record_rank_drops(control_selection.dropped, "always_included_controls")
    blocks: dict[str, tuple[str, ...]] = {}
    selected_base = tuple(controls)
    for block_id, columns in blocks_unpruned.items():
        selection = deterministic_full_rank_predictors(
            model,
            predictors=tuple(columns),
            fixed_effect="ladcd",
            base_predictors=selected_base,
        )
        blocks[block_id] = selection.kept
        record_rank_drops(selection.dropped, block_id)
        selected_base = selected_base + selection.kept
    if not controls or any(not columns for columns in blocks.values()):
        raise HiddenExposurePipelineError(
            "registered model block became empty after exact-collinearity control"
        )
    all_block_predictors = tuple(
        column for block_id in blocks for column in blocks[block_id]
    )
    scaled_predictors = tuple(controls) + all_block_predictors
    association = fit_clustered_linear_association(
        model,
        outcome="robust_visibility_misalignment",
        predictors=scaled_predictors,
        cluster="msoa21cd",
        fixed_effect="ladcd",
    )
    association.insert(0, "model_id", "continuous_misalignment_association")
    association.insert(1, "model_family", "continuous_association")
    association.insert(2, "outcome", "robust_visibility_misalignment")
    block_result = order_invariant_block_contributions(
        model,
        outcome="robust_visibility_misalignment",
        controls=tuple(controls),
        blocks=blocks,
        group_col="msoa21cd",
        strata_col="ladcd",
        fixed_effect="ladcd",
        n_folds=5,
        seed=20260804,
    )
    contributions = block_result.contributions
    contribution_rows = pd.DataFrame(
        {
            "model_id": "four_block_cross_validated_association",
            "model_family": "order_invariant_block_contribution",
            "outcome": "robust_visibility_misalignment",
            "term": contributions["block_id"],
            "coefficient": contributions["mean_cv_r2_increment"],
            "std_error": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_value": np.nan,
            "model_role": "order_invariant_cv_r2_contribution",
            "model_status": "fit_associative_cross_validated",
            "ordering_count": 24,
            "control_cv_r2": block_result.control_cv_r2,
            "full_cv_r2": block_result.full_cv_r2,
            "full_minus_control_cv_r2": block_result.full_minus_control_cv_r2,
        }
    )

    outcome_sources = {
        "z__core_mean_property_baseline_burden_P90": "core_mean_property_baseline_burden_P90",
        "z__mean_property_BurdenUpliftAtRisk_P90_core_eligible": "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
        "z__mean_property_new_threshold_crossing_prob_gt_10_core_eligible": "mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
        "z__core_eligible_share_of_coverage_outcome": "core_eligible_share_of_coverage",
    }
    for target, source in outcome_sources.items():
        model[target] = robust_standardise(model[source])
    pathway_specs_unpruned = {
        "baseline_burden_pathway_association": {
            "outcome": "z__core_mean_property_baseline_burden_P90",
            "predictors": tuple(controls)
            + blocks["income_tail"]
            + blocks["housing_need_fabric"],
        },
        "price_uplift_pathway_association": {
            "outcome": "z__mean_property_BurdenUpliftAtRisk_P90_core_eligible",
            "predictors": tuple(controls) + blocks["fuel_price_transmission"],
        },
        "new_crossing_pathway_association": {
            "outcome": "z__mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
            "predictors": tuple(controls)
            + (
                "z__core_mean_property_baseline_burden_P90",
                "z__mean_property_BurdenUpliftAtRisk_P90_core_eligible",
                (
                    "z__income_log_q90_q10_ratio"
                    if "z__income_log_q90_q10_ratio" in blocks["income_tail"]
                    else blocks["income_tail"][-1]
                ),
            ),
        },
        "support_composition_pathway_association": {
            "outcome": "z__core_eligible_share_of_coverage_outcome",
            "predictors": tuple(
                column
                for column in controls
                if column != "z__core_eligible_share_of_coverage"
            )
            + blocks["housing_need_fabric"]
            + blocks["fuel_price_transmission"]
            + blocks["tenure_limited_control_proxy"],
        },
    }
    pathway_specs = {}
    for model_id, spec in pathway_specs_unpruned.items():
        selection = deterministic_full_rank_predictors(
            model,
            predictors=tuple(spec["predictors"]),
            fixed_effect="ladcd",
        )
        if not selection.kept:
            raise HiddenExposurePipelineError(f"pathway model became empty: {model_id}")
        record_rank_drops(selection.dropped, model_id)
        pathway_specs[model_id] = {
            "outcome": spec["outcome"],
            "predictors": selection.kept,
        }
    pathways = fit_pathway_associations(
        model,
        specs=pathway_specs,
        cluster="msoa21cd",
        fixed_effect="ladcd",
    )
    binary_rows: list[pd.DataFrame] = []
    for outcome in (
        "hidden_fuel_price_exposure_broad",
        "hidden_fuel_price_exposure_strict",
    ):
        binary = model.copy()
        binary[outcome] = binary[outcome].astype("boolean").astype(int)
        fitted = fit_binary_association_diagnostic(
            binary,
            outcome=outcome,
            predictors=scaled_predictors,
            cluster="msoa21cd",
            fixed_effect="ladcd",
            minimum_class_count=30,
        )
        fitted.insert(0, "model_family", "binary_association_diagnostic")
        fitted.insert(0, "model_id", f"{outcome}_binary_diagnostic")
        binary_rows.append(fitted)

    profile_blocks = {
        "exact_accounting": (
            "core_mean_property_baseline_burden_P90",
            "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
            "mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
            "mean_property_AGaR_P90_core_eligible",
            "mean_total_uplift_burden_contribution",
            "income_dist_msoa_mean_mean_income",
            "income_dist_msoa_mean_q10",
        ),
        **{
            block_id: tuple(columns)
            for block_id, columns in raw_blocks.items()
        },
    }
    profile_specs = {
        "broad_not_high_official_fp": {
            "visibility_col": "not_high_official_fuel_poverty",
            "member_col": "high_future_risk",
        },
        "strict_low_official_fp": {
            "visibility_col": "low_official_fuel_poverty",
            "member_col": "high_future_risk",
        },
    }
    descriptive_profiles = build_class_comparator_profiles(
        model,
        profile_specs=profile_specs,
        variable_blocks=profile_blocks,
        cluster_col="msoa21cd",
        strata_col="ladcd",
        strata_name_col="ladnm",
        draws=BOOTSTRAP_DRAWS,
        seed=20260804,
    )

    fold = deterministic_group_folds(
        model, "msoa21cd", "ladcd", 5, seed=20260804
    )
    matrix_columns = [
        "lsoa21cd",
        "ladcd",
        "msoa21cd",
        "robust_visibility_misalignment",
        *scaled_predictors,
    ]
    fixed_matrix = build_fixed_effect_design_matrix(model, "ladcd")
    matrix_frame = pd.concat([model[matrix_columns], fixed_matrix], axis=1)
    matrix_bytes = matrix_frame.sort_values("lsoa21cd", kind="mergesort").to_csv(
        index=False, lineterminator="\n", float_format="%.17g"
    ).encode("utf-8")
    fold_bytes = pd.DataFrame(
        {"msoa21cd": model["msoa21cd"].astype(str), "fold": fold}
    ).drop_duplicates().sort_values("msoa21cd", kind="mergesort").to_csv(
        index=False, lineterminator="\n"
    ).encode("utf-8")
    result = pd.concat(
        [
            association,
            contribution_rows,
            pathways,
            *binary_rows,
            descriptive_profiles,
            pd.DataFrame(dropped_rows),
        ],
        ignore_index=True,
        sort=False,
    )
    result["model_matrix_sha256"] = sha256(matrix_bytes).hexdigest()
    result["fold_assignment_sha256"] = sha256(fold_bytes).hexdigest()
    result["registered_model_row_count"] = len(model)
    result["registered_cluster_count"] = model["msoa21cd"].nunique()
    result["registered_fold_count"] = 5
    result["registered_predictors_json"] = json.dumps(
        list(scaled_predictors), separators=(",", ":")
    )
    result["registered_profile_variables_json"] = json.dumps(
        [
            str(variable)
            for variables in profile_blocks.values()
            for variable in variables
        ],
        separators=(",", ":"),
    )
    result["registered_profile_blocks_json"] = json.dumps(
        {key: list(values) for key, values in profile_blocks.items()},
        separators=(",", ":"),
    )
    result["registered_profile_scopes_json"] = json.dumps(
        profile_specs,
        separators=(",", ":"),
    )
    result["registered_profile_lad_count"] = model["ladcd"].nunique()
    result["registered_profile_bootstrap_draws"] = BOOTSTRAP_DRAWS
    result["registered_fixed_effect_columns_json"] = json.dumps(
        list(fixed_matrix.columns.astype(str)), separators=(",", ":")
    )
    result["fixed_effect_reference_category"] = sorted(
        model["ladcd"].astype(str).unique()
    )[0]
    forbidden_language = result.astype(str).apply(
        lambda column: column.str.contains(r"\b(?:causal|effect|impact)\b", case=False)
    )
    if forbidden_language.any().any():
        raise HiddenExposurePipelineError("model output contains prohibited causal language")
    return result


_CENTRAL_METRIC_FILTERS = {
    "income_anchor": "msoa_mean",
    "price_geography": "actual_region",
    "payment_method": "Direct Debit",
    "risk_scenario_set": "equal_weight_S1_S2_S3",
}


def _comparison_from_metric(
    lsoa: pd.DataFrame,
    metric: pd.DataFrame,
    denominators: pd.DataFrame,
) -> pd.DataFrame:
    identity = lsoa[["lsoa21cd", "ladcd", "msoa21cd"]].copy()
    comparison = identity.merge(
        denominators,
        on=["lsoa21cd", "ladcd", "msoa21cd"],
        how="left",
        validate="one_to_one",
    ).merge(
        metric,
        on=["lsoa21cd", "ladcd", "msoa21cd"],
        how="left",
        validate="one_to_one",
    )
    for column in ("coverage_property_count", "core_risk_eligible_count"):
        comparison[column] = comparison[column].fillna(0).astype("int64")
    comparison["core_eligible_share_of_coverage"] = np.where(
        comparison["coverage_property_count"] > 0,
        comparison["core_risk_eligible_count"]
        / comparison["coverage_property_count"],
        0.0,
    )
    selected = comparison["metric_property_count"].fillna(0).astype("int64")
    if not selected.equals(comparison["core_risk_eligible_count"]):
        raise HiddenExposurePipelineError(
            "sensitivity metric and eligibility core denominators differ"
        )
    comparison = comparison.rename(
        columns={"metric_mean": "mean_property_FPaR_P90_core_eligible"}
    )
    return comparison[
        [
            "lsoa21cd",
            "ladcd",
            "msoa21cd",
            "coverage_property_count",
            "core_risk_eligible_count",
            "core_eligible_share_of_coverage",
            "mean_property_FPaR_P90_core_eligible",
        ]
    ]


def _metric_variant(
    accepted,
    lsoa: pd.DataFrame,
    *,
    family: str,
    sensitivity_id: str,
    metric_path: Path,
    metric_filters: dict[str, object],
    sample_flag: str = "sample_coverage",
    population_filters: dict[str, object] | None = None,
    exclude_property_ids: set[str] | None = None,
) -> pd.DataFrame:
    metric = aggregate_lsoa_metric_parquet(
        metric_path,
        metric_column="FPaR_P90",
        filters=metric_filters,
        sample_flag=sample_flag,
        exclude_property_ids=exclude_property_ids,
    )
    denominators = aggregate_lsoa_denominators_parquet(
        accepted.eligibility_path,
        sample_flag=sample_flag,
        population_filters=population_filters,
        exclude_property_ids=exclude_property_ids,
    )
    comparison = _comparison_from_metric(lsoa, metric, denominators)
    summary, _ = build_variant_sensitivity_summary(
        lsoa,
        family=family,
        sensitivity_id=sensitivity_id,
        comparison=comparison,
    )
    return summary


def _all_sensitivities(
    accepted,
    lsoa: pd.DataFrame,
    msoa: pd.DataFrame,
    scenario_profile: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    rows: list[pd.DataFrame] = []
    threshold_summary, threshold_membership = build_threshold_sensitivity_summary(lsoa)
    rows.append(threshold_summary)
    support_summary, _ = build_support_sensitivity_summary(lsoa)
    rows.append(support_summary)
    pooled_summary, _ = build_equal_lad_pooled_sensitivity(lsoa)
    rows.append(pooled_summary)
    rows.append(build_unpaired_geography_sensitivity(lsoa, msoa))

    for sensitivity_id in ("msoa_upper", "msoa_lower"):
        filters = dict(_CENTRAL_METRIC_FILTERS)
        filters["income_anchor"] = sensitivity_id
        rows.append(
            _metric_variant(
                accepted,
                lsoa,
                family="income",
                sensitivity_id=sensitivity_id,
                metric_path=accepted.income_sensitivity_path,
                metric_filters=filters,
            )
        )
    for sensitivity_id, flag in (
        ("valid10", "sample_valid10"),
        ("strict_uprn", "sample_strict_uprn"),
        ("valid10_strict_uprn", "sample_valid10_strict_uprn"),
    ):
        rows.append(
            _metric_variant(
                accepted,
                lsoa,
                family="sample",
                sensitivity_id=sensitivity_id,
                metric_path=accepted.core_risk_path,
                metric_filters=dict(_CENTRAL_METRIC_FILTERS),
                sample_flag=flag,
            )
        )
    common_filters = dict(_CENTRAL_METRIC_FILTERS)
    common_filters["price_geography"] = "six_lad_common_reference"
    rows.append(
        _metric_variant(
            accepted,
            lsoa,
            family="price_geography",
            sensitivity_id="common_reference",
            metric_path=accepted.core_risk_path,
            metric_filters=common_filters,
        )
    )
    for sensitivity_id, payment in (
        ("standard_credit", "Standard Credit"),
        ("prepayment", "Prepayment"),
    ):
        filters = dict(_CENTRAL_METRIC_FILTERS)
        filters["payment_method"] = payment
        rows.append(
            _metric_variant(
                accepted,
                lsoa,
                family="payment",
                sensitivity_id=sensitivity_id,
                metric_path=accepted.payment_sensitivity_path,
                metric_filters=filters,
            )
        )
    dominant = {"inferred_method_class": "rdsap_2012_inferred"}
    method_filters = {**_CENTRAL_METRIC_FILTERS, **dominant}
    rows.append(
        _metric_variant(
            accepted,
            lsoa,
            family="method",
            sensitivity_id="dominant_method",
            metric_path=accepted.core_risk_path,
            metric_filters=method_filters,
            population_filters=dominant,
        )
    )
    score_100 = scan_epc_property_ids_equal(
        accepted.epc_master_path,
        column="current_energy_efficiency",
        value=100.0,
    )
    rows.append(
        _metric_variant(
            accepted,
            lsoa,
            family="score_100",
            sensitivity_id="exclude_score_100",
            metric_path=accepted.core_risk_path,
            metric_filters=dict(_CENTRAL_METRIC_FILTERS),
            exclude_property_ids=score_100,
        )
    )

    reference_lsoas = int(lsoa["hidden_fuel_price_exposure_broad"].notna().sum())
    for scenario_id in ("S6a", "S6b", "S6c"):
        selected = scenario_profile.loc[scenario_profile["scenario_id"].eq(scenario_id)]
        rows.append(
            build_pathway_only_sensitivity_row(
                family="contemporary",
                sensitivity_id=scenario_id.casefold(),
                reference_denominator=reference_lsoas,
                comparison_denominator=len(selected),
                direction_summary={
                    "scenario_id": scenario_id,
                    "mean_signed_total_uplift": float(
                        selected["mean_total_uplift_burden_contribution"].mean()
                    ),
                    "class_transition": "not_computed_without_scenario_FPaR",
                },
            )
        )
    s3 = scenario_profile.loc[
        scenario_profile["scenario_id"].eq("S3"),
        ["lsoa21cd", "mean_total_uplift_burden_contribution"],
    ]
    s4 = scenario_profile.loc[
        scenario_profile["scenario_id"].eq("S4"),
        ["lsoa21cd", "mean_total_uplift_burden_contribution"],
    ]
    buffering = s3.merge(s4, on="lsoa21cd", suffixes=("_S3", "_S4"), validate="one_to_one")
    signed_buffering = (
        buffering["mean_total_uplift_burden_contribution_S3"]
        - buffering["mean_total_uplift_burden_contribution_S4"]
    )
    rows.append(
        build_pathway_only_sensitivity_row(
            family="buffering",
            sensitivity_id="s3_minus_s4",
            reference_denominator=len(s3),
            comparison_denominator=len(buffering),
            direction_summary={
                "mean_signed_S3_minus_S4": float(signed_buffering.mean()),
                "interpretation": "historical_tariff_price_buffering_not_causal_policy_effect",
            },
        )
    )
    transition = accepted.handoff["core_risk_eligible_count"].sum()
    rows.append(
        build_pathway_only_sensitivity_row(
            family="transition",
            sensitivity_id="transition",
            reference_denominator=int(transition),
            comparison_denominator=int(transition),
            direction_summary={
                "comparison": "flagged_and_unflagged_profiles_no_reassignment"
            },
        )
    )
    oil_count = int(accepted.handoff["oil_risk_eligible_count"].sum())
    rows.append(
        build_pathway_only_sensitivity_row(
            family="oil",
            sensitivity_id="oil_s5",
            reference_denominator=0,
            comparison_denominator=oil_count,
            direction_summary={"branch": "separate_S0_oil_S5_no_core_class"},
        )
    )
    summary = assemble_registered_sensitivity_summary(
        pd.concat(rows, ignore_index=True, sort=False)
    )

    broad_variants = {
        sensitivity_id: group.set_index("lsoa21cd")
        .reindex(lsoa["lsoa21cd"])["hidden_fuel_price_exposure_broad"]
        .reset_index(drop=True)
        for sensitivity_id, group in threshold_membership.groupby(
            "sensitivity_id", sort=True
        )
    }
    strict_variants = {
        sensitivity_id: group.set_index("lsoa21cd")
        .reindex(lsoa["lsoa21cd"])["hidden_fuel_price_exposure_strict"]
        .reset_index(drop=True)
        for sensitivity_id, group in threshold_membership.groupby(
            "sensitivity_id", sort=True
        )
    }
    broad_status = threshold_stability(
        lsoa["hidden_fuel_price_exposure_broad"], broad_variants
    )
    strict_status = threshold_stability(
        lsoa["hidden_fuel_price_exposure_strict"], strict_variants
    )
    combined_status = pd.Series(pd.NA, index=lsoa.index, dtype="string")
    comparable = broad_status.notna() & strict_status.notna()
    combined_status.loc[comparable] = np.where(
        broad_status.loc[comparable].eq("threshold_sensitive")
        | strict_status.loc[comparable].eq("threshold_sensitive"),
        "threshold_sensitive",
        "stable_across_registered_thresholds",
    )
    return summary, combined_status


def build_candidate_frames(accepted, geometry=None) -> dict[str, pd.DataFrame]:
    """Build all aggregate frames; this function is not called by preflight."""
    lsoa = build_lsoa_core(accepted.handoff, accepted.lsoa_context)
    reconstructed = aggregate_lsoa_metric_parquet(
        accepted.core_risk_path,
        metric_column="FPaR_P90",
        filters=dict(_CENTRAL_METRIC_FILTERS),
        sample_flag="sample_coverage",
    ).rename(
        columns={
            "metric_mean": "reconstructed_mean_property_FPaR_P90",
            "metric_property_count": "reconstructed_core_property_count",
        }
    )
    comparison = lsoa.merge(reconstructed, on="lsoa21cd", validate="one_to_one")
    difference = np.abs(
        comparison["mean_property_FPaR_P90_core_eligible"]
        - comparison["reconstructed_mean_property_FPaR_P90"]
    )
    if not np.allclose(difference, 0.0, rtol=0.0, atol=1e-10):
        raise HiddenExposurePipelineError("central LSOA FPaR reconstruction differs from WP4 handoff")

    composition = aggregate_housing_composition_parquet(
        accepted.eligibility_path,
        accepted.epc_master_path,
    )
    archetype = build_archetype_summary_parquet(
        accepted.eligibility_path,
        accepted.epc_master_path,
        accepted.core_risk_path,
    )

    mechanisms = aggregate_scenario_mechanisms_parquet(
        accepted.scenario_burdens_path
    )
    price_geography = aggregate_price_geography_parquet(
        accepted.price_geography_path
    )
    mechanism_profile = lsoa[
        [
            "lsoa21cd",
            "msoa21cd",
            "ladcd",
            "ladnm",
            "mean_property_FPaR_P90_core_eligible",
            "core_eligible_share_of_coverage",
            "hidden_exposure_assessability_status",
        ]
    ].merge(
        accepted.handoff[
            [
                "lsoa21cd",
                "core_mean_property_baseline_burden_P90",
                "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
                "mean_property_threshold_crossing_risk_gt_10_core_eligible",
                "mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
                "mean_property_AGaR_P90_core_eligible",
            ]
        ],
        on="lsoa21cd",
        validate="one_to_one",
    ).merge(
        accepted.lsoa_context[
            [
                "lsoa21cd",
                "income_dist_msoa_mean_mean_income",
                "income_dist_msoa_mean_q10",
                "income_dist_msoa_mean_q90",
                "income_dist_msoa_mean_source_fit_mape_pct_weighted",
                "income_dist_msoa_mean_abis_income_coverage_pct_weighted",
                "income_dist_msoa_mean_variance_constraint_binding_any",
                "income_dist_msoa_mean_component_count",
                "income_dist_msoa_mean_raw_mean_to_fitted_p50_ratio",
                "income_dist_msoa_mean_mapping_method",
                "income_dist_msoa_mean_change_indicator",
            ]
        ],
        on="lsoa21cd",
        validate="one_to_one",
    ).merge(
        mechanisms.mixture_profile.drop(columns=["ladcd", "msoa21cd"]),
        on="lsoa21cd",
        validate="one_to_one",
    ).merge(
        price_geography.drop(columns=["ladcd", "msoa21cd"]),
        on="lsoa21cd",
        validate="one_to_one",
    )
    flag_source = add_mechanism_flags(accepted.handoff)
    flags = flag_source[
        [
            "lsoa21cd",
            "high_baseline_component",
            "high_shock_uplift_component",
            "high_new_crossing_component",
        ]
    ]
    lsoa = lsoa.drop(
        columns=[
            "high_baseline_component",
            "high_shock_uplift_component",
            "high_new_crossing_component",
        ]
    ).merge(flags, on="lsoa21cd", validate="one_to_one")
    msoa = build_msoa_sensitivity(lsoa)
    sensitivity, threshold_status = _all_sensitivities(
        accepted,
        lsoa,
        msoa,
        mechanisms.scenario_profile,
    )
    lsoa["threshold_stability_status"] = threshold_status
    model_results = _model_results(
        lsoa,
        accepted.handoff,
        accepted.lsoa_context,
        composition.housing_composition,
        composition.numeric_summaries,
        mechanism_profile,
    )
    spatial = (
        spatial_not_built_status()
        if geometry is None
        else build_spatial_summary(
            lsoa,
            geometry,
            permutations=999,
            seed=20260804,
        )
    )
    return {
        "lsoa_hidden_exposure_core": lsoa,
        "msoa_hidden_exposure_sensitivity": msoa,
        "lsoa_mechanism_profile": mechanism_profile,
        "lsoa_housing_composition": publish_housing_composition(composition),
        "lsoa_support_composition_diagnostics": composition.support_diagnostics,
        "lad_hidden_exposure_summary": build_lad_summary(lsoa),
        "archetype_hidden_exposure_summary": archetype,
        "mechanism_association_results": model_results,
        "classification_sensitivity_summary": sensitivity,
        "spatial_autocorrelation_summary": spatial,
    }


def _write_source_manifest(path: Path, receipts) -> str:
    return write_csv(path, build_source_manifest(receipts), "source_manifest")


def _write_registry_copies(run_dir: Path) -> dict[str, str]:
    hashes = {}
    qa = Path(run_dir) / "qa"
    for source, _, _ in REGISTRY_CONTRACTS:
        target = qa / source.name
        if target.exists():
            raise FileExistsError(f"registry target exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        hashes[target.relative_to(run_dir).as_posix()] = sha256_file(target)
    grouping_names = {
        "property_type_registry.csv",
        "built_form_registry.csv",
        "tenure_proxy_registry.csv",
        "epc_group_registry.csv",
        "construction_age_registry.csv",
        "fabric_registry.csv",
    }
    grouping_parts = []
    for source, _, _ in REGISTRY_CONTRACTS:
        if source.name not in grouping_names:
            continue
        frame = pd.read_csv(source, dtype="string", keep_default_na=False)
        frame.insert(0, "registry_source", source.name)
        grouping_parts.append(frame)
    housing_registry = pd.concat(grouping_parts, ignore_index=True).sort_values(
        ["registry_source", "source_value_normalized"], kind="mergesort"
    )
    housing_path = qa / "housing_group_registry.csv"
    hashes[housing_path.relative_to(run_dir).as_posix()] = write_csv(
        housing_path, housing_registry, "housing_group_registry"
    )
    return hashes


def _write_notes(run_dir: Path, run_id: str) -> dict[str, str]:
    notes = {
        "build_notes.md": (
            f"# WP5 candidate build\n\nRun: `{run_id}`\n\n"
            "Aggregate-only diagnostic output. The cost basis is a method-specific "
            "structural required-energy index, not an observed household bill.\n"
        ),
        "construct_interpretation.md": (
            "# Construct interpretation\n\nHidden fuel-price exposure is an LSOA "
            "statistical comparison, not a household diagnosis, statutory class, "
            "or national prevalence estimate; it is not causal evidence.\n"
        ),
        "official_statistics_limitations.md": (
            "# Official-statistics limitation\n\nThe modelled 2024 LILEE LSOA "
            "rate is highly uncertain and is used for broad patterns only; no exact "
            "LSOA ranking is published. It is temporally compared with a 2026 EPC snapshot.\n"
        ),
        "policy_visibility_boundary.md": (
            "# Policy boundary\n\nMetric divergence does not establish policy "
            "eligibility, priority, referral, allocation, delivery or a policy blind spot.\n"
        ),
        "wp6_manuscript_handoff.md": (
            "# WP6 handoff\n\nManuscript interpretation remains unauthorised "
            "until canonical WP5 acceptance. Intervention efficacy remains outside Paper 1.\n"
        ),
    }
    hashes = {}
    for name, text in notes.items():
        path = Path(run_dir) / "notes" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        hashes[path.relative_to(run_dir).as_posix()] = sha256_file(path)
    return hashes


def run_hidden_exposure_pipeline(
    inputs: HiddenExposureInputs,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    run_id: str = "",
    *,
    trusted_root: Path | None = None,
    geometry=None,
    geometry_file: Path | None = None,
) -> Path:
    _validate_run_id(run_id)
    root = trusted_root or getattr(inputs, "trusted_repo_root", None)
    if root is None:
        raise ValueError("trusted root is required")
    output = _trusted_output(output_root, root, create=True)
    final = output / f"run_{run_id}"
    if final.exists() or final.is_symlink():
        raise FileExistsError(f"candidate run already exists: {final}")
    lock, token = _acquire_lock(output)
    temporary = output / f".tmp_run_{run_id}_{uuid.uuid4().hex}"
    try:
        temporary.mkdir()
        accepted = load_accepted_inputs(inputs)
        source_receipts = accepted.receipts
        if geometry is None and geometry_file is not None:
            geometry_receipt = load_geometry_input_receipt(root, geometry_file)
            source_receipts = accepted.receipts + (geometry_receipt,)
            geometry = load_approved_geometry(
                geometry_file,
                expected_sha256=GEOMETRY_SHA256,
                layer=GEOMETRY_LAYER,
                lsoa_to_lad=accepted.lsoa_context[["lsoa21cd", "ladcd"]],
                expected_crs=GEOMETRY_CRS,
            )
        frames = build_candidate_frames(accepted, geometry=geometry)
        analytical_hashes = write_candidate_artifacts(temporary, frames)
        _write_source_manifest(temporary / "qa" / "source_manifest.csv", source_receipts)
        _write_registry_copies(temporary)
        write_csv(
            temporary / "qa" / "data_dictionary.csv",
            build_data_dictionary(frames),
            "data_dictionary",
        )
        _write_notes(temporary, run_id)
        production = run_hard_qa(
            frames,
            canonical=bool(source_receipts),
            run_dir=temporary,
            source_receipts=source_receipts,
        )
        if any(check.status == "FAIL" for check in production):
            raise HiddenExposurePipelineError("production hard QA failed")
        write_csv(temporary / "qa" / "qa_checks.csv", checks_frame(production), "qa_checks")
        production_summary = summarise_checks(production)
        write_csv(temporary / "qa" / "qa_summary.csv", production_summary, "qa_summary")
        independent = validate_independently(
            temporary,
            require_run_manifest=False,
            source_root=root,
            require_wp4_pointer=getattr(inputs, "canonical", True),
        )
        if any(check.status == "FAIL" for check in independent):
            raise HiddenExposurePipelineError("pre-manifest independent validation failed")
        write_csv(
            temporary / "qa" / "independent_validation_summary.csv",
            independent_checks_frame(independent),
            "independent_validation_summary",
        )
        qa_counts = {
            "production_PASS": sum(check.status == "PASS" for check in production),
            "production_WARN": sum(check.status == "WARN" for check in production),
            "production_FAIL": sum(check.status == "FAIL" for check in production),
            "independent_PASS": sum(check.status == "PASS" for check in independent),
            "independent_WARN": sum(check.status == "WARN" for check in independent),
            "independent_FAIL": sum(check.status == "FAIL" for check in independent),
        }
        write_run_manifest(
            temporary,
            run_id,
            analytical_hashes,
            qa_counts=qa_counts,
            command=f"python scripts/build_six_area_hidden_fuel_price_exposure.py --run-id {run_id}",
        )
        temporary.rename(final)
        assert_final_run_identity(final, run_id)
        final_checks = validate_independently(
            final,
            require_run_manifest=True,
            source_root=root,
            require_wp4_pointer=getattr(inputs, "canonical", True),
        )
        if any(check.status == "FAIL" for check in final_checks):
            shutil.rmtree(final)
            raise HiddenExposurePipelineError("final-tree independent validation failed")
        return final
    except BaseException:
        if temporary.exists() and temporary.is_dir() and not temporary.is_symlink():
            shutil.rmtree(temporary)
        raise
    finally:
        _release_lock(lock, token)


def promote_hidden_exposure_run(
    output_root: Path,
    run_id: str,
    *,
    trusted_root: Path,
) -> Path:
    _validate_run_id(run_id)
    output = _trusted_output(output_root, trusted_root, create=False)
    run = output / f"run_{run_id}"
    if not run.exists() or not run.is_dir() or run.is_symlink():
        raise FileNotFoundError(f"candidate run does not exist: {run}")
    manifest = run / "qa" / "run_manifest.json"
    if not manifest.is_file() or manifest.is_symlink():
        raise HiddenExposurePipelineError("candidate run manifest is missing or unsafe")
    checks = validate_independently(
        run,
        require_run_manifest=True,
        source_root=trusted_root,
    )
    if any(check.status == "FAIL" for check in checks):
        raise HiddenExposurePipelineError("candidate independent validation failed")
    output.mkdir(parents=True, exist_ok=True)
    lock, token = _acquire_lock(output)
    pointer = output / "canonical_run.json"
    if pointer.is_symlink():
        _release_lock(lock, token)
        raise HiddenExposurePipelineError("canonical pointer must not be a symbolic link")
    previous = pointer.read_bytes() if pointer.exists() else None
    temporary = pointer.with_name(f".{pointer.name}.{uuid.uuid4().hex}.tmp")
    try:
        payload = {
            "published_at_utc": datetime.now(timezone.utc).isoformat(),
            "qa_status": "PASS",
            "relative_path": run.name,
            "run_id": run_id,
            "run_manifest_sha256": sha256_file(manifest),
        }
        temporary.write_bytes(
            (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        )
        os.replace(temporary, pointer)
        observed = json.loads(pointer.read_text(encoding="utf-8"))
        if observed != payload or sha256_file(manifest) != payload["run_manifest_sha256"]:
            raise HiddenExposurePipelineError("post-pointer validation failed")
        post_checks = validate_independently(
            run,
            require_run_manifest=True,
            source_root=trusted_root,
        )
        if any(check.status == "FAIL" for check in post_checks):
            raise HiddenExposurePipelineError("post-pointer independent validation failed")
        return pointer
    except BaseException:
        if previous is None:
            if pointer.exists() and pointer.is_file() and not pointer.is_symlink():
                pointer.unlink()
        else:
            rollback = pointer.with_name(f".{pointer.name}.rollback.tmp")
            rollback.write_bytes(previous)
            os.replace(rollback, pointer)
        raise
    finally:
        if temporary.exists():
            temporary.unlink()
        _release_lock(lock, token)
