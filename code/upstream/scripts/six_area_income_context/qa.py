"""Hard QA gates and required diagnostics for Work Package 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import calibrate_one, numeric_reference_loss, tail_probability
from .config import (
    ALLOWED_UPRN_DERIVED_COLUMNS,
    BOUND_TOLERANCE,
    DEFAULT_FOUNDATION_MASTER,
    DEFAULT_FUEL_POVERTY,
    DEFAULT_IOD,
    DEFAULT_IOD_POPULATION,
    DEFAULT_MSOA_INCOME,
    EXACT_TAIL_TOLERANCE,
    EXTREME_SIGMA_LOWER,
    EXTREME_SIGMA_UPPER,
    FORBIDDEN_OUTPUT_COLUMN_TOKENS,
    INCOME_SCENARIOS,
    INDEPENDENT_LOSS_TOLERANCE,
    SAMPLE_FLAG_FIELDS,
    REPO_ROOT,
    SIGMA_LOWER,
    SIGMA_UPPER,
    GeographyExpectations,
)
from .inputs import (
    iod_deprivation_semantic_violations,
    iod_population_semantic_violations,
)


class PipelineQAFailure(RuntimeError):
    """Raised when a run has one or more hard QA failures."""


@dataclass(frozen=True)
class QACheck:
    check_id: str
    status: str
    actual: object
    expected: object
    notes: str


def _hard_check(
    check_id: str,
    passed: bool,
    actual: object,
    expected: object,
    notes: str,
) -> QACheck:
    return QACheck(
        check_id=check_id,
        status="PASS" if bool(passed) else "FAIL",
        actual=actual,
        expected=expected,
        notes=notes,
    )


def _warning_check(check_id: str, count: int, notes: str) -> QACheck:
    return QACheck(
        check_id=check_id,
        status="WARN" if count else "PASS",
        actual=int(count),
        expected=0,
        notes=notes,
    )


def _safe_columns(frame: pd.DataFrame) -> bool:
    lowered = [str(column).lower() for column in frame.columns]
    return not any(
        column not in ALLOWED_UPRN_DERIVED_COLUMNS and token in column
        for token in FORBIDDEN_OUTPUT_COLUMN_TOKENS
        for column in lowered
    )


def _bridge_provenance_contract(
    bridge: pd.DataFrame,
    context: pd.DataFrame,
) -> dict[str, int]:
    """Return bridge-to-context geography contract violations without raising."""
    geography_columns = (
        "source_lad_code",
        "ladcd",
        "lsoa21cd",
        "msoa21cd",
    )
    bridge_missing = sum(
        len(bridge) if column not in bridge else int(bridge[column].isna().sum())
        for column in geography_columns
    )
    context_missing = sum(
        len(context) if column not in context else int(context[column].isna().sum())
        for column in geography_columns
    )
    bridge_source_lad_mismatches = (
        int((~bridge["source_lad_code"].eq(bridge["ladcd"]).fillna(False)).sum())
        if {"source_lad_code", "ladcd"} <= set(bridge)
        else len(bridge)
    )
    mapping_unstable = 0
    mapping_mismatches = 0
    if bridge_missing or context_missing:
        mapping_mismatches = bridge_missing + context_missing
    else:
        bridge_mapping = bridge.loc[:, list(geography_columns)].drop_duplicates()
        context_mapping = context.loc[:, list(geography_columns)].drop_duplicates()
        mapping_unstable = int(
            bridge_mapping["lsoa21cd"].duplicated(keep=False).sum()
        )
        context_unstable = int(
            context_mapping["lsoa21cd"].duplicated(keep=False).sum()
        )
        mapping_unstable += context_unstable
        comparison = context_mapping.merge(
            bridge_mapping,
            on="lsoa21cd",
            how="outer",
            suffixes=("_context", "_bridge"),
            indicator=True,
        )
        mapping_mismatches = int(
            (
                (comparison["_merge"] != "both")
                | ~comparison["source_lad_code_context"].eq(
                    comparison["source_lad_code_bridge"]
                )
                | ~comparison["ladcd_context"].eq(comparison["ladcd_bridge"])
                | ~comparison["msoa21cd_context"].eq(
                    comparison["msoa21cd_bridge"]
                )
            ).sum()
        )
    official_columns = (
        "ladcd",
        "income_source_ladcd",
        "iod_source_ladcd",
        "fuel_poverty_source_ladcd",
    )
    official_source_lad_mismatches = sum(
        len(context)
        if column not in context or "source_lad_code" not in context
        else int(
            (~context[column].eq(context["source_lad_code"]).fillna(False)).sum()
        )
        for column in official_columns
    )
    return {
        "bridge_missing_geography_values": bridge_missing,
        "context_missing_geography_values": context_missing,
        "bridge_source_lad_mismatches": bridge_source_lad_mismatches,
        "unstable_lsoa_mappings": mapping_unstable,
        "bridge_context_lsoa_mapping_mismatches": mapping_mismatches,
        "official_source_lad_mismatches": official_source_lad_mismatches,
    }


def _sample_membership_contract(bridge: pd.DataFrame) -> dict[str, int]:
    """Return row-level sample-membership relationship violations."""
    return {
        "sample_valid10_outside_coverage": int(
            (bridge["sample_valid10"] & ~bridge["sample_coverage"]).sum()
        ),
        "sample_strict_uprn_outside_coverage": int(
            (
                bridge["sample_strict_uprn"]
                & ~bridge["sample_coverage"]
            ).sum()
        ),
        "sample_valid10_strict_uprn_mismatch": int(
            (
                bridge["sample_valid10_strict_uprn"]
                != (
                    bridge["sample_valid10"]
                    & bridge["sample_strict_uprn"]
                )
            ).sum()
        ),
    }


def _canonical_input_path_contract(
    input_paths: list[Path],
    repo_root: Path,
) -> tuple[bool, list[str], list[str]]:
    """Accept only the five canonical inputs at an exact relative/absolute path."""
    canonical_paths = (
        DEFAULT_FOUNDATION_MASTER,
        DEFAULT_MSOA_INCOME,
        DEFAULT_IOD,
        DEFAULT_IOD_POPULATION,
        DEFAULT_FUEL_POVERTY,
    )
    relative_paths = tuple(
        path.relative_to(REPO_ROOT).as_posix().casefold()
        for path in canonical_paths
    )
    allowed_absolute_paths = {
        str((repo_root / relative_path).resolve(strict=False)).replace("\\", "/").casefold(): relative_path
        for relative_path in relative_paths
    }
    allowed_relative_paths = set(relative_paths)
    canonical_input_paths = []
    for path in input_paths:
        candidate = Path(path)
        if candidate.is_absolute():
            normalized = str(candidate.resolve(strict=False)).replace("\\", "/").casefold()
            if normalized not in allowed_absolute_paths:
                return False, [str(item) for item in input_paths], list(relative_paths)
            canonical_input_paths.append(allowed_absolute_paths[normalized])
        else:
            normalized = candidate.as_posix().casefold()
            if normalized not in allowed_relative_paths:
                return False, [str(item) for item in input_paths], list(relative_paths)
            canonical_input_paths.append(normalized)
    valid = (
        len(canonical_input_paths) == len(relative_paths)
        and len(set(canonical_input_paths)) == len(relative_paths)
        and set(canonical_input_paths) == allowed_relative_paths
    )
    return valid, [str(item) for item in input_paths], list(relative_paths)


def join_qa_by_lad(bridge: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    """Return property and geography reconciliation counts by source LAD."""
    bridge_summary = (
        bridge.groupby("source_lad_code", sort=True)
        .agg(
            property_count=("property_id", "size"),
            sample_coverage=("sample_coverage", "sum"),
            sample_valid10=("sample_valid10", "sum"),
            sample_strict_uprn=("sample_strict_uprn", "sum"),
            sample_valid10_strict_uprn=("sample_valid10_strict_uprn", "sum"),
        )
        .reset_index()
    )
    context_summary = (
        context.groupby("source_lad_code", sort=True)
        .agg(
            lsoa_count=("lsoa21cd", "nunique"),
            msoa_count=("msoa21cd", "nunique"),
        )
        .reset_index()
    )
    output = bridge_summary.merge(
        context_summary,
        on="source_lad_code",
        how="outer",
        validate="one_to_one",
    )
    count_columns = [column for column in output if column != "source_lad_code"]
    output[count_columns] = output[count_columns].astype("int64")
    return output


def calibration_diagnostics(context: pd.DataFrame) -> pd.DataFrame:
    """Summarise calibration fit and sigma boundary diagnostics by LAD/scenario."""
    records = []
    for scenario in INCOME_SCENARIOS:
        prefix = f"income_dist_{scenario.name}_"
        for lad_code, group in context.groupby("source_lad_code", sort=True):
            errors = group[f"{prefix}tail_abs_error"].astype(float)
            sigmas = group[f"{prefix}sigma"].astype(float)
            records.append(
                {
                    "source_lad_code": lad_code,
                    "income_scenario": scenario.name,
                    "lsoa_count": len(group),
                    "exact_count": int(group[f"{prefix}tail_constraint_exact"].sum()),
                    "non_exact_count": int((~group[f"{prefix}tail_constraint_exact"]).sum()),
                    "unbounded_infeasible_count": int(
                        (~group[f"{prefix}unbounded_exact_solution_exists"]).sum()
                    ),
                    "tail_abs_error_mean": float(errors.mean()),
                    "tail_abs_error_median": float(errors.median()),
                    "tail_abs_error_p90": float(errors.quantile(0.90)),
                    "tail_abs_error_max": float(errors.max()),
                    "sigma_at_lower_bound_count": int(
                        group[f"{prefix}sigma_at_lower_bound"].sum()
                    ),
                    "sigma_at_upper_bound_count": int(
                        group[f"{prefix}sigma_at_upper_bound"].sum()
                    ),
                    "extreme_sigma_count": int(
                        ((sigmas <= EXTREME_SIGMA_LOWER) | (sigmas >= EXTREME_SIGMA_UPPER)).sum()
                    ),
                    "sigma_min": float(sigmas.min()),
                    "sigma_max": float(sigmas.max()),
                }
            )
    return pd.DataFrame(records)


def largest_tail_residuals(context: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return the largest tail residuals within each LAD and income scenario."""
    records = []
    for scenario in INCOME_SCENARIOS:
        prefix = f"income_dist_{scenario.name}_"
        for lad_code, group in context.groupby("source_lad_code", sort=True):
            selected = group.nlargest(top_n, f"{prefix}tail_abs_error")
            for rank, row in enumerate(selected.to_dict(orient="records"), start=1):
                records.append(
                    {
                        "source_lad_code": lad_code,
                        "income_scenario": scenario.name,
                        "residual_rank_within_lad_scenario": rank,
                        "lsoa21cd": row["lsoa21cd"],
                        "msoa21cd": row["msoa21cd"],
                        "iod_income_score": row["iod_income_score"],
                        "mean_income": row[f"income_dist_{scenario.name}_mean_income"],
                        "sigma": row[f"{prefix}sigma"],
                        "fitted_tail_probability": row[f"{prefix}tail_prob_under_22177"],
                        "tail_abs_error": row[f"{prefix}tail_abs_error"],
                        "sigma_at_lower_bound": row[f"{prefix}sigma_at_lower_bound"],
                        "sigma_at_upper_bound": row[f"{prefix}sigma_at_upper_bound"],
                    }
                )
    return pd.DataFrame(records)


def _income_contracts(
    context: pd.DataFrame,
) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    parameter_invalid = {}
    quantile_invalid = {}
    tail_invalid = {}
    optimum_invalid = {}
    targets = context["iod_income_score"].to_numpy(dtype=float)

    for scenario in INCOME_SCENARIOS:
        prefix = f"income_dist_{scenario.name}_"
        source_mean = context[scenario.source_column].to_numpy(dtype=float)
        mean_income = context[f"{prefix}mean_income"].to_numpy(dtype=float)
        mu = context[f"{prefix}mu"].to_numpy(dtype=float)
        sigma = context[f"{prefix}sigma"].to_numpy(dtype=float)
        reconstructed_mean = np.exp(mu + 0.5 * sigma**2)
        parameter_bad = (
            ~np.isfinite(mean_income)
            | ~np.isfinite(mu)
            | ~np.isfinite(sigma)
            | (mean_income <= 0)
            | (sigma < SIGMA_LOWER)
            | (sigma > SIGMA_UPPER)
            | ~np.isclose(mean_income, source_mean, rtol=0, atol=1e-10)
            | ~np.isclose(reconstructed_mean, source_mean, rtol=1e-12, atol=1e-8)
        )
        parameter_invalid[scenario.name] = int(parameter_bad.sum())

        quantile_columns = [f"{prefix}q{quantile}" for quantile in (10, 25, 50, 75, 90)]
        quantiles = context[quantile_columns].to_numpy(dtype=float)
        quantile_bad = (
            ~np.isfinite(quantiles).all(axis=1)
            | (quantiles <= 0).any(axis=1)
            | (np.diff(quantiles, axis=1) < 0).any(axis=1)
        )
        quantile_invalid[scenario.name] = int(quantile_bad.sum())

        fitted = context[f"{prefix}tail_prob_under_22177"].to_numpy(dtype=float)
        error = context[f"{prefix}tail_abs_error"].to_numpy(dtype=float)
        loss = context[f"{prefix}tail_loss"].to_numpy(dtype=float)
        exact = context[f"{prefix}tail_constraint_exact"].to_numpy(dtype=bool)
        lower_flag = context[f"{prefix}sigma_at_lower_bound"].to_numpy(dtype=bool)
        upper_flag = context[f"{prefix}sigma_at_upper_bound"].to_numpy(dtype=bool)
        recalculated = np.array(
            [tail_probability(mean, selected_sigma) for mean, selected_sigma in zip(mean_income, sigma)]
        )
        tail_bad = (
            ~np.isfinite(fitted)
            | ~np.isfinite(error)
            | ~np.isfinite(loss)
            | (fitted < 0)
            | (fitted > 1)
            | (error < 0)
            | (error > 1)
            | ~np.isclose(fitted, recalculated, rtol=0, atol=1e-12)
            | ~np.isclose(error, np.abs(fitted - targets), rtol=0, atol=1e-12)
            | ~np.isclose(loss, error**2, rtol=0, atol=1e-14)
            | (exact != (error <= EXACT_TAIL_TOLERANCE))
            | (lower_flag != (np.abs(sigma - SIGMA_LOWER) <= BOUND_TOLERANCE))
            | (upper_flag != (np.abs(sigma - SIGMA_UPPER) <= BOUND_TOLERANCE))
        )
        tail_invalid[scenario.name] = int(tail_bad.sum())

        reference_losses = np.array(
            [numeric_reference_loss(mean, target) for mean, target in zip(mean_income, targets)]
        )
        expected_sigma = np.array(
            [calibrate_one(mean, target)["sigma"] for mean, target in zip(mean_income, targets)],
            dtype=float,
        )
        optimum_bad = (
            (loss > reference_losses + INDEPENDENT_LOSS_TOLERANCE)
            | ~np.isclose(sigma, expected_sigma, rtol=0, atol=1e-12)
        )
        optimum_invalid[scenario.name] = int(optimum_bad.sum())

    return parameter_invalid, quantile_invalid, tail_invalid, optimum_invalid


def build_checks(
    *,
    bridge: pd.DataFrame,
    context: pd.DataFrame,
    input_paths: list[Path],
    expectations: GeographyExpectations,
    repo_root: Path = REPO_ROOT,
) -> list[QACheck]:
    """Build 20 hard checks and six scenario-level warning checks."""
    checks = []
    checks.append(_hard_check(
        "property_bridge_row_count", len(bridge) == expectations.property_rows,
        len(bridge), expectations.property_rows,
        "The bridge must preserve the canonical property denominator.",
    ))
    property_ids_valid = bridge["property_id"].notna().all() and bridge["property_id"].is_unique
    checks.append(_hard_check(
        "property_id_unique", property_ids_valid,
        {"missing": int(bridge["property_id"].isna().sum()), "duplicates": int(bridge["property_id"].duplicated().sum())},
        {"missing": 0, "duplicates": 0},
        "The pseudonymous canonical property key must be complete and unique.",
    ))
    actual_samples = {flag: int(bridge[flag].sum()) for flag in SAMPLE_FLAG_FIELDS}
    sample_relationship_violations = _sample_membership_contract(bridge)
    actual_sample_contract = {
        "counts": actual_samples,
        "relationship_violations": sample_relationship_violations,
    }
    expected_sample_contract = {
        "counts": dict(expectations.sample_counts),
        "relationship_violations": {
            key: 0 for key in sample_relationship_violations
        },
    }
    checks.append(_hard_check(
        "sample_counts_match",
        actual_sample_contract == expected_sample_contract,
        actual_sample_contract,
        expected_sample_contract,
        "All four locked sample denominators and row-level relationships must reconcile.",
    ))

    actual_lads = int(context["source_lad_code"].nunique())
    checks.append(_hard_check("lad_count", actual_lads == expectations.lad_count, actual_lads, expectations.lad_count, "The context layer must retain the expected LAD count."))
    actual_lsoas = int(context["lsoa21cd"].nunique())
    checks.append(_hard_check("lsoa_count", actual_lsoas == expectations.lsoa_count, actual_lsoas, expectations.lsoa_count, "The context layer must retain every canonical LSOA."))
    actual_msoas = int(context["msoa21cd"].nunique())
    checks.append(_hard_check("msoa_count", actual_msoas == expectations.msoa_count, actual_msoas, expectations.msoa_count, "The context layer must retain every canonical MSOA."))
    actual_lsoa_by_lad = context.groupby("source_lad_code")["lsoa21cd"].nunique().astype(int).to_dict()
    checks.append(_hard_check("lsoa_counts_by_lad", actual_lsoa_by_lad == dict(expectations.lsoa_by_lad), actual_lsoa_by_lad, dict(expectations.lsoa_by_lad), "LSOA coverage must reconcile separately for every LAD."))
    actual_msoa_by_lad = context.groupby("source_lad_code")["msoa21cd"].nunique().astype(int).to_dict()
    checks.append(_hard_check("msoa_counts_by_lad", actual_msoa_by_lad == dict(expectations.msoa_by_lad), actual_msoa_by_lad, dict(expectations.msoa_by_lad), "MSOA coverage must reconcile separately for every LAD."))
    context_key_valid = len(context) == expectations.lsoa_count and context["lsoa21cd"].notna().all() and context["lsoa21cd"].is_unique
    checks.append(_hard_check(
        "lsoa_context_key_unique", context_key_valid,
        {"rows": len(context), "missing": int(context["lsoa21cd"].isna().sum()), "duplicates": int(context["lsoa21cd"].duplicated().sum())},
        {"rows": expectations.lsoa_count, "missing": 0, "duplicates": 0},
        "The published context must be one complete row per LSOA.",
    ))

    official_columns = [
        "msoa_income_mean",
        "msoa_income_upper",
        "msoa_income_lower",
        "imd_score",
        "imd_rank",
        "imd_decile",
        "iod_income_score",
        "iod_income_rank",
        "iod_income_decile",
        "iod_total_population_file7",
        "iod_total_population",
        "iod_dependent_children",
        "iod_population_16_59",
        "iod_older_population",
        "iod_working_age_population",
        "official_fuel_poverty_rate",
        "fuel_poverty_households",
        "fuel_poverty_households_in_fuel_poverty",
    ]
    missing_official = {column: int(context[column].isna().sum()) for column in official_columns}
    official_semantic_violations = {
        **iod_deprivation_semantic_violations(context),
        **iod_population_semantic_violations(context),
    }
    actual_official_contract = {
        "missing_values": missing_official,
        "semantic_violations": official_semantic_violations,
    }
    expected_official_contract = {
        "missing_values": {column: 0 for column in official_columns},
        "semantic_violations": {
            key: 0 for key in official_semantic_violations
        },
    }
    checks.append(_hard_check(
        "official_joins_complete",
        actual_official_contract == expected_official_contract,
        actual_official_contract,
        expected_official_contract,
        "All official joins and IoD field scales must be complete and internally consistent.",
    ))
    lad_provenance = _bridge_provenance_contract(bridge, context)
    checks.append(_hard_check(
        "source_lad_codes_consistent",
        not any(lad_provenance.values()),
        lad_provenance,
        {key: 0 for key in lad_provenance},
        "Bridge and official-source LAD codes must reconcile to stable LSOA geography.",
    ))
    population_mismatch = int((context["iod_total_population"] != context["iod_total_population_file7"]).sum())
    checks.append(_hard_check("iod_population_sources_agree", population_mismatch == 0, population_mismatch, 0, "The two IoD population fields must agree exactly."))
    reconstructed_rate = context["fuel_poverty_households_in_fuel_poverty"] / context["fuel_poverty_households"]
    fuel_rate_bad = ((context["fuel_poverty_households"] <= 0) | (context["fuel_poverty_households_in_fuel_poverty"] < 0) | (context["fuel_poverty_households_in_fuel_poverty"] > context["fuel_poverty_households"]) | ~context["official_fuel_poverty_rate"].between(0, 1) | ~np.isclose(reconstructed_rate, context["official_fuel_poverty_rate"], rtol=0, atol=1e-10))
    checks.append(_hard_check("fuel_poverty_rate_reconstructs", not fuel_rate_bad.any(), int(fuel_rate_bad.sum()), 0, "Official rates must reconstruct from household counts."))

    anchors = context[["msoa_income_mean", "msoa_income_upper", "msoa_income_lower"]].to_numpy(dtype=float)
    anchor_bad = (~np.isfinite(anchors).all(axis=1) | (anchors <= 0).any(axis=1) | (anchors[:, 1] < anchors[:, 0]) | (anchors[:, 0] < anchors[:, 2]))
    checks.append(_hard_check("income_anchor_contract", not anchor_bad.any(), int(anchor_bad.sum()), 0, "Every LSOA needs positive finite upper >= mean >= lower anchors."))
    parameter_invalid, quantile_invalid, tail_invalid, optimum_invalid = _income_contracts(context)
    expected_no_invalid = {scenario.name: 0 for scenario in INCOME_SCENARIOS}
    checks.append(_hard_check("income_parameter_contract", not any(parameter_invalid.values()), parameter_invalid, expected_no_invalid, "Fixed means, finite mu, and bounded finite sigma must reconcile."))
    checks.append(_hard_check("income_quantile_contract", not any(quantile_invalid.values()), quantile_invalid, expected_no_invalid, "All five income quantiles must be positive and monotone."))
    checks.append(_hard_check("tail_probability_and_residual_contract", not any(tail_invalid.values()), tail_invalid, expected_no_invalid, "Fitted tails, residuals, loss, exact flags, and bound flags must reconcile."))
    checks.append(_hard_check("analytic_global_minimum_contract", not any(optimum_invalid.values()), optimum_invalid, expected_no_invalid, "Selected loss must match the independent bounded reference and lower-sigma tie."))

    safe_outputs = _safe_columns(bridge) and _safe_columns(context)
    checks.append(_hard_check(
        "privacy_safe_output_columns", safe_outputs,
        sorted({str(column) for frame in (bridge, context) for column in frame.columns if (str(column).lower() not in ALLOWED_UPRN_DERIVED_COLUMNS and any(token in str(column).lower() for token in FORBIDDEN_OUTPUT_COLUMN_TOKENS))}),
        [], "Published fields must exclude direct identifiers and intervention concepts.",
    ))
    input_boundary_valid, actual_paths, expected_paths = _canonical_input_path_contract(
        input_paths,
        Path(repo_root),
    )
    checks.append(_hard_check(
        "canonical_input_path_boundary",
        input_boundary_valid,
        actual_paths,
        expected_paths,
        "Only the five canonical inputs at their exact paths are allowed.",
    ))

    for scenario in INCOME_SCENARIOS:
        prefix = f"income_dist_{scenario.name}_"
        non_exact_count = int((~context[f"{prefix}tail_constraint_exact"]).sum())
        checks.append(_warning_check(f"{scenario.name}_non_exact_tail_targets", non_exact_count, "Non-exact soft-target recovery is retained and reported."))
        sigma = context[f"{prefix}sigma"].to_numpy(dtype=float)
        bound_count = int(context[f"{prefix}sigma_at_lower_bound"].sum() + context[f"{prefix}sigma_at_upper_bound"].sum())
        extreme_count = int(((sigma <= EXTREME_SIGMA_LOWER) | (sigma >= EXTREME_SIGMA_UPPER)).sum())
        checks.append(_warning_check(f"{scenario.name}_sigma_bound_hits", bound_count, "Bound hits are retained; descriptive extreme-sigma count=" + str(extreme_count) + "."))

    return checks


def qa_frame(checks: list[QACheck]) -> pd.DataFrame:
    """Return checks in a stable tabular form for persisted QA outputs."""
    return pd.DataFrame(
        [asdict(check) for check in checks],
        columns=["check_id", "status", "actual", "expected", "notes"],
    )


def qa_summary(checks: list[QACheck]) -> dict[str, int]:
    """Count PASS, WARN, and FAIL checks, rejecting unknown statuses."""
    summary = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for check in checks:
        if check.status not in summary:
            raise ValueError(f"Unsupported QA status: {check.status}")
        summary[check.status] += 1
    return summary
