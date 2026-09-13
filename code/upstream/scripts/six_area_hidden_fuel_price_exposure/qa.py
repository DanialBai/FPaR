"""Production QA and explicit limitation warnings for aggregate WP5 outputs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Mapping

import numpy as np
import pandas as pd

from .artifacts import (
    CSV_ONLY_ARTIFACTS,
    PAIR_ARTIFACTS,
    assert_public_schema,
)
from .config import (
    AGGREGATE_ARTIFACTS,
    BLOCK_NAMES,
    CANONICAL_EXPECTATIONS,
    COMPOSITION_REFERENCE_CATEGORIES,
    FORBIDDEN_RANK_FIELDS,
    LSOA_CORE_OUTPUT_COLUMNS,
    PUBLIC_CELL_MINIMUM,
    REGISTRY_CONTRACTS,
)
from .groupings import GroupingRegistries
from .sensitivities import validate_sensitivity_registry
from .support import BOUNDED_SUPPORT, HIGH_SUPPORT, NOT_ASSESSABLE


@dataclass(frozen=True)
class QACheck:
    check_id: str
    status: str
    actual: str
    expected: str
    message: str


def _result(
    check_id: str,
    status: str,
    actual: object,
    expected: object,
    message: str,
) -> QACheck:
    return QACheck(check_id, status, str(actual), str(expected), message)


def _check(
    check_id: str, passed: bool, actual: object, expected: object, message: str
) -> QACheck:
    return _result(check_id, "PASS" if passed else "FAIL", actual, expected, message)


def _warning(check_id: str, actual: object, message: str) -> QACheck:
    return _result(check_id, "WARN", actual, "review_and_disclose", message)


def _scope_columns(frames: Mapping[str, pd.DataFrame]) -> list[str]:
    forbidden = re.compile(
        r"(?:^|_)(?:policy_priority|policy_blind_spot|intervention|retrofit|heat_pump|de_risking)(?:_|$)",
        re.IGNORECASE,
    )
    return sorted(
        f"{name}.{column}"
        for name, frame in frames.items()
        for column in frame.columns
        if forbidden.search(str(column))
    )


def _nullable_boolean(series: pd.Series) -> pd.Series:
    if str(series.dtype) in {"bool", "boolean"}:
        return series.astype("boolean")
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "": pd.NA,
        "nan": pd.NA,
        "<na>": pd.NA,
    }
    result = series.astype("string").str.strip().str.casefold().map(mapping)
    unknown = series.loc[result.isna() & series.notna()]
    if not unknown.empty:
        raise ValueError(f"unparseable boolean values: {sorted(unknown.astype(str).unique())}")
    return result.astype("boolean")


def _max_abs(left, right) -> float:
    difference = np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))
    return float(np.nanmax(difference)) if difference.size else 0.0


def _construct_diagnostics(frame: pd.DataFrame) -> tuple[bool, float, int, int]:
    numeric_columns = (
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
    )
    boolean_columns = (
        "high_future_risk",
        "not_high_official_fuel_poverty",
        "low_official_fuel_poverty",
        "hidden_fuel_price_exposure_broad",
        "hidden_fuel_price_exposure_strict",
    )
    required = {
        "ladcd",
        "core_eligible_share_of_coverage",
        "mean_property_FPaR_P90_core_eligible",
        "official_fuel_poverty_rate_2024",
        *numeric_columns,
        *boolean_columns,
    }
    if not required <= set(frame):
        return False, float("inf"), len(required - set(frame)), 0
    maximum = 0.0
    mismatches = 0
    nonpositive_iqrs = 0
    assessable = pd.to_numeric(
        frame["core_eligible_share_of_coverage"], errors="coerce"
    ).ge(0.50)
    for _, index in frame.loc[assessable].groupby("ladcd", sort=True).groups.items():
        risk = pd.to_numeric(
            frame.loc[index, "mean_property_FPaR_P90_core_eligible"], errors="coerce"
        ).to_numpy(dtype=float)
        official = pd.to_numeric(
            frame.loc[index, "official_fuel_poverty_rate_2024"], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.isfinite(risk).all() or not np.isfinite(official).all():
            return False, float("inf"), len(index), nonpositive_iqrs
        log_risk = np.log1p(risk)
        risk_q25, risk_q75 = np.quantile(risk, [0.25, 0.75], method="linear")
        log_q25, log_q75 = np.quantile(log_risk, [0.25, 0.75], method="linear")
        fp_q25, fp_q75 = np.quantile(official, [0.25, 0.75], method="linear")
        risk_iqr = float(risk_q75 - risk_q25)
        log_iqr = float(log_q75 - log_q25)
        fp_iqr = float(fp_q75 - fp_q25)
        if min(risk_iqr, log_iqr, fp_iqr) <= 0:
            nonpositive_iqrs += 1
            continue
        z_risk = (log_risk - np.median(log_risk)) / log_iqr
        z_fp = (official - np.median(official)) / fp_iqr
        risk_margin = (risk - risk_q75) / risk_iqr
        broad_margin = (fp_q75 - official) / fp_iqr
        strict_margin = (fp_q25 - official) / fp_iqr
        expected_numeric = {
            "robust_risk_scale": z_risk,
            "robust_official_visibility_scale": z_fp,
            "robust_visibility_misalignment": z_risk - z_fp,
            "risk_P75_threshold": np.repeat(risk_q75, len(index)),
            "official_FP_P25_threshold": np.repeat(fp_q25, len(index)),
            "official_FP_P75_threshold": np.repeat(fp_q75, len(index)),
            "risk_margin_P75": risk_margin,
            "not_high_fp_margin_P75": broad_margin,
            "strict_low_fp_margin_P25": strict_margin,
            "joint_not_high_margin": np.minimum(risk_margin, broad_margin),
            "joint_strict_margin": np.minimum(risk_margin, strict_margin),
        }
        for column, expected in expected_numeric.items():
            observed = pd.to_numeric(frame.loc[index, column], errors="coerce")
            if observed.isna().any():
                mismatches += int(observed.isna().sum())
            else:
                maximum = max(maximum, _max_abs(observed, expected))
        high = risk >= risk_q75
        not_high = official < fp_q75
        low = official <= fp_q25
        expected_boolean = {
            "high_future_risk": high,
            "not_high_official_fuel_poverty": not_high,
            "low_official_fuel_poverty": low,
            "hidden_fuel_price_exposure_broad": high & not_high,
            "hidden_fuel_price_exposure_strict": high & low,
        }
        for column, expected in expected_boolean.items():
            observed = _nullable_boolean(frame.loc[index, column])
            mismatches += int((observed.astype(bool).to_numpy() != expected).sum())
    not_assessable = ~assessable
    derived = [*numeric_columns, *boolean_columns]
    mismatches += int((~frame.loc[not_assessable, derived].isna()).sum().sum())
    return (
        nonpositive_iqrs == 0 and mismatches == 0 and maximum <= 1e-10,
        maximum,
        mismatches,
        nonpositive_iqrs,
    )


def _official_diagnostics(frame: pd.DataFrame) -> tuple[bool, float, int]:
    required = {
        "official_fuel_poverty_rate_2024",
        "official_fuel_poverty_households_2024",
        "official_fuel_poor_households_2024",
    }
    if not required <= set(frame):
        return False, float("inf"), len(required - set(frame))
    households = pd.to_numeric(
        frame["official_fuel_poverty_households_2024"], errors="coerce"
    )
    poor = pd.to_numeric(frame["official_fuel_poor_households_2024"], errors="coerce")
    rate = pd.to_numeric(frame["official_fuel_poverty_rate_2024"], errors="coerce")
    invalid = (
        households.isna()
        | poor.isna()
        | rate.isna()
        | ~np.isfinite(households)
        | ~np.isfinite(poor)
        | ~np.isfinite(rate)
        | households.le(0)
        | poor.lt(0)
        | poor.gt(households)
        | ~rate.between(0, 1)
        | ~np.isclose(households, np.round(households), rtol=0.0, atol=1e-9)
        | ~np.isclose(poor, np.round(poor), rtol=0.0, atol=1e-9)
    )
    reconstructed = poor / households
    maximum = _max_abs(rate, reconstructed)
    return not invalid.any() and maximum <= 1e-10, maximum, int(invalid.sum())


def _composition_checks(
    composition: pd.DataFrame, diagnostics: pd.DataFrame
) -> list[QACheck]:
    checks: list[QACheck] = []
    categorical = composition.loc[
        composition.get("summary_type", pd.Series("categorical_share", index=composition.index))
        .astype(str)
        .eq("categorical_share")
    ].copy()
    required = {
        "lsoa21cd",
        "population",
        "dimension",
        "group_value",
        "property_count",
        "population_property_count",
        "share",
    }
    schema_ok = required <= set(categorical) and not categorical.empty
    checks.append(
        _check(
            "composition_schema",
            schema_ok,
            sorted(set(categorical) - required),
            "registered categorical composition schema",
            "categorical housing composition is present",
        )
    )
    if not schema_ok:
        return checks
    duplicate = categorical.duplicated(
        ["lsoa21cd", "population", "dimension", "group_value"]
    )
    counts = pd.to_numeric(categorical["property_count"], errors="coerce")
    denominators = pd.to_numeric(
        categorical["population_property_count"], errors="coerce"
    )
    shares = pd.to_numeric(categorical["share"], errors="coerce")
    identities = ["lsoa21cd", "population", "dimension"]
    totals = categorical.assign(_share=shares, _count=counts).groupby(
        identities, sort=True
    ).agg(share_sum=("_share", "sum"), count_sum=("_count", "sum"))
    denominator_unique = categorical.groupby(identities, sort=True)[
        "population_property_count"
    ].nunique()
    expected_denominator = categorical.groupby(identities, sort=True)[
        "population_property_count"
    ].first()
    maximum = max(
        _max_abs(totals["share_sum"], 1.0),
        _max_abs(totals["count_sum"], expected_denominator),
        _max_abs(shares, counts / denominators),
    )
    checks.append(
        _check(
            "composition_share_reconciliation",
            not duplicate.any()
            and counts.notna().all()
            and denominators.notna().all()
            and (counts >= 0).all()
            and (denominators > 0).all()
            and denominator_unique.eq(1).all()
            and maximum <= 1e-10,
            f"duplicates={int(duplicate.sum())}; max_abs={maximum}",
            "duplicates=0; max_abs<=1e-10",
            "composition counts and shares reconcile",
        )
    )
    registries = GroupingRegistries.default()
    allowed = {
        "property_type": set(registries.property_type.values()),
        "built_form": set(registries.built_form.values()),
        "tenure_proxy": set(registries.tenure_proxy.values()),
        "epc_band": set(registries.epc_band.values()),
        "construction_age": set(registries.construction_age.values()),
        "wall_efficiency": set(registries.fabric.values()),
        "roof_efficiency": set(registries.fabric.values()),
        "window_efficiency": set(registries.fabric.values()),
        "floor_efficiency": set(registries.fabric.values()),
    }
    unknown = []
    for dimension, values in allowed.items():
        observed = set(
            categorical.loc[categorical["dimension"].eq(dimension), "group_value"].astype(str)
        )
        unknown.extend(f"{dimension}:{value}" for value in sorted(observed - values))
        reference = str(COMPOSITION_REFERENCE_CATEGORIES[dimension])
        if reference not in observed:
            unknown.append(f"{dimension}:missing_reference:{reference}")
    language = categorical[["dimension", "group_value"]].astype(str).agg(" ".join, axis=1)
    prohibited = language.str.contains(r"heritage|leasehold|legal tenure", case=False, regex=True)
    checks.append(
        _check(
            "composition_registry_and_language",
            not unknown and not prohibited.any(),
            {"unknown": unknown, "prohibited_rows": int(prohibited.sum())},
            "registered groups and proxy-safe language",
            "harmonised groups respect reviewed meaning",
        )
    )

    numeric = composition.loc[
        composition.get("summary_type", pd.Series("", index=composition.index))
        .astype(str)
        .eq("numeric_stock_summary")
    ]
    if not numeric.empty:
        numeric_count = pd.to_numeric(numeric["nonmissing_property_count"], errors="coerce")
        numeric_missing = pd.to_numeric(numeric["missing_property_count"], errors="coerce")
        numeric_population = pd.to_numeric(
            numeric["population_property_count"], errors="coerce"
        )
        checks.append(
            _check(
                "numeric_stock_denominators",
                numeric_count.notna().all()
                and numeric_missing.notna().all()
                and np.allclose(
                    numeric_count + numeric_missing,
                    numeric_population,
                    rtol=0.0,
                    atol=0.0,
                ),
                int((numeric_count + numeric_missing != numeric_population).sum()),
                0,
                "numeric stock missingness remains explicit",
            )
        )

    diag_required = {
        "lsoa21cd",
        "dimension",
        "group_value",
        "core_share",
        "coverage_share",
        "core_minus_coverage_share",
        "standardised_difference",
    }
    diag_ok = diag_required <= set(diagnostics)
    maximum_diag = float("inf")
    if diag_ok:
        pivot = categorical.pivot_table(
            index=["lsoa21cd", "msoa21cd", "ladcd", "ladnm", "dimension", "group_value"],
            columns="population",
            values="share",
            aggfunc="first",
            fill_value=0.0,
        ).reset_index()
        pivot.columns.name = None
        for population in ("coverage", "core"):
            if population not in pivot:
                pivot[population] = 0.0
        expected = pivot.rename(columns={"coverage": "coverage_share", "core": "core_share"})
        expected["core_minus_coverage_share"] = expected["core_share"] - expected["coverage_share"]
        pooled = np.sqrt(
            (
                expected["core_share"] * (1 - expected["core_share"])
                + expected["coverage_share"] * (1 - expected["coverage_share"])
            )
            / 2.0
        )
        expected["standardised_difference"] = np.where(
            pooled > 0,
            expected["core_minus_coverage_share"] / pooled,
            0.0,
        )
        keys = ["lsoa21cd", "msoa21cd", "ladcd", "ladnm", "dimension", "group_value"]
        joined = expected.merge(diagnostics, on=keys, suffixes=("_expected", "_observed"), validate="one_to_one")
        maximum_diag = max(
            _max_abs(joined[f"{column}_expected"], joined[f"{column}_observed"])
            for column in (
                "core_share",
                "coverage_share",
                "core_minus_coverage_share",
                "standardised_difference",
            )
        )
        diag_ok = len(joined) == len(expected) == len(diagnostics) and maximum_diag <= 1e-10
    checks.append(
        _check(
            "support_composition_reconstruction",
            diag_ok,
            maximum_diag,
            "<=1e-10",
            "core-versus-coverage composition diagnostics reconstruct",
        )
    )
    return checks


def _aggregate_reconciliation(
    lsoa: pd.DataFrame,
    msoa: pd.DataFrame,
    lad: pd.DataFrame,
) -> list[QACheck]:
    checks: list[QACheck] = []
    msoa_unique = "msoa21cd" in msoa and msoa["msoa21cd"].notna().all() and msoa["msoa21cd"].is_unique
    expected_msoa = (
        lsoa.assign(
            _risk_sum=lsoa["mean_property_FPaR_P90_core_eligible"]
            * lsoa["core_risk_eligible_count"]
        )
        .groupby(["msoa21cd", "ladcd", "ladnm"], sort=True, as_index=False)
        .agg(
            official_fuel_poverty_households_2024=("official_fuel_poverty_households_2024", "sum"),
            official_fuel_poor_households_2024=("official_fuel_poor_households_2024", "sum"),
            coverage_property_count=("coverage_property_count", "sum"),
            core_risk_eligible_count=("core_risk_eligible_count", "sum"),
            constituent_lsoa_count=("lsoa21cd", "size"),
            _risk_sum=("_risk_sum", "sum"),
        )
    )
    expected_msoa["official_fuel_poverty_rate_2024"] = (
        expected_msoa["official_fuel_poor_households_2024"]
        / expected_msoa["official_fuel_poverty_households_2024"]
    )
    expected_msoa["mean_property_FPaR_P90_core_eligible"] = (
        expected_msoa["_risk_sum"] / expected_msoa["core_risk_eligible_count"]
    )
    compare_columns = [
        "official_fuel_poverty_households_2024",
        "official_fuel_poor_households_2024",
        "coverage_property_count",
        "core_risk_eligible_count",
        "constituent_lsoa_count",
        "official_fuel_poverty_rate_2024",
        "mean_property_FPaR_P90_core_eligible",
    ]
    msoa_difference = float("inf")
    if msoa_unique and set(expected_msoa["msoa21cd"]) == set(msoa["msoa21cd"]):
        joined = expected_msoa.merge(msoa, on=["msoa21cd", "ladcd", "ladnm"], suffixes=("_expected", "_observed"), validate="one_to_one")
        msoa_difference = max(
            _max_abs(joined[f"{column}_expected"], joined[f"{column}_observed"])
            for column in compare_columns
        )
    checks.append(
        _check(
            "msoa_aggregation_reconstruction",
            msoa_unique and msoa_difference <= 1e-10,
            msoa_difference,
            "<=1e-10",
            "MSOA official rates and property-weighted risk reconstruct",
        )
    )
    msoa_construct_ok, maximum, mismatches, iqrs = _construct_diagnostics(msoa)
    checks.append(
        _check(
            "msoa_construct_reconstruction",
            msoa_construct_ok,
            f"max_abs={maximum}; mismatches={mismatches}; nonpositive_iqrs={iqrs}",
            "max_abs<=1e-10; mismatches=0; nonpositive_iqrs=0",
            "MSOA sensitivity uses the same declared construct mathematics",
        )
    )

    lad_unique = "ladcd" in lad and lad["ladcd"].notna().all() and lad["ladcd"].is_unique
    expected_lad_rows = []
    for (ladcd, ladnm), group in lsoa.groupby(["ladcd", "ladnm"], sort=True):
        broad = _nullable_boolean(group["hidden_fuel_price_exposure_broad"]).fillna(False)
        strict = _nullable_boolean(group["hidden_fuel_price_exposure_strict"]).fillna(False)
        expected_lad_rows.append(
            {
                "ladcd": ladcd,
                "ladnm": ladnm,
                "lsoa_count": len(group),
                "high_support_lsoa_count": int(group["hidden_exposure_assessability_status"].eq(HIGH_SUPPORT).sum()),
                "bounded_support_lsoa_count": int(group["hidden_exposure_assessability_status"].eq(BOUNDED_SUPPORT).sum()),
                "not_assessable_lsoa_count": int(group["hidden_exposure_assessability_status"].eq(NOT_ASSESSABLE).sum()),
                "broad_hidden_exposure_lsoa_count": int(broad.sum()),
                "strict_hidden_exposure_lsoa_count": int(strict.sum()),
                "official_households_located_in_broad_lsoas": float(group.loc[broad.to_numpy(dtype=bool), "official_fuel_poverty_households_2024"].sum()),
                "official_households_located_in_strict_lsoas": float(group.loc[strict.to_numpy(dtype=bool), "official_fuel_poverty_households_2024"].sum()),
                "coverage_properties_located_in_broad_lsoas": int(group.loc[broad.to_numpy(dtype=bool), "coverage_property_count"].sum()),
                "core_properties_located_in_broad_lsoas": int(group.loc[broad.to_numpy(dtype=bool), "core_risk_eligible_count"].sum()),
            }
        )
    expected_lad = pd.DataFrame(expected_lad_rows)
    lad_difference = float("inf")
    if lad_unique and set(expected_lad["ladcd"]) == set(lad["ladcd"]):
        joined = expected_lad.merge(lad, on=["ladcd", "ladnm"], suffixes=("_expected", "_observed"), validate="one_to_one")
        columns = [column for column in expected_lad if column not in {"ladcd", "ladnm"}]
        lad_difference = max(
            _max_abs(joined[f"{column}_expected"], joined[f"{column}_observed"])
            for column in columns
        )
    checks.append(
        _check(
            "lad_summary_reconstruction",
            lad_unique and lad_difference <= 1e-10,
            lad_difference,
            "<=1e-10",
            "LAD support and located-in-area counts reconstruct",
        )
    )
    return checks


def _sensitivity_checks(frame: pd.DataFrame, lsoa_count: int) -> list[QACheck]:
    checks: list[QACheck] = []
    registry = validate_sensitivity_registry()
    expected = set(registry["sensitivity_id"].astype(str))
    observed = set(frame.get("sensitivity_id", pd.Series(dtype=str)).astype(str))
    unique = "sensitivity_id" in frame and frame["sensitivity_id"].notna().all() and frame["sensitivity_id"].is_unique
    family_map = registry.set_index("sensitivity_id")["family"].to_dict()
    family_mismatch = 0
    if unique:
        family_mismatch = int(
            sum(
                str(row.sensitivity_family) != str(family_map.get(str(row.sensitivity_id)))
                for row in frame.itertuples(index=False)
            )
        )
    checks.append(
        _check(
            "sensitivity_registry_completeness",
            unique and observed == expected and family_mismatch == 0 and frame["qa_status"].astype(str).eq("PASS").all(),
            {"missing": sorted(expected - observed), "extra": sorted(observed - expected), "family_mismatch": family_mismatch},
            "complete reviewed registry with PASS rows",
            "every one-factor sensitivity is present exactly once",
        )
    )
    invalid = 0
    for row in frame.itertuples(index=False):
        for column in ("reference_denominator", "comparison_denominator"):
            value = getattr(row, column)
            if pd.isna(value) or float(value) < 0 or not np.isclose(float(value), round(float(value))):
                invalid += 1
        for column in ("broad_jaccard", "strict_jaccard"):
            value = getattr(row, column)
            if not pd.isna(value) and not 0 <= float(value) <= 1:
                invalid += 1
        if str(getattr(row, "comparison_status")) == "class_comparison_available":
            for column in ("broad_transition_counts", "strict_transition_counts"):
                try:
                    payload = json.loads(str(getattr(row, column)))
                    keys = {"stays_out", "enters", "leaves", "stays_in", "not_comparable"}
                    if set(payload) != keys or any(int(payload[key]) < 0 for key in keys):
                        invalid += 1
                    if sum(int(payload[key]) for key in keys) != int(lsoa_count):
                        invalid += 1
                except (TypeError, ValueError, json.JSONDecodeError):
                    invalid += 1
    checks.append(
        _check(
            "sensitivity_denominator_transition_contract",
            invalid == 0,
            invalid,
            0,
            "sensitivity denominators, Jaccard values and transitions are coherent",
        )
    )
    return checks


def _descriptive_profile_checks(
    frame: pd.DataFrame, *, canonical: bool
) -> list[QACheck]:
    checks: list[QACheck] = []
    metadata_columns = {
        "registered_profile_variables_json",
        "registered_profile_blocks_json",
        "registered_profile_scopes_json",
        "registered_profile_lad_count",
        "registered_profile_bootstrap_draws",
    }
    profile_columns = {
        "model_id",
        "model_family",
        "model_role",
        "model_status",
        "coefficient",
        "ci_low",
        "ci_high",
        "bootstrap_draws",
        "bootstrap_successful_draws",
        "bootstrap_failed_draws",
        "profile_scope",
        "profile_level",
        "profile_ladcd",
        "profile_ladnm",
        "profile_variable",
        "profile_block_id",
        "profile_visibility_column",
        "profile_member_column",
        "standardisation",
        "standardisation_median",
        "standardisation_iqr",
        "standardised_mean_difference",
        "member_count",
        "comparator_count",
        "member_mean",
        "member_q25",
        "member_median",
        "member_q75",
        "member_iqr",
        "comparator_mean",
        "comparator_q25",
        "comparator_median",
        "comparator_q75",
        "comparator_iqr",
        "profile_lad_count",
    }
    metadata_ok = metadata_columns <= set(frame)
    profiles = frame.loc[
        frame.get("model_family", pd.Series(index=frame.index, dtype=str))
        .astype(str)
        .eq("descriptive_class_comparator_profile")
    ].copy()
    variables: list[str] = []
    blocks: dict[str, list[str]] = {}
    scopes: dict[str, dict[str, str]] = {}
    lad_count = 0
    registered_draws = 0
    if metadata_ok:
        metadata_ok = all(
            frame[column].nunique(dropna=False) == 1 for column in metadata_columns
        )
    if metadata_ok:
        try:
            variables = [
                str(value)
                for value in json.loads(
                    str(frame["registered_profile_variables_json"].iloc[0])
                )
            ]
            blocks = {
                str(key): [str(value) for value in values]
                for key, values in json.loads(
                    str(frame["registered_profile_blocks_json"].iloc[0])
                ).items()
            }
            scopes = {
                str(key): {
                    "visibility_col": str(value["visibility_col"]),
                    "member_col": str(value["member_col"]),
                }
                for key, value in json.loads(
                    str(frame["registered_profile_scopes_json"].iloc[0])
                ).items()
            }
            lad_count = int(frame["registered_profile_lad_count"].iloc[0])
            registered_draws = int(
                frame["registered_profile_bootstrap_draws"].iloc[0]
            )
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            metadata_ok = False
    flattened = [value for values in blocks.values() for value in values]
    metadata_ok = (
        metadata_ok
        and bool(variables)
        and len(variables) == len(set(variables))
        and variables == flattened
        and bool(scopes)
        and lad_count > 0
        and registered_draws > 0
    )
    if canonical:
        metadata_ok = (
            metadata_ok
            and set(scopes)
            == {"broad_not_high_official_fp", "strict_low_official_fp"}
            and lad_count == CANONICAL_EXPECTATIONS.lads
            and registered_draws == 1000
        )

    completeness_ok = metadata_ok and profile_columns <= set(profiles)
    duplicate_count = 0
    invalid_groups = 0
    if completeness_ok:
        keys = [
            "profile_scope",
            "profile_variable",
            "profile_level",
            "profile_ladcd",
        ]
        duplicate_count = int(profiles.duplicated(keys).sum())
        completeness_ok = duplicate_count == 0
        expected_blocks = {
            variable: block_id
            for block_id, block_variables in blocks.items()
            for variable in block_variables
        }
        completeness_ok = completeness_ok and set(
            profiles["profile_scope"].astype(str)
        ) == set(scopes)
        completeness_ok = completeness_ok and set(
            profiles["profile_variable"].astype(str)
        ) == set(variables)
        completeness_ok = completeness_ok and profiles["profile_variable"].map(
            expected_blocks
        ).astype(str).equals(profiles["profile_block_id"].astype(str))
        for scope, spec in scopes.items():
            for variable in variables:
                selected = profiles.loc[
                    profiles["profile_scope"].astype(str).eq(scope)
                    & profiles["profile_variable"].astype(str).eq(variable)
                ]
                equal = selected.loc[selected["profile_level"].astype(str).eq("equal_lad")]
                lads = selected.loc[selected["profile_level"].astype(str).eq("lad")]
                valid = (
                    len(equal) == 1
                    and len(lads) == lad_count
                    and lads["profile_ladcd"].astype(str).nunique() == lad_count
                    and str(equal["profile_ladcd"].iloc[0]) == "__equal_lad__"
                    and selected["profile_visibility_column"].astype(str).eq(
                        spec["visibility_col"]
                    ).all()
                    and selected["profile_member_column"].astype(str).eq(
                        spec["member_col"]
                    ).all()
                    and selected["model_id"].astype(str).eq(
                        f"{scope}_class_comparator_profile"
                    ).all()
                    and selected["model_role"].astype(str).eq(
                        "unadjusted_class_comparator_profile"
                    ).all()
                )
                invalid_groups += int(not valid)
        completeness_ok = completeness_ok and invalid_groups == 0
    checks.append(
        _check(
            "descriptive_profile_completeness",
            completeness_ok,
            {
                "metadata_ok": metadata_ok,
                "rows": len(profiles),
                "duplicates": duplicate_count,
                "invalid_groups": invalid_groups,
            },
            "every registered variable by scope, six LADs and equal-LAD pool",
            "complete unadjusted class/comparator mechanism profiles",
        )
    )

    summary_ok = completeness_ok
    summary_difference = 0.0 if completeness_ok else float("inf")
    if summary_ok:
        summary_columns = [
            "mean",
            "q25",
            "median",
            "q75",
            "iqr",
        ]
        numeric_columns = [
            "member_count",
            "comparator_count",
            *[f"member_{column}" for column in summary_columns],
            *[f"comparator_{column}" for column in summary_columns],
            "standardisation_median",
            "standardisation_iqr",
            "profile_lad_count",
        ]
        numeric = profiles[numeric_columns].apply(pd.to_numeric, errors="coerce")
        essential = numeric[
            [
                "member_count",
                "comparator_count",
                "standardisation_median",
                "standardisation_iqr",
                "profile_lad_count",
            ]
        ]
        summary_ok = essential.notna().all().all() and np.isfinite(
            essential.to_numpy(dtype=float)
        ).all()
        counts = numeric[["member_count", "comparator_count"]]
        summary_ok = (
            summary_ok
            and counts.ge(0).all().all()
            and np.isclose(counts, np.rint(counts), atol=1e-12).all()
            and counts.sum(axis=1).gt(0).all()
            and numeric["standardisation_iqr"].ge(0).all()
        )
        equal = profiles["profile_level"].astype(str).eq("equal_lad")
        summary_ok = summary_ok and pd.to_numeric(
            profiles.loc[equal, "profile_lad_count"], errors="coerce"
        ).eq(lad_count).all()
        summary_ok = summary_ok and pd.to_numeric(
            profiles.loc[~equal, "profile_lad_count"], errors="coerce"
        ).eq(1).all()
        for _, selected in profiles.groupby(
            ["profile_scope", "profile_variable"], sort=True
        ):
            equal_row = selected.loc[
                selected["profile_level"].astype(str).eq("equal_lad")
            ].iloc[0]
            lad_rows = selected.loc[selected["profile_level"].astype(str).eq("lad")]
            if int(equal_row["member_count"]) != int(lad_rows["member_count"].sum()):
                summary_ok = False
            if int(equal_row["comparator_count"]) != int(
                lad_rows["comparator_count"].sum()
            ):
                summary_ok = False
            for group in ("member", "comparator"):
                any_lad_missing = pd.to_numeric(
                    lad_rows[f"{group}_count"], errors="coerce"
                ).eq(0).any()
                for index, row in selected.iterrows():
                    values = pd.to_numeric(
                        pd.Series(
                            [row[f"{group}_{column}"] for column in summary_columns]
                        ),
                        errors="coerce",
                    ).to_numpy(dtype=float)
                    count = int(row[f"{group}_count"])
                    equal_row_level = str(row["profile_level"]) == "equal_lad"
                    summary_expected = count > 0 and not (
                        equal_row_level and any_lad_missing
                    )
                    if summary_expected:
                        mean, q25, median, q75, iqr = values
                        if (
                            not np.isfinite(values).all()
                            or not q25 <= median <= q75
                        ):
                            summary_ok = False
                        else:
                            difference = abs(iqr - (q75 - q25))
                            summary_difference = max(
                                summary_difference, float(difference)
                            )
                            if difference > 1e-10:
                                summary_ok = False
                    elif not np.isnan(values).all():
                        summary_ok = False
    checks.append(
        _check(
            "descriptive_profile_summary_semantics",
            summary_ok,
            summary_difference,
            "ordered quartiles, exact IQRs and reconciled LAD counts",
            "profile medians, IQRs and group denominators are coherent",
        )
    )

    bootstrap_ok = summary_ok
    invalid_bootstrap = 0
    if bootstrap_ok:
        for _, row in profiles.iterrows():
            iqr = float(row["standardisation_iqr"])
            coefficient = pd.to_numeric(pd.Series([row["coefficient"]]), errors="coerce").iloc[0]
            standardised = pd.to_numeric(
                pd.Series([row["standardised_mean_difference"]]), errors="coerce"
            ).iloc[0]
            draws = int(row["bootstrap_draws"])
            successful = int(row["bootstrap_successful_draws"])
            failed = int(row["bootstrap_failed_draws"])
            status = str(row["model_status"])
            if iqr <= 0:
                valid = (
                    status == "not_fit_zero_iqr_profile_variable"
                    and pd.isna(coefficient)
                    and pd.isna(standardised)
                    and draws == successful == failed == 0
                )
            elif int(row["member_count"]) <= 0 or int(row["comparator_count"]) <= 0:
                valid = (
                    status == "not_fit_missing_profile_group"
                    and pd.isna(coefficient)
                    and pd.isna(standardised)
                    and pd.isna(row["ci_low"])
                    and pd.isna(row["ci_high"])
                    and draws == successful == failed == 0
                )
            elif status == "not_fit_descriptive_profile:ValueError":
                valid = (
                    pd.isna(coefficient)
                    and pd.isna(standardised)
                    and pd.isna(row["ci_low"])
                    and pd.isna(row["ci_high"])
                    and draws == registered_draws
                    and successful == 0
                    and failed == draws
                )
            else:
                valid = (
                    np.isfinite(coefficient)
                    and np.isclose(coefficient, standardised, atol=1e-12)
                    and draws == registered_draws
                    and successful + failed == draws
                )
                if status == "fit_descriptive_cluster_bootstrap":
                    low = float(row["ci_low"])
                    high = float(row["ci_high"])
                    valid = valid and np.isfinite(low) and np.isfinite(high) and low <= coefficient <= high
                else:
                    valid = valid and status == "not_fit_insufficient_bootstrap_draws" and pd.isna(row["ci_low"]) and pd.isna(row["ci_high"])
            invalid_bootstrap += int(not valid)
        bootstrap_ok = invalid_bootstrap == 0
    checks.append(
        _check(
            "descriptive_profile_bootstrap_semantics",
            bootstrap_ok,
            invalid_bootstrap,
            0,
            "robust-standardised MSOA-cluster intervals are explicit and deterministic",
        )
    )
    return checks


def _model_checks(frame: pd.DataFrame, *, canonical: bool) -> list[QACheck]:
    checks: list[QACheck] = []
    text = frame.astype("string").fillna("").agg(" ".join, axis=1)
    causal = text.str.contains(r"\bcausal(?:ity)?\b|causal effect|policy impact", case=False, regex=True)
    checks.append(
        _check(
            "model_associative_language",
            not causal.any(),
            int(causal.sum()),
            0,
            "model outputs use associative rather than causal claims",
        )
    )
    required_ids = {
        "continuous_misalignment_association",
        "four_block_cross_validated_association",
        "baseline_burden_pathway_association",
        "price_uplift_pathway_association",
        "new_crossing_pathway_association",
        "support_composition_pathway_association",
    }
    observed_ids = set(frame.get("model_id", pd.Series(dtype=str)).astype(str))
    checks.append(
        _check(
            "model_family_completeness",
            required_ids <= observed_ids,
            sorted(required_ids - observed_ids),
            "none",
            "primary, four-block and pathway associations are all represented",
        )
    )
    contributions = frame.loc[
        frame.get("model_id", pd.Series(index=frame.index, dtype=str)).astype(str).eq(
            "four_block_cross_validated_association"
        )
    ]
    contribution_ok = False
    contribution_difference = float("inf")
    if len(contributions) == 4 and set(contributions["term"].astype(str)) == set(BLOCK_NAMES):
        ordering = pd.to_numeric(contributions["ordering_count"], errors="coerce")
        increment = pd.to_numeric(contributions["coefficient"], errors="coerce")
        total = pd.to_numeric(contributions["full_minus_control_cv_r2"], errors="coerce")
        contribution_difference = abs(float(increment.sum()) - float(total.iloc[0]))
        contribution_ok = ordering.eq(24).all() and total.nunique() == 1 and contribution_difference <= 1e-10
    checks.append(
        _check(
            "four_block_ordering_reconciliation",
            contribution_ok,
            contribution_difference,
            "four blocks; 24 orderings; telescoping <=1e-10",
            "all block orderings contribute to the reported cross-validated increment",
        )
    )
    hash_ok = True
    for column in ("model_matrix_sha256", "fold_assignment_sha256"):
        if column not in frame or frame[column].astype(str).nunique() != 1 or not frame[column].astype(str).str.fullmatch(r"[0-9a-f]{64}").all():
            hash_ok = False
    metadata_ok = {
        "registered_model_row_count",
        "registered_cluster_count",
        "registered_fold_count",
        "registered_predictors_json",
        "registered_fixed_effect_columns_json",
        "fixed_effect_reference_category",
    } <= set(frame)
    if metadata_ok:
        metadata_ok = (
            frame["registered_model_row_count"].nunique(dropna=False) == 1
            and frame["registered_cluster_count"].nunique(dropna=False) == 1
            and pd.to_numeric(frame["registered_fold_count"], errors="coerce").eq(5).all()
        )
        if canonical:
            metadata_ok = metadata_ok and int(frame["registered_model_row_count"].iloc[0]) == CANONICAL_EXPECTATIONS.classifiable_lsoas and int(frame["registered_cluster_count"].iloc[0]) == CANONICAL_EXPECTATIONS.msoas
    checks.append(
        _check(
            "model_matrix_fold_metadata",
            hash_ok and metadata_ok,
            {"hash_ok": hash_ok, "metadata_ok": metadata_ok},
            "stable hashes, five folds and registered denominators",
            "model matrix and grouped-fold identities are sealed",
        )
    )
    primary = frame.loc[frame.get("model_id", pd.Series(index=frame.index, dtype=str)).astype(str).eq("continuous_misalignment_association")]
    primary_status = set(primary.get("model_status", pd.Series(dtype=str)).astype(str))
    checks.append(
        _check(
            "primary_model_fit_status",
            not primary.empty and primary_status == {"fit_associative"},
            sorted(primary_status),
            ["fit_associative"],
            "the primary continuous association model fits without silent alteration",
        )
    )
    checks.extend(_descriptive_profile_checks(frame, canonical=canonical))
    return checks


def _artifact_checks(
    run_dir: Path,
    frames: Mapping[str, pd.DataFrame],
    source_receipts,
) -> list[QACheck]:
    run = Path(run_dir)
    checks: list[QACheck] = []
    symlinks = [path.relative_to(run).as_posix() for path in run.rglob("*") if path.is_symlink()]
    checks.append(_check("artifact_symlink_prohibition", not symlinks, symlinks, "none", "candidate tree contains regular files only"))
    expected_analytical = {
        *(f"{name}.csv" for name in PAIR_ARTIFACTS),
        *(f"{name}.parquet" for name in PAIR_ARTIFACTS),
        *(f"{name}.csv" for name in CSV_ONLY_ARTIFACTS),
    }
    observed_analytical = {
        path.name for path in (run / "analytical").glob("*") if path.is_file()
    }
    checks.append(_check("artifact_path_contract", observed_analytical == expected_analytical, sorted(observed_analytical), sorted(expected_analytical), "exact aggregate analytical tree"))
    mismatches = []
    for name in PAIR_ARTIFACTS:
        try:
            left = pd.read_csv(run / "analytical" / f"{name}.csv")
            right = pd.read_parquet(run / "analytical" / f"{name}.parquet")
            if tuple(left.columns) != tuple(right.columns) or len(left) != len(right):
                mismatches.append(f"{name}:shape")
                continue
            for column in left:
                if pd.api.types.is_numeric_dtype(right[column]):
                    lval = pd.to_numeric(left[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                    rval = pd.to_numeric(right[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                    if not np.allclose(lval, rval, rtol=0.0, atol=1e-10, equal_nan=True):
                        mismatches.append(f"{name}:{column}")
                        break
                elif not left[column].astype("string").fillna("<NA>").equals(right[column].astype("string").fillna("<NA>")):
                    mismatches.append(f"{name}:{column}")
                    break
        except Exception as exc:
            mismatches.append(f"{name}:{type(exc).__name__}")
    checks.append(_check("csv_parquet_equivalence", not mismatches, mismatches, "none", "every registered CSV/Parquet pair is equivalent"))

    dictionary_path = run / "qa" / "data_dictionary.csv"
    dictionary_ok = dictionary_path.is_file()
    missing_dictionary = []
    if dictionary_ok:
        dictionary = pd.read_csv(dictionary_path)
        expected = {(name, str(column)) for name, frame in frames.items() for column in frame.columns}
        observed = set(zip(dictionary.get("artifact_name", []), dictionary.get("column_name", [])))
        missing_dictionary = sorted(expected.symmetric_difference(observed))
        dictionary_ok = not missing_dictionary and not dictionary.duplicated(["artifact_name", "column_name"]).any()
    checks.append(_check("data_dictionary_completeness", dictionary_ok, missing_dictionary, "none", "data dictionary covers every public analytical column exactly once"))

    source_path = run / "qa" / "source_manifest.csv"
    source_ok = source_path.is_file()
    source_difference = []
    if source_ok:
        source = pd.read_csv(source_path, dtype="string", keep_default_na=False)
        expected = {
            (str(receipt.source_id), str(receipt.relative_path), str(receipt.sha256))
            for receipt in (source_receipts or ())
        }
        observed = set(zip(source.get("source_id", []), source.get("relative_path", []), source.get("sha256", [])))
        source_difference = sorted(expected.symmetric_difference(observed))
        source_ok = not source_difference
    checks.append(_check("source_manifest_completeness", source_ok, source_difference, "none", "source manifest covers every validated candidate input"))

    copied = {path.name for path in (run / "qa").glob("*_registry.csv") if path.is_file()}
    expected_registries = {source.name for source, _, _ in REGISTRY_CONTRACTS} | {"housing_group_registry.csv"}
    checks.append(_check("registry_copy_completeness", expected_registries <= copied, sorted(expected_registries - copied), "none", "reviewed registries are copied into the candidate tree"))
    notes = {
        "build_notes.md": ("structural required-energy", "not an observed household bill"),
        "construct_interpretation.md": ("not a household diagnosis", "not causal"),
        "official_statistics_limitations.md": ("2024", "2026", "no exact"),
        "policy_visibility_boundary.md": ("does not establish policy", "blind spot"),
        "wp6_manuscript_handoff.md": ("unauthorised", "Intervention"),
    }
    note_failures = []
    for name, phrases in notes.items():
        path = run / "notes" / name
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        if any(phrase.casefold() not in text.casefold() for phrase in phrases):
            note_failures.append(name)
    checks.append(_check("notes_boundary_contract", not note_failures, note_failures, "none", "cost, official-statistics, policy and manuscript boundaries are explicit"))
    return checks


def run_hard_qa(
    frames: Mapping[str, pd.DataFrame],
    *,
    canonical: bool = False,
    run_dir: Path | None = None,
    source_receipts=(),
) -> list[QACheck]:
    checks: list[QACheck] = []
    checks.append(
        _check(
            "artifact_families",
            set(frames) == set(AGGREGATE_ARTIFACTS),
            sorted(frames),
            sorted(AGGREGATE_ARTIFACTS),
            "exact aggregate-only artifact families",
        )
    )
    if "lsoa_hidden_exposure_core" not in frames:
        return checks
    lsoa = frames["lsoa_hidden_exposure_core"]

    rank_violations = sorted(
        f"{name}.{column}"
        for name, frame in frames.items()
        for column in frame.columns
        if column.casefold() in {value.casefold() for value in FORBIDDEN_RANK_FIELDS}
    )
    checks.append(_check("official_rank_prohibition", not rank_violations, rank_violations, "none", "no exact official LSOA rank fields"))
    privacy_violations = []
    for name, frame in frames.items():
        try:
            assert_public_schema(frame, name)
        except ValueError as exc:
            privacy_violations.append(str(exc))
    checks.append(_check("public_privacy_schema", not privacy_violations, privacy_violations, "none", "no property or direct identifiers in public outputs"))
    scope_violations = _scope_columns(frames)
    checks.append(_check("diagnostic_scope_boundary", not scope_violations, scope_violations, "none", "no intervention or policy-priority output fields"))

    required_schema = set(LSOA_CORE_OUTPUT_COLUMNS)
    checks.append(_check("lsoa_schema", required_schema <= set(lsoa), sorted(required_schema - set(lsoa)), "none", "minimum LSOA output contract is complete"))
    unique_lsoa = "lsoa21cd" in lsoa and lsoa["lsoa21cd"].notna().all() and lsoa["lsoa21cd"].is_unique
    expected_lsoas = CANONICAL_EXPECTATIONS.lsoas if canonical else len(lsoa)
    lad_count = lsoa["ladcd"].nunique() if "ladcd" in lsoa else 0
    checks.append(_check("lsoa_identity", unique_lsoa and len(lsoa) == expected_lsoas and lad_count == 6, f"rows={len(lsoa)}, unique={unique_lsoa}, lads={lad_count}", f"rows={expected_lsoas}, unique=True, lads=6", "one aggregate row per accepted LSOA across six LADs"))
    if canonical:
        coverage = int(pd.to_numeric(lsoa["coverage_property_count"], errors="coerce").sum())
        core = int(pd.to_numeric(lsoa["core_risk_eligible_count"], errors="coerce").sum())
        checks.append(_check("canonical_property_denominators", (coverage, core) == (CANONICAL_EXPECTATIONS.coverage_properties, CANONICAL_EXPECTATIONS.core_properties), (coverage, core), (CANONICAL_EXPECTATIONS.coverage_properties, CANONICAL_EXPECTATIONS.core_properties), "canonical coverage and core denominators"))

    official_ok, official_difference, official_invalid = _official_diagnostics(lsoa)
    caution_ok = "official_statistics_caution" in lsoa and lsoa["official_statistics_caution"].astype(str).str.contains("2024").all() and lsoa["official_statistics_caution"].astype(str).str.contains("no_exact_LSOA_ranking").all()
    checks.append(_check("official_counts_rate_year", official_ok and caution_ok, f"max_abs={official_difference}; invalid={official_invalid}; caution={caution_ok}", "max_abs<=1e-10; invalid=0; explicit 2024 caution", "official counts, rates and comparison year reconcile"))

    share = pd.to_numeric(lsoa["core_eligible_share_of_coverage"], errors="coerce")
    status = lsoa["hidden_exposure_assessability_status"].astype(str)
    expected_status = np.select([share < 0.50, share < 0.80], [NOT_ASSESSABLE, BOUNDED_SUPPORT], default=HIGH_SUPPORT)
    support_ok = share.notna().all() and share.between(0, 1).all() and np.array_equal(status.to_numpy(), expected_status.astype(str))
    checks.append(_check("support_status_boundaries", support_ok, status.value_counts().to_dict(), "locked 0.50/0.80 partition", "support status precedes outcomes"))
    null_derived = [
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
    ]
    not_assessable = status.eq(NOT_ASSESSABLE)
    nonnull_below_floor = int(
        (~lsoa.loc[not_assessable, null_derived].isna()).sum().sum()
    )
    checks.append(
        _check(
            "not_assessable_null_semantics",
            nonnull_below_floor == 0,
            nonnull_below_floor,
            0,
            "below-50 support never becomes a low-risk or class assignment",
        )
    )
    if canonical:
        counts = status.value_counts().to_dict()
        expected_counts = {HIGH_SUPPORT: CANONICAL_EXPECTATIONS.high_support_lsoas, BOUNDED_SUPPORT: CANONICAL_EXPECTATIONS.bounded_support_lsoas, NOT_ASSESSABLE: CANONICAL_EXPECTATIONS.not_assessable_lsoas}
        checks.append(_check("canonical_support_counts", counts == expected_counts, counts, expected_counts, "support-only reference facts"))

    construct_ok, maximum, mismatches, iqrs = _construct_diagnostics(lsoa)
    checks.append(_check("lsoa_construct_reconstruction", construct_ok, f"max_abs={maximum}; mismatches={mismatches}; nonpositive_iqrs={iqrs}", "max_abs<=1e-10; mismatches=0; nonpositive_iqrs=0", "robust scales, thresholds, margins and classes reconstruct"))
    strict = _nullable_boolean(lsoa["hidden_fuel_price_exposure_strict"]).fillna(False)
    broad = _nullable_boolean(lsoa["hidden_fuel_price_exposure_broad"]).fillna(False)
    high = _nullable_boolean(lsoa["high_future_risk"]).fillna(False)
    checks.append(_check("class_subset_contract", not (strict & ~broad).any() and not (broad & ~high).any(), {"strict_outside_broad": int((strict & ~broad).sum()), "broad_outside_high": int((broad & ~high).sum())}, "zero subset violations", "strict and broad classes remain nested in high future risk"))
    stability = lsoa["threshold_stability_status"].astype("string")
    allowed_stability = {"stable_member", "stable_nonmember", "stable_across_registered_thresholds", "threshold_sensitive"}
    stability_ok = stability.loc[share.ge(0.50)].notna().all() and set(stability.dropna().astype(str)) <= allowed_stability and stability.loc[share.lt(0.50)].isna().all()
    checks.append(_check("threshold_stability_semantics", stability_ok, stability.value_counts(dropna=False).to_dict(), sorted(allowed_stability), "registered threshold stability is explicit and null below support floor"))

    checks.extend(_aggregate_reconciliation(lsoa, frames["msoa_hidden_exposure_sensitivity"], frames["lad_hidden_exposure_summary"]))
    checks.extend(_composition_checks(frames["lsoa_housing_composition"], frames["lsoa_support_composition_diagnostics"]))

    mechanism = frames["lsoa_mechanism_profile"]
    contribution_columns = {
        "mean_total_uplift_burden_contribution",
        "mean_unit_electricity_burden_contribution",
        "mean_unit_gas_burden_contribution",
        "mean_unit_oil_burden_contribution",
        "mean_standing_total_burden_contribution",
        "mean_zero_floor_burden_contribution",
    }
    mechanism_ok = contribution_columns <= set(mechanism) and "lsoa21cd" in mechanism and mechanism["lsoa21cd"].is_unique
    mechanism_difference = float("inf")
    if mechanism_ok:
        reconstructed = mechanism["mean_unit_electricity_burden_contribution"] + mechanism["mean_unit_gas_burden_contribution"] + mechanism["mean_unit_oil_burden_contribution"].fillna(0.0) + mechanism["mean_standing_total_burden_contribution"] + mechanism["mean_zero_floor_burden_contribution"]
        mechanism_difference = _max_abs(reconstructed, mechanism["mean_total_uplift_burden_contribution"])
        mechanism_ok = mechanism_difference <= 1e-10 and ("mixture_scenario_count" not in mechanism or pd.to_numeric(mechanism["mixture_scenario_count"], errors="coerce").eq(3).all())
    quantile_contributions = [column for column in mechanism if re.search(r"(?:P90|quantile).*contribution|contribution.*(?:P90|quantile)", column, re.IGNORECASE)]
    checks.append(_check("mechanism_additive_reconciliation", mechanism_ok and not quantile_contributions, {"max_abs": mechanism_difference, "quantile_contribution_fields": quantile_contributions}, "max_abs<=1e-10; no quantile contribution fields", "signed mean accounting contributions reconcile without invented FPaR decomposition"))
    flag_mapping = {
        "high_baseline_component": "core_mean_property_baseline_burden_P90",
        "high_shock_uplift_component": "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
        "high_new_crossing_component": "mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
    }
    flag_mismatches = 0
    if (
        set(flag_mapping.values()) <= set(mechanism)
        and lsoa["lsoa21cd"].is_unique
        and mechanism["lsoa21cd"].is_unique
    ):
        joined = lsoa[["lsoa21cd", "ladcd", *flag_mapping]].merge(mechanism[["lsoa21cd", *flag_mapping.values()]], on="lsoa21cd", validate="one_to_one")
        for flag, value in flag_mapping.items():
            for _, index in joined.groupby("ladcd", sort=True).groups.items():
                expected = pd.to_numeric(joined.loc[index, value], errors="coerce").ge(pd.to_numeric(joined.loc[index, value], errors="coerce").quantile(0.75, interpolation="linear"))
                observed = _nullable_boolean(joined.loc[index, flag])
                flag_mismatches += int(observed.isna().sum())
                flag_mismatches += int(
                    (
                        observed.fillna(False).astype(bool).to_numpy()
                        != expected.to_numpy()
                    ).sum()
                )
    else:
        flag_mismatches = len(lsoa)
    checks.append(_check("mechanism_flag_reconstruction", flag_mismatches == 0, flag_mismatches, 0, "baseline, uplift and new-crossing P75 flags reconstruct"))

    archetype = frames["archetype_hidden_exposure_summary"]
    archetype_ok = {"archetype", "property_count", "archetype_publication_status"} <= set(archetype)
    small_public = 0
    unsafe_labels = 0
    if archetype_ok:
        counts = pd.to_numeric(archetype["property_count"], errors="coerce")
        status_archetype = archetype["archetype_publication_status"].astype(str)
        small_public = int((status_archetype.eq("publishable") & counts.lt(PUBLIC_CELL_MINIMUM)).sum())
        unsafe_labels = int((status_archetype.eq("pooled_small_cell") & ~archetype["archetype"].astype(str).eq("suppressed_small_cell_pool")).sum())
        archetype_ok = counts.notna().all() and counts.gt(0).all() and small_public == 0 and unsafe_labels == 0
    checks.append(_check("archetype_small_cell_privacy", archetype_ok, {"small_publishable": small_public, "unsafe_pooled_labels": unsafe_labels}, "zero", "cells below 30 are pooled without exposing their original archetype"))

    checks.extend(_sensitivity_checks(frames["classification_sensitivity_summary"], len(lsoa)))
    weights = pd.Series(0.0, index=lsoa.index)
    assessable = share.ge(0.50)
    lad_counts = lsoa.loc[assessable].groupby("ladcd").size()
    if len(lad_counts) == 6:
        for ladcd, count in lad_counts.items():
            weights.loc[assessable & lsoa["ladcd"].eq(ladcd)] = 1.0 / (6.0 * count)
    lad_weight = weights.loc[assessable].groupby(lsoa.loc[assessable, "ladcd"]).sum()
    weight_ok = len(lad_weight) == 6 and np.isclose(weights.sum(), 1.0, atol=1e-12) and np.allclose(lad_weight, 1 / 6, atol=1e-12)
    checks.append(_check("equal_lad_weight_contract", weight_ok, lad_weight.to_dict(), "1/6 per LAD and one overall", "equal-LAD pooling does not reweight by LSOA count"))
    checks.extend(_model_checks(frames["mechanism_association_results"], canonical=canonical))

    spatial = frames["spatial_autocorrelation_summary"]
    spatial_status = set(spatial.get("spatial_status", pd.Series(dtype=str)).astype(str))
    spatial_ok = spatial_status in ({"not_built_no_approved_geometry"}, {"built_approved_geometry"})
    if spatial_status == {"built_approved_geometry"}:
        spatial_ok = spatial_ok and len(spatial) == 6 and pd.to_numeric(spatial["permutation_count"], errors="coerce").eq(999).all() and pd.to_numeric(spatial["permutation_p_bh_six_lads"], errors="coerce").between(0, 1).all()
    checks.append(_check("spatial_contract", spatial_ok, sorted(spatial_status), "registered built or clean not-built status", "optional spatial branch is explicit and bounded"))

    if run_dir is not None:
        checks.extend(_artifact_checks(Path(run_dir), frames, source_receipts))

    support_by_lad = lsoa.groupby(["ladcd", "hidden_exposure_assessability_status"], sort=True).size().to_dict()
    diagnostics = frames["lsoa_support_composition_diagnostics"]
    max_smd = float(pd.to_numeric(diagnostics.get("standardised_difference"), errors="coerce").abs().max())
    fit_mape = pd.to_numeric(
        mechanism.get(
            "income_dist_msoa_mean_source_fit_mape_pct_weighted",
            pd.Series(np.nan, index=mechanism.index),
        ),
        errors="coerce",
    )
    high_fit_error = int(fit_mape.gt(5.0).sum())
    variance_boundary = int(
        mechanism.get(
            "income_dist_msoa_mean_variance_constraint_binding_any",
            pd.Series(False, index=mechanism.index),
        ).astype(bool).sum()
    )
    merged_mixtures = int(
        pd.to_numeric(
            mechanism.get(
                "income_dist_msoa_mean_component_count",
                pd.Series(1, index=mechanism.index),
            ),
            errors="coerce",
        ).gt(1).sum()
    )
    sensitivity = frames["classification_sensitivity_summary"]
    anchor_rows = sensitivity.loc[sensitivity["sensitivity_family"].astype(str).eq("income")]
    threshold_sensitive = int(stability.eq("threshold_sensitive").sum())
    oil_rows = sensitivity.loc[sensitivity["sensitivity_family"].astype(str).eq("oil")]
    oil_denominator = int(pd.to_numeric(oil_rows.get("comparison_denominator"), errors="coerce").fillna(0).sum())
    model = frames["mechanism_association_results"]
    condition = float(pd.to_numeric(model.get("condition_number"), errors="coerce").max())
    leverage = float(pd.to_numeric(model.get("max_leverage"), errors="coerce").max())
    full_cv = float(pd.to_numeric(model.get("full_cv_r2"), errors="coerce").dropna().iloc[0]) if pd.to_numeric(model.get("full_cv_r2"), errors="coerce").notna().any() else np.nan
    descriptive_profiles = model.get(
        "model_family", pd.Series(index=model.index, dtype=str)
    ).astype(str).eq("descriptive_class_comparator_profile")
    profile_nonfit_statuses = (
        model.loc[descriptive_profiles, "model_status"]
        .astype(str)
        .loc[lambda values: ~values.eq("fit_descriptive_cluster_bootstrap")]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    missing_groups = int(frames["lsoa_housing_composition"].get("group_value", pd.Series(dtype=str)).astype(str).str.contains("missing|unknown", case=False, regex=True).sum())
    method_transition_rows = int(frames["lsoa_housing_composition"].get("dimension", pd.Series(dtype=str)).astype(str).isin(["method", "transition_flag"]).sum())
    islands = int(
        pd.to_numeric(
            spatial.get("island_count", pd.Series(0, index=spatial.index)),
            errors="coerce",
        )
        .fillna(0)
        .sum()
    )
    checks.extend(
        [
            _warning("official_lsoa_uncertainty", "modelled_2024_LILEE_regionally_constrained", "official LSOA estimates support broad patterns, not exact ranking"),
            _warning("official_epc_temporal_mismatch", "official_2024_vs_EPC_snapshot_2026_06_30", "the comparison is not a synchronised household panel"),
            _warning("support_limitations_by_lad", support_by_lad, "bounded and not-assessable support remains visible by LAD"),
            _warning("core_coverage_composition_imbalance", f"max_abs_standardised_difference={max_smd}", "core-versus-coverage selection composition requires review"),
            _warning(
                "income_mqd_diagnostics",
                {
                    "source_fit_mape_over_5pct_lsoas": high_fit_error,
                    "finite_variance_boundary_lsoas": variance_boundary,
                    "merged_mixture_lsoas": merged_mixtures,
                },
                "MQD fit, finite-variance boundary and exact merged-mixture diagnostics remain visible",
            ),
            _warning("income_anchor_class_stability", {"rows": len(anchor_rows), "broad_jaccard": anchor_rows.get("broad_jaccard", pd.Series(dtype=float)).tolist(), "strict_jaccard": anchor_rows.get("strict_jaccard", pd.Series(dtype=float)).tolist()}, "upper/lower income-anchor class stability must be interpreted"),
            _warning("method_transition_composition", method_transition_rows, "method and SAP-transition composition remain observable diagnostics"),
            _warning("missing_epc_group_concentration", missing_groups, "unknown and missing EPC categories are retained rather than imputed"),
            _warning("threshold_class_stability", threshold_sensitive, "adjacent predeclared thresholds identify threshold-sensitive membership"),
            _warning("sparse_oil_branch", oil_denominator, "oil remains a separate sparse pathway and never enters the core class"),
            _warning("model_diagnostics", {"condition_number": condition, "max_leverage": leverage, "full_cv_r2": full_cv, "descriptive_profile_nonfit_statuses": profile_nonfit_statuses}, "collinearity, leverage, weak out-of-sample fit and explicit descriptive-profile non-fit states require review"),
            _warning("spatial_topology_diagnostics", {"status": sorted(spatial_status), "islands": islands}, "islands, topology and optional-map status remain explicit"),
            _warning("policy_visibility_boundary", "metric_divergence_only", "statistical under-recognition does not establish actual policy priority or eligibility"),
        ]
    )
    return checks


def checks_frame(checks: list[QACheck]) -> pd.DataFrame:
    return pd.DataFrame([check.__dict__ for check in checks])


def summarise_checks(checks: list[QACheck]) -> pd.DataFrame:
    frame = checks_frame(checks)
    if frame.empty:
        return pd.DataFrame(columns=["status", "count"])
    return frame.groupby("status", sort=True, as_index=False).size().rename(columns={"size": "count"})
