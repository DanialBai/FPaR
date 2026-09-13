"""Calculation-independent reconstruction of primary WP5 aggregate outputs."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

from .config import (
    AGGREGATE_ARTIFACTS,
    BLOCK_NAMES,
    CANONICAL_EXPECTATIONS,
    COMPOSITION_REFERENCE_CATEGORIES,
    DEFAULT_WP4_POINTER,
    PINNED_INPUT_HASHES,
    PINNED_WP4_RUN_NAME,
    PUBLIC_CELL_MINIMUM,
    RANDOM_SEED,
    REGISTRY_CONTRACTS,
    REPO_ROOT,
    SENSITIVITY_REGISTRY,
)


@dataclass(frozen=True)
class IndependentCheck:
    check_id: str
    status: str
    actual: str
    expected: str
    message: str


def _hash(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _result(
    check_id: str, passed: bool, actual: object, expected: object, message: str
) -> IndependentCheck:
    return IndependentCheck(
        check_id,
        "PASS" if passed else "FAIL",
        str(actual),
        str(expected),
        message,
    )


def _q(values: np.ndarray, quantile: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), quantile, method="linear"))


def _as_nullable_boolean(series: pd.Series) -> pd.Series:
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
    values = series.astype("string").str.strip().str.casefold().map(mapping)
    if values.isna().sum() != series.isna().sum():
        unknown = sorted(
            set(series.loc[values.isna() & series.notna()].astype(str).tolist())
        )
        if unknown:
            raise ValueError(f"unparseable boolean values: {unknown}")
    return values.astype("boolean")


def _construct_check(frame: pd.DataFrame) -> tuple[bool, float, int]:
    maximum_difference = 0.0
    class_mismatches = 0
    for _, group in frame.groupby("ladcd", sort=True):
        assessable = group["core_eligible_share_of_coverage"].ge(0.50)
        selected = group.loc[assessable]
        risk = selected["mean_property_FPaR_P90_core_eligible"].to_numpy(dtype=float)
        official = selected["official_fuel_poverty_rate_2024"].to_numpy(dtype=float)
        log_risk = np.log1p(risk)
        risk_iqr = _q(risk, 0.75) - _q(risk, 0.25)
        log_iqr = _q(log_risk, 0.75) - _q(log_risk, 0.25)
        official_iqr = _q(official, 0.75) - _q(official, 0.25)
        if min(risk_iqr, log_iqr, official_iqr) <= 0:
            return False, float("inf"), len(selected)
        z_risk = (log_risk - np.median(log_risk)) / log_iqr
        z_official = (official - np.median(official)) / official_iqr
        reconstructed = z_risk - z_official
        published = selected["robust_visibility_misalignment"].to_numpy(dtype=float)
        maximum_difference = max(
            maximum_difference, float(np.max(np.abs(reconstructed - published)))
        )
        risk_cut = _q(risk, 0.75)
        broad_cut = _q(official, 0.75)
        strict_cut = _q(official, 0.25)
        expected_broad = (risk >= risk_cut) & (official < broad_cut)
        expected_strict = (risk >= risk_cut) & (official <= strict_cut)
        observed_broad = _as_nullable_boolean(
            selected["hidden_fuel_price_exposure_broad"]
        ).astype(bool)
        observed_strict = _as_nullable_boolean(
            selected["hidden_fuel_price_exposure_strict"]
        ).astype(bool)
        class_mismatches += int((observed_broad.to_numpy() != expected_broad).sum())
        class_mismatches += int((observed_strict.to_numpy() != expected_strict).sum())
    return maximum_difference <= 1e-10 and class_mismatches == 0, maximum_difference, class_mismatches


def _support_check(frame: pd.DataFrame) -> tuple[bool, int]:
    share = pd.to_numeric(frame["core_eligible_share_of_coverage"], errors="coerce")
    expected = np.select(
        [share < 0.50, share < 0.80],
        [
            "hidden_exposure_not_assessable",
            "hidden_exposure_bounded_incomplete_support",
        ],
        default="hidden_exposure_assessable_high_support",
    )
    status_mismatch = int(
        (frame["hidden_exposure_assessability_status"].astype(str).to_numpy() != expected).sum()
    )
    not_assessable = share < 0.50
    derived = (
        "robust_visibility_misalignment",
        "hidden_fuel_price_exposure_broad",
        "hidden_fuel_price_exposure_strict",
    )
    nonnull = int((~frame.loc[not_assessable, list(derived)].isna()).sum().sum())
    return status_mismatch == 0 and nonnull == 0, status_mismatch + nonnull


def _pair_check(run: Path) -> tuple[bool, list[str]]:
    mismatches: list[str] = []
    for parquet_path in sorted((run / "analytical").glob("*.parquet")):
        csv_path = parquet_path.with_suffix(".csv")
        if not csv_path.exists():
            mismatches.append(f"missing CSV pair: {parquet_path.stem}")
            continue
        left = pd.read_csv(csv_path)
        right = pd.read_parquet(parquet_path)
        if tuple(left.columns) != tuple(right.columns) or len(left) != len(right):
            mismatches.append(f"shape/schema: {parquet_path.stem}")
            continue
        for column in left.columns:
            if pd.api.types.is_numeric_dtype(right[column].dtype):
                lnum = pd.to_numeric(left[column], errors="coerce").to_numpy(
                    dtype=float, na_value=np.nan
                )
                rnum = pd.to_numeric(right[column], errors="coerce").to_numpy(
                    dtype=float, na_value=np.nan
                )
                if not np.allclose(lnum, rnum, rtol=0.0, atol=1e-10, equal_nan=True):
                    mismatches.append(f"numeric {parquet_path.stem}.{column}")
                    break
            else:
                lval = left[column].astype("string").fillna("<NA>")
                rval = right[column].astype("string").fillna("<NA>")
                if not lval.equals(rval):
                    mismatches.append(f"value {parquet_path.stem}.{column}")
                    break
    return not mismatches, mismatches


def _artifact_hash_check(run: Path) -> tuple[bool, list[str]]:
    manifest_path = run / "qa" / "run_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, ["invalid or missing run manifest"]
    expected = manifest.get("artifact_hashes")
    if not isinstance(expected, dict):
        return False, ["manifest artifact_hashes is invalid"]
    mismatches = []
    observed_paths = {
        path.relative_to(run).as_posix()
        for path in run.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if observed_paths != set(expected):
        mismatches.append("artifact path set differs")
    for relative, digest in expected.items():
        path = run / relative
        if not path.is_file() or _hash(path) != digest:
            mismatches.append(relative)
    return not mismatches, mismatches


def _read_artifact_frames(run: Path) -> tuple[dict[str, pd.DataFrame], list[str]]:
    frames: dict[str, pd.DataFrame] = {}
    failures: list[str] = []
    paired = {
        "lsoa_hidden_exposure_core",
        "msoa_hidden_exposure_sensitivity",
        "lsoa_mechanism_profile",
        "lsoa_housing_composition",
        "lsoa_support_composition_diagnostics",
        "lad_hidden_exposure_summary",
        "archetype_hidden_exposure_summary",
    }
    for name in AGGREGATE_ARTIFACTS:
        path = run / "analytical" / f"{name}.{'parquet' if name in paired else 'csv'}"
        try:
            frames[name] = pd.read_parquet(path) if name in paired else pd.read_csv(path)
        except Exception as exc:
            failures.append(f"{name}:{type(exc).__name__}")
    return frames, failures


def _official_check(frame: pd.DataFrame) -> tuple[bool, float, int]:
    required = {
        "official_fuel_poverty_rate_2024",
        "official_fuel_poverty_households_2024",
        "official_fuel_poor_households_2024",
    }
    if not required <= set(frame):
        return False, float("inf"), len(required - set(frame))
    households = pd.to_numeric(frame["official_fuel_poverty_households_2024"], errors="coerce")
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
    difference = float(np.max(np.abs(rate - poor / households))) if len(frame) else float("inf")
    return not invalid.any() and difference <= 1e-10, difference, int(invalid.sum())


def _msoa_check(lsoa: pd.DataFrame, msoa: pd.DataFrame) -> tuple[bool, float, int]:
    if "msoa21cd" not in msoa or msoa["msoa21cd"].isna().any() or not msoa["msoa21cd"].is_unique:
        return False, float("inf"), 1
    expected = (
        lsoa.assign(
            _risk_sum=pd.to_numeric(lsoa["mean_property_FPaR_P90_core_eligible"], errors="coerce")
            * pd.to_numeric(lsoa["core_risk_eligible_count"], errors="coerce")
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
    expected["official_fuel_poverty_rate_2024"] = expected["official_fuel_poor_households_2024"] / expected["official_fuel_poverty_households_2024"]
    expected["mean_property_FPaR_P90_core_eligible"] = expected["_risk_sum"] / expected["core_risk_eligible_count"]
    if set(expected["msoa21cd"].astype(str)) != set(msoa["msoa21cd"].astype(str)):
        return False, float("inf"), abs(len(expected) - len(msoa))
    joined = expected.merge(msoa, on=["msoa21cd", "ladcd", "ladnm"], suffixes=("_expected", "_observed"), validate="one_to_one")
    columns = (
        "official_fuel_poverty_households_2024",
        "official_fuel_poor_households_2024",
        "coverage_property_count",
        "core_risk_eligible_count",
        "constituent_lsoa_count",
        "official_fuel_poverty_rate_2024",
        "mean_property_FPaR_P90_core_eligible",
    )
    maximum = max(
        float(np.max(np.abs(pd.to_numeric(joined[f"{column}_expected"]) - pd.to_numeric(joined[f"{column}_observed"]))))
        for column in columns
    )
    construct_ok, construct_difference, mismatches = _construct_check(msoa)
    return maximum <= 1e-10 and construct_ok, max(maximum, construct_difference), mismatches


def _lad_check(lsoa: pd.DataFrame, lad: pd.DataFrame) -> tuple[bool, float, int]:
    if "ladcd" not in lad or lad["ladcd"].isna().any() or not lad["ladcd"].is_unique:
        return False, float("inf"), 1
    rows = []
    for (ladcd, ladnm), group in lsoa.groupby(["ladcd", "ladnm"], sort=True):
        broad = _as_nullable_boolean(group["hidden_fuel_price_exposure_broad"]).fillna(False).astype(bool)
        strict = _as_nullable_boolean(group["hidden_fuel_price_exposure_strict"]).fillna(False).astype(bool)
        status = group["hidden_exposure_assessability_status"].astype(str)
        rows.append(
            {
                "ladcd": ladcd,
                "ladnm": ladnm,
                "lsoa_count": len(group),
                "high_support_lsoa_count": int(status.eq("hidden_exposure_assessable_high_support").sum()),
                "bounded_support_lsoa_count": int(status.eq("hidden_exposure_bounded_incomplete_support").sum()),
                "not_assessable_lsoa_count": int(status.eq("hidden_exposure_not_assessable").sum()),
                "broad_hidden_exposure_lsoa_count": int(broad.sum()),
                "strict_hidden_exposure_lsoa_count": int(strict.sum()),
                "official_households_located_in_broad_lsoas": float(group.loc[broad.to_numpy(), "official_fuel_poverty_households_2024"].sum()),
                "official_households_located_in_strict_lsoas": float(group.loc[strict.to_numpy(), "official_fuel_poverty_households_2024"].sum()),
                "coverage_properties_located_in_broad_lsoas": int(group.loc[broad.to_numpy(), "coverage_property_count"].sum()),
                "core_properties_located_in_broad_lsoas": int(group.loc[broad.to_numpy(), "core_risk_eligible_count"].sum()),
            }
        )
    expected = pd.DataFrame(rows)
    if set(expected["ladcd"].astype(str)) != set(lad["ladcd"].astype(str)):
        return False, float("inf"), abs(len(expected) - len(lad))
    joined = expected.merge(lad, on=["ladcd", "ladnm"], suffixes=("_expected", "_observed"), validate="one_to_one")
    columns = [column for column in expected if column not in {"ladcd", "ladnm"}]
    maximum = max(
        float(np.max(np.abs(pd.to_numeric(joined[f"{column}_expected"]) - pd.to_numeric(joined[f"{column}_observed"]))))
        for column in columns
    )
    return maximum <= 1e-10, maximum, 0


def _composition_check(
    composition: pd.DataFrame, diagnostics: pd.DataFrame
) -> tuple[bool, float, int]:
    summary_type = composition.get(
        "summary_type", pd.Series("categorical_share", index=composition.index)
    ).astype(str)
    categorical = composition.loc[summary_type.eq("categorical_share")].copy()
    required = {
        "lsoa21cd",
        "msoa21cd",
        "ladcd",
        "ladnm",
        "population",
        "dimension",
        "group_value",
        "property_count",
        "population_property_count",
        "share",
    }
    if not required <= set(categorical) or categorical.empty:
        return False, float("inf"), len(required - set(categorical))
    duplicate = int(categorical.duplicated(["lsoa21cd", "population", "dimension", "group_value"]).sum())
    count = pd.to_numeric(categorical["property_count"], errors="coerce")
    denominator = pd.to_numeric(categorical["population_property_count"], errors="coerce")
    share = pd.to_numeric(categorical["share"], errors="coerce")
    maximum = float(np.nanmax(np.abs(share - count / denominator)))
    grouped = categorical.assign(_share=share, _count=count).groupby(["lsoa21cd", "population", "dimension"], sort=True).agg(share_sum=("_share", "sum"), count_sum=("_count", "sum"), denominators=("population_property_count", "nunique"), denominator=("population_property_count", "first"))
    maximum = max(maximum, float(np.max(np.abs(grouped["share_sum"] - 1.0))), float(np.max(np.abs(grouped["count_sum"] - grouped["denominator"]))))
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
    pooled = np.sqrt((expected["core_share"] * (1 - expected["core_share"]) + expected["coverage_share"] * (1 - expected["coverage_share"])) / 2.0)
    expected["standardised_difference"] = np.where(pooled > 0, expected["core_minus_coverage_share"] / pooled, 0.0)
    keys = ["lsoa21cd", "msoa21cd", "ladcd", "ladnm", "dimension", "group_value"]
    if not set(keys) <= set(diagnostics):
        return False, float("inf"), duplicate + 1
    joined = expected.merge(diagnostics, on=keys, suffixes=("_expected", "_observed"), validate="one_to_one")
    for column in ("core_share", "coverage_share", "core_minus_coverage_share", "standardised_difference"):
        maximum = max(maximum, float(np.nanmax(np.abs(pd.to_numeric(joined[f"{column}_expected"]) - pd.to_numeric(joined[f"{column}_observed"])))) )
    numeric = composition.loc[summary_type.eq("numeric_stock_summary")]
    numeric_invalid = 0
    if not numeric.empty:
        nonmissing = pd.to_numeric(numeric["nonmissing_property_count"], errors="coerce")
        missing = pd.to_numeric(numeric["missing_property_count"], errors="coerce")
        total = pd.to_numeric(numeric["population_property_count"], errors="coerce")
        numeric_invalid = int((nonmissing + missing != total).sum())
    return duplicate == 0 and numeric_invalid == 0 and len(joined) == len(expected) == len(diagnostics) and grouped["denominators"].eq(1).all() and maximum <= 1e-10, maximum, duplicate + numeric_invalid


def _mechanism_check(frame: pd.DataFrame) -> tuple[bool, float, int]:
    columns = (
        "mean_unit_electricity_burden_contribution",
        "mean_unit_gas_burden_contribution",
        "mean_unit_oil_burden_contribution",
        "mean_standing_total_burden_contribution",
        "mean_zero_floor_burden_contribution",
    )
    required = {"lsoa21cd", "mean_total_uplift_burden_contribution", *columns}
    if not required <= set(frame) or frame["lsoa21cd"].isna().any() or not frame["lsoa21cd"].is_unique:
        return False, float("inf"), len(required - set(frame)) + 1
    reconstructed = (
        pd.to_numeric(frame[columns[0]], errors="coerce")
        + pd.to_numeric(frame[columns[1]], errors="coerce")
        + pd.to_numeric(frame[columns[2]], errors="coerce").fillna(0.0)
        + pd.to_numeric(frame[columns[3]], errors="coerce")
        + pd.to_numeric(frame[columns[4]], errors="coerce")
    )
    difference = float(np.max(np.abs(reconstructed - pd.to_numeric(frame["mean_total_uplift_burden_contribution"], errors="coerce"))))
    quantile_fields = [column for column in frame if re.search(r"(?:P90|quantile).*contribution|contribution.*(?:P90|quantile)", column, re.IGNORECASE)]
    mixture_ok = "mixture_scenario_count" not in frame or pd.to_numeric(frame["mixture_scenario_count"], errors="coerce").eq(3).all()
    return difference <= 1e-10 and not quantile_fields and mixture_ok, difference, len(quantile_fields)


def _archetype_check(frame: pd.DataFrame) -> tuple[bool, int]:
    required = {"ladcd", "archetype", "property_count", "archetype_publication_status"}
    if not required <= set(frame):
        return False, len(required - set(frame))
    count = pd.to_numeric(frame["property_count"], errors="coerce")
    status = frame["archetype_publication_status"].astype(str)
    unsafe = int((status.eq("publishable") & count.lt(PUBLIC_CELL_MINIMUM)).sum())
    unsafe += int((status.eq("pooled_small_cell") & ~frame["archetype"].astype(str).eq("suppressed_small_cell_pool")).sum())
    unsafe += int(count.isna().sum() + count.le(0).sum())
    return unsafe == 0, unsafe


def _weighted_inverse_cdf(values: pd.Series, weights: pd.Series, quantile: float) -> float:
    grouped = (
        pd.DataFrame(
            {
                "value": pd.to_numeric(values, errors="coerce"),
                "weight": pd.to_numeric(weights, errors="coerce"),
            }
        )
        .groupby("value", sort=True, as_index=False)["weight"]
        .sum()
    )
    cumulative = grouped["weight"].cumsum() / grouped["weight"].sum()
    position = min(
        int(np.searchsorted(cumulative.to_numpy(), float(quantile), side="left")),
        len(grouped) - 1,
    )
    return float(grouped.iloc[position]["value"])


def _sensitivity_check(
    frame: pd.DataFrame, lsoa: pd.DataFrame
) -> tuple[bool, int]:
    lsoa_count = len(lsoa)
    registry = pd.read_csv(SENSITIVITY_REGISTRY, dtype="string", keep_default_na=False)
    expected = set(registry["sensitivity_id"].astype(str))
    if "sensitivity_id" not in frame or frame["sensitivity_id"].isna().any() or not frame["sensitivity_id"].is_unique:
        return False, 1
    observed = set(frame["sensitivity_id"].astype(str))
    invalid = len(expected.symmetric_difference(observed))
    family = registry.set_index("sensitivity_id")["family"].to_dict()
    for row in frame.itertuples(index=False):
        if str(row.sensitivity_family) != str(family.get(str(row.sensitivity_id))) or str(row.qa_status) != "PASS":
            invalid += 1
        if str(row.comparison_status) == "class_comparison_available":
            for column in ("broad_transition_counts", "strict_transition_counts"):
                try:
                    payload = json.loads(str(getattr(row, column)))
                    if sum(int(value) for value in payload.values()) != int(lsoa_count):
                        invalid += 1
                except Exception:
                    invalid += 1
    try:
        pooled = frame.loc[frame["sensitivity_id"].astype(str).eq("equal_lad_pool")].iloc[0]
        assessable = pd.to_numeric(
            lsoa["core_eligible_share_of_coverage"], errors="coerce"
        ).ge(0.50)
        selected = lsoa.loc[assessable].copy()
        counts = selected.groupby("ladcd", sort=True).size()
        if len(counts) != 6:
            invalid += 1
        weights = selected["ladcd"].map(
            {ladcd: 1.0 / (6.0 * count) for ladcd, count in counts.items()}
        )
        if not np.isclose(weights.sum(), 1.0, atol=1e-12) or not np.allclose(
            weights.groupby(selected["ladcd"]).sum(), 1.0 / 6.0, atol=1e-12
        ):
            invalid += 1
        risk = pd.to_numeric(
            selected["mean_property_FPaR_P90_core_eligible"], errors="coerce"
        )
        official = pd.to_numeric(
            selected["official_fuel_poverty_rate_2024"], errors="coerce"
        )
        risk_cut = _weighted_inverse_cdf(risk, weights, 0.75)
        broad_cut = _weighted_inverse_cdf(official, weights, 0.75)
        strict_cut = _weighted_inverse_cdf(official, weights, 0.25)
        broad = risk.ge(risk_cut) & official.lt(broad_cut)
        strict = risk.ge(risk_cut) & official.le(strict_cut)
        direction = json.loads(str(pooled["continuous_direction_summary"]))
        if not {"risk_cut", "not_high_cut", "strict_low_cut"} <= set(direction):
            invalid += 1
        for key, value in {
            "risk_cut": risk_cut,
            "not_high_cut": broad_cut,
            "strict_low_cut": strict_cut,
        }.items():
            if key in direction and not np.isclose(float(direction[key]), value, atol=1e-12):
                invalid += 1
        if int(pooled["broad_class_comparison_count"]) != int(broad.sum()):
            invalid += 1
        if int(pooled["strict_class_comparison_count"]) != int(strict.sum()):
            invalid += 1
    except Exception:
        invalid += 1
    return invalid == 0, invalid


def _fixed_effect_dummies(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame["ladcd"].astype("string")
    dummies = pd.get_dummies(values, prefix="ladcd", drop_first=True, dtype=float)
    return dummies.reindex(sorted(dummies.columns), axis=1)


def _robust_scale(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    q25, q75 = numeric.quantile([0.25, 0.75], interpolation="linear")
    if numeric.isna().any() or not np.isfinite(numeric).all() or q75 <= q25:
        raise ValueError("independent model scaling failed")
    return (numeric - numeric.median()) / (q75 - q25)


def _deterministic_folds(frame: pd.DataFrame) -> pd.Series:
    mapping = {}
    pairs = frame[["msoa21cd", "ladcd"]].drop_duplicates()
    if pairs["msoa21cd"].duplicated().any():
        raise ValueError("independent fold cluster crosses LAD")
    for ladcd, group in pairs.groupby("ladcd", sort=True):
        ids = sorted(
            group["msoa21cd"].astype(str),
            key=lambda value: sha256(f"20260804|{ladcd}|{value}".encode()).hexdigest(),
        )
        if len(ids) < 5:
            raise ValueError("independent fold stratum has fewer than five clusters")
        for position, value in enumerate(ids):
            mapping[value] = position % 5
    result = frame["msoa21cd"].astype(str).map(mapping)
    if result.isna().any():
        raise ValueError("independent fold assignment is incomplete")
    return result.astype("int64")


def _cv_r2(frame: pd.DataFrame, outcome: str, predictors: tuple[str, ...], folds: pd.Series) -> float:
    y = pd.to_numeric(frame[outcome], errors="coerce").to_numpy(dtype=float)
    x = frame.loc[:, list(predictors)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(x)), x])
    residual = 0.0
    reference = 0.0
    for fold in sorted(folds.unique()):
        test = folds.to_numpy() == fold
        train = ~test
        coefficients, *_ = np.linalg.lstsq(x[train], y[train], rcond=None)
        residual += float(np.square(y[test] - x[test] @ coefficients).sum())
        reference += float(np.square(y[test] - y[train].mean()).sum())
    return 1.0 - residual / reference


def _independent_profile_group_statistics(
    frame: pd.DataFrame,
    *,
    value_col: str,
    group_col: str,
    strata_col: str,
    equal_strata: bool,
) -> dict[str, float | int]:
    values = pd.to_numeric(frame[value_col], errors="coerce")
    groups = _as_nullable_boolean(frame[group_col])
    if values.isna().any() or groups.isna().any() or not np.isfinite(values).all():
        raise ValueError("profile inputs are incomplete")

    def summarise(selected: pd.Series) -> tuple[float, float, float, float]:
        if selected.empty:
            return np.nan, np.nan, np.nan, np.nan
        q25, median, q75 = selected.quantile(
            [0.25, 0.50, 0.75], interpolation="linear"
        )
        return float(selected.mean()), float(q25), float(median), float(q75)

    if equal_strata:
        member_rows: list[tuple[float, float, float, float]] = []
        comparator_rows: list[tuple[float, float, float, float]] = []
        for _, index in frame.groupby(strata_col, sort=True).groups.items():
            selected_values = values.loc[index]
            selected_groups = groups.loc[index].astype(bool)
            member_rows.append(summarise(selected_values.loc[selected_groups]))
            comparator_rows.append(summarise(selected_values.loc[~selected_groups]))
        member_array = np.asarray(member_rows, dtype=float)
        comparator_array = np.asarray(comparator_rows, dtype=float)
        member = tuple(np.mean(member_array, axis=0))
        comparator = tuple(np.mean(comparator_array, axis=0))
        profile_lad_count = len(member_rows)
    else:
        boolean_groups = groups.astype(bool)
        member = summarise(values.loc[boolean_groups])
        comparator = summarise(values.loc[~boolean_groups])
        profile_lad_count = 1
    return {
        "member_count": int(groups.astype(bool).sum()),
        "comparator_count": int((~groups.astype(bool)).sum()),
        "member_mean": member[0],
        "member_q25": member[1],
        "member_median": member[2],
        "member_q75": member[3],
        "member_iqr": member[3] - member[1],
        "comparator_mean": comparator[0],
        "comparator_q25": comparator[1],
        "comparator_median": comparator[2],
        "comparator_q75": comparator[3],
        "comparator_iqr": comparator[3] - comparator[1],
        "profile_lad_count": int(profile_lad_count),
    }


def _independent_cluster_bootstrap_contrast(
    frame: pd.DataFrame,
    *,
    value_col: str,
    group_col: str,
    cluster_col: str,
    strata_col: str,
    draws: int,
    seed: int,
) -> dict[str, object]:
    values = pd.to_numeric(frame[value_col], errors="coerce")
    groups = _as_nullable_boolean(frame[group_col])
    if values.isna().any() or groups.isna().any() or not np.isfinite(values).all():
        raise ValueError("profile contrast inputs are incomplete")
    boolean_groups = groups.astype(bool)
    stratum_estimates: list[float] = []
    for stratum, index in frame.groupby(strata_col, sort=True).groups.items():
        selected_values = values.loc[index]
        selected_groups = boolean_groups.loc[index]
        if selected_groups.sum() == 0 or (~selected_groups).sum() == 0:
            raise ValueError(f"profile contrast lacks both groups in {stratum}")
        stratum_estimates.append(
            float(selected_values.loc[selected_groups].mean())
            - float(selected_values.loc[~selected_groups].mean())
        )
    estimate = float(np.mean(stratum_estimates))

    work = frame[[cluster_col, strata_col]].copy()
    work["_value"] = values.to_numpy(dtype=float)
    work["_group"] = boolean_groups.to_numpy(dtype=bool)
    pairs = work[[cluster_col, strata_col]].drop_duplicates()
    if pairs[cluster_col].duplicated().any():
        raise ValueError("profile cluster crosses strata")
    summaries: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for _, stratum in work.groupby(strata_col, sort=True):
        rows: list[tuple[float, int, float, int]] = []
        for _, cluster in stratum.groupby(cluster_col, sort=True):
            member = cluster["_group"].to_numpy(dtype=bool)
            cluster_values = cluster["_value"].to_numpy(dtype=float)
            rows.append(
                (
                    float(cluster_values[~member].sum()),
                    int((~member).sum()),
                    float(cluster_values[member].sum()),
                    int(member.sum()),
                )
            )
        array = np.asarray(rows, dtype=float)
        if len(array) < 2:
            raise ValueError("profile stratum has fewer than two clusters")
        summaries.append((array[:, 0], array[:, 1], array[:, 2], array[:, 3]))

    rng = np.random.default_rng(int(seed))
    simulated: list[float] = []
    failed = 0
    for _ in range(int(draws)):
        differences: list[float] = []
        for sum_zero, count_zero, sum_one, count_one in summaries:
            sampled = rng.integers(0, len(sum_zero), size=len(sum_zero))
            denominator_zero = float(count_zero[sampled].sum())
            denominator_one = float(count_one[sampled].sum())
            if denominator_zero <= 0 or denominator_one <= 0:
                differences = []
                break
            differences.append(
                float(sum_one[sampled].sum() / denominator_one)
                - float(sum_zero[sampled].sum() / denominator_zero)
            )
        if differences:
            simulated.append(float(np.mean(differences)))
        else:
            failed += 1
    minimum_success = max(20, int(np.ceil(int(draws) * 0.80)))
    if len(simulated) < minimum_success:
        return {
            "estimate": estimate,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "bootstrap_draws": int(draws),
            "bootstrap_successful_draws": len(simulated),
            "bootstrap_failed_draws": failed,
            "model_status": "not_fit_insufficient_bootstrap_draws",
        }
    low, high = np.quantile(
        np.asarray(simulated, dtype=float), [0.025, 0.975], method="linear"
    )
    return {
        "estimate": estimate,
        "ci_low": float(min(low, estimate)),
        "ci_high": float(max(high, estimate)),
        "bootstrap_draws": int(draws),
        "bootstrap_successful_draws": len(simulated),
        "bootstrap_failed_draws": failed,
        "model_status": "fit_descriptive_cluster_bootstrap",
    }


def _reconstruct_model_input(
    lsoa: pd.DataFrame,
    composition: pd.DataFrame,
    mechanism: pd.DataFrame,
) -> pd.DataFrame:
    summary_type = composition.get(
        "summary_type", pd.Series("categorical_share", index=composition.index)
    ).astype(str)
    categorical = composition.loc[
        summary_type.eq("categorical_share")
        & composition["population"].astype(str).eq("core")
        & composition["dimension"].astype(str).isin(COMPOSITION_REFERENCE_CATEGORIES)
    ].copy()
    categorical["design_column"] = (
        categorical["dimension"].astype(str)
        + "__"
        + categorical["group_value"].astype(str)
    )
    matrix = categorical.pivot(
        index="lsoa21cd", columns="design_column", values="share"
    ).fillna(0.0)
    references = [
        f"{dimension}__{value}"
        for dimension, value in COMPOSITION_REFERENCE_CATEGORIES.items()
    ]
    if not set(references) <= set(matrix):
        raise ValueError("missing composition references")
    matrix = (
        matrix.drop(columns=references)
        .reindex(sorted(set(matrix.columns) - set(references)), axis=1)
        .reset_index()
    )
    numeric = composition.loc[
        summary_type.eq("numeric_stock_summary")
        & composition["population"].astype(str).eq("core")
    ].copy()
    numeric["stock_column"] = (
        "stock__" + numeric["group_value"].astype(str) + "__mean"
    )
    stock = numeric.pivot(
        index="lsoa21cd", columns="stock_column", values="mean"
    ).reset_index()
    profile = mechanism.drop(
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
    model = (
        lsoa.merge(profile, on="lsoa21cd", validate="one_to_one")
        .merge(matrix, on="lsoa21cd", validate="one_to_one")
        .merge(stock, on="lsoa21cd", validate="one_to_one")
    )
    model = model.loc[model["robust_visibility_misalignment"].notna()].copy()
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
    return model


def _reconstruct_fixture_profile_input(
    lsoa: pd.DataFrame, mechanism: pd.DataFrame
) -> pd.DataFrame:
    """Rebuild the reduced profile frame used only by sealed tiny fixtures."""
    profile = mechanism.drop(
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
    model = model.loc[model["robust_visibility_misalignment"].notna()].copy()
    if "income_dist_msoa_mean_mean_income" in model:
        model["income_log_mean"] = np.log(
            pd.to_numeric(
                model["income_dist_msoa_mean_mean_income"], errors="coerce"
            )
        )
    if {
        "income_dist_msoa_mean_q10",
        "income_dist_msoa_mean_mean_income",
    } <= set(model):
        model["income_q10_share_of_mean"] = (
            model["income_dist_msoa_mean_q10"]
            / model["income_dist_msoa_mean_mean_income"]
        )
    if {
        "income_dist_msoa_mean_q10",
        "income_dist_msoa_mean_q90",
    } <= set(model):
        model["income_log_q90_q10_ratio"] = np.log(
            model["income_dist_msoa_mean_q90"]
            / model["income_dist_msoa_mean_q10"]
        )
    return model


def _descriptive_profile_reconstruction_check(
    model: pd.DataFrame, results: pd.DataFrame
) -> tuple[bool, str]:
    metadata_columns = (
        "registered_profile_variables_json",
        "registered_profile_blocks_json",
        "registered_profile_scopes_json",
        "registered_profile_lad_count",
        "registered_profile_bootstrap_draws",
    )
    if any(column not in results for column in metadata_columns):
        return False, "profile metadata missing"
    if any(results[column].nunique(dropna=False) != 1 for column in metadata_columns):
        return False, "profile metadata non-unique"
    try:
        variables = [
            str(value)
            for value in json.loads(
                str(results["registered_profile_variables_json"].iloc[0])
            )
        ]
        blocks = {
            str(key): [str(value) for value in values]
            for key, values in json.loads(
                str(results["registered_profile_blocks_json"].iloc[0])
            ).items()
        }
        scopes = {
            str(key): {
                "visibility_col": str(value["visibility_col"]),
                "member_col": str(value["member_col"]),
            }
            for key, value in json.loads(
                str(results["registered_profile_scopes_json"].iloc[0])
            ).items()
        }
        registered_lad_count = int(results["registered_profile_lad_count"].iloc[0])
        draws = int(results["registered_profile_bootstrap_draws"].iloc[0])
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        return False, "profile metadata invalid"
    flattened = [variable for block_variables in blocks.values() for variable in block_variables]
    if (
        not variables
        or variables != flattened
        or len(variables) != len(set(variables))
        or not scopes
        or draws <= 0
    ):
        return False, "profile registry invalid"
    required = {
        "ladcd",
        "ladnm",
        "msoa21cd",
        *variables,
        *(value for spec in scopes.values() for value in spec.values()),
    }
    if not required <= set(model):
        return False, f"profile model columns missing: {sorted(required - set(model))}"
    lad_values = sorted(model["ladcd"].astype(str).unique())
    if len(lad_values) != registered_lad_count:
        return False, "profile LAD registry differs"
    names = model[["ladcd", "ladnm"]].drop_duplicates()
    if names["ladcd"].astype(str).duplicated().any():
        return False, "profile LAD names differ"
    name_by_lad = dict(
        zip(names["ladcd"].astype(str), names["ladnm"].astype(str))
    )
    block_by_variable = {
        variable: block_id
        for block_id, block_variables in blocks.items()
        for variable in block_variables
    }
    numeric_sources: dict[str, pd.Series] = {}
    scale_metadata: dict[str, tuple[float, float]] = {}
    scaled_sources: dict[str, pd.Series | None] = {}
    for variable in variables:
        numeric = pd.to_numeric(model[variable], errors="coerce")
        if numeric.isna().any() or not np.isfinite(numeric).all():
            return False, f"profile variable invalid: {variable}"
        q25, q75 = numeric.quantile([0.25, 0.75], interpolation="linear")
        median = float(numeric.median())
        iqr = float(q75 - q25)
        numeric_sources[variable] = numeric
        scale_metadata[variable] = median, iqr
        scaled_sources[variable] = None if iqr <= 0 else (numeric - median) / iqr

    expected_rows: list[dict[str, object]] = []
    for scope, spec in scopes.items():
        visibility = _as_nullable_boolean(model[spec["visibility_col"]])
        member = _as_nullable_boolean(model[spec["member_col"]])
        if visibility.isna().any() or member.isna().any():
            return False, f"profile class input invalid: {scope}"
        visible_index = model.index[visibility.astype(bool)]
        if visible_index.empty:
            return False, f"profile scope empty: {scope}"
        for variable in variables:
            work = model.loc[visible_index, ["msoa21cd", "ladcd"]].copy()
            work["_profile_raw"] = numeric_sources[variable].loc[
                visible_index
            ].to_numpy(dtype=float)
            work["_profile_member"] = member.loc[visible_index].to_numpy(dtype=bool)
            scaled = scaled_sources[variable]
            if scaled is not None:
                work["_profile_scaled"] = scaled.loc[visible_index].to_numpy(
                    dtype=float
                )
            levels: list[tuple[str, str, str, pd.DataFrame, bool]] = [
                ("equal_lad", "__equal_lad__", "Equal-LAD pooled", work, True)
            ]
            levels.extend(
                (
                    "lad",
                    ladcd,
                    name_by_lad[ladcd],
                    work.loc[work["ladcd"].astype(str).eq(ladcd)].copy(),
                    False,
                )
                for ladcd in lad_values
            )
            for level, ladcd, ladnm, selected, equal_strata in levels:
                statistics = _independent_profile_group_statistics(
                    selected,
                    value_col="_profile_raw",
                    group_col="_profile_member",
                    strata_col="ladcd",
                    equal_strata=equal_strata,
                )
                median, iqr = scale_metadata[variable]
                if iqr <= 0:
                    contrast = {
                        "estimate": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "bootstrap_draws": 0,
                        "bootstrap_successful_draws": 0,
                        "bootstrap_failed_draws": 0,
                        "model_status": "not_fit_zero_iqr_profile_variable",
                    }
                elif statistics["member_count"] <= 0 or statistics["comparator_count"] <= 0:
                    contrast = {
                        "estimate": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "bootstrap_draws": 0,
                        "bootstrap_successful_draws": 0,
                        "bootstrap_failed_draws": 0,
                        "model_status": "not_fit_missing_profile_group",
                    }
                else:
                    try:
                        contrast = _independent_cluster_bootstrap_contrast(
                            selected,
                            value_col="_profile_scaled",
                            group_col="_profile_member",
                            cluster_col="msoa21cd",
                            strata_col="ladcd",
                            draws=draws,
                            seed=RANDOM_SEED,
                        )
                    except ValueError:
                        contrast = {
                            "estimate": np.nan,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                            "bootstrap_draws": draws,
                            "bootstrap_successful_draws": 0,
                            "bootstrap_failed_draws": draws,
                            "model_status": "not_fit_descriptive_profile:ValueError",
                        }
                expected_rows.append(
                    {
                        "model_id": f"{scope}_class_comparator_profile",
                        "model_family": "descriptive_class_comparator_profile",
                        "outcome": variable,
                        "term": block_by_variable[variable],
                        "coefficient": contrast["estimate"],
                        "std_error": np.nan,
                        "ci_low": contrast["ci_low"],
                        "ci_high": contrast["ci_high"],
                        "p_value": np.nan,
                        "model_role": "unadjusted_class_comparator_profile",
                        "model_status": contrast["model_status"],
                        "n_observations": len(selected),
                        "n_clusters": selected["msoa21cd"].nunique(),
                        "bootstrap_draws": contrast["bootstrap_draws"],
                        "bootstrap_successful_draws": contrast[
                            "bootstrap_successful_draws"
                        ],
                        "bootstrap_failed_draws": contrast["bootstrap_failed_draws"],
                        "profile_scope": scope,
                        "profile_level": level,
                        "profile_ladcd": ladcd,
                        "profile_ladnm": ladnm,
                        "profile_variable": variable,
                        "profile_block_id": block_by_variable[variable],
                        "profile_visibility_column": spec["visibility_col"],
                        "profile_member_column": spec["member_col"],
                        "standardisation": "global_median_iqr",
                        "standardisation_median": median,
                        "standardisation_iqr": iqr,
                        "standardised_mean_difference": contrast["estimate"],
                        **statistics,
                    }
                )

    expected = pd.DataFrame(expected_rows)
    observed = results.loc[
        results["model_family"].astype(str).eq(
            "descriptive_class_comparator_profile"
        )
    ].copy()
    keys = ["profile_scope", "profile_variable", "profile_level", "profile_ladcd"]
    if not set(expected) <= set(observed):
        return False, f"profile columns missing: {sorted(set(expected) - set(observed))}"
    if observed.duplicated(keys).any() or len(observed) != len(expected):
        return False, "profile key cardinality differs"
    expected_keys = set(map(tuple, expected[keys].astype(str).to_numpy()))
    observed_keys = set(map(tuple, observed[keys].astype(str).to_numpy()))
    if observed_keys != expected_keys:
        return False, "profile keys differ"
    expected = expected.sort_values(keys, kind="mergesort").reset_index(drop=True)
    observed = observed.sort_values(keys, kind="mergesort").reset_index(drop=True)
    string_columns = [
        column
        for column in expected
        if column
        not in {
            "coefficient",
            "std_error",
            "ci_low",
            "ci_high",
            "p_value",
            "n_observations",
            "n_clusters",
            "bootstrap_draws",
            "bootstrap_successful_draws",
            "bootstrap_failed_draws",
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
    ]
    for column in string_columns:
        left = expected[column].astype("string").fillna("<NA>")
        right = observed[column].astype("string").fillna("<NA>")
        if not left.equals(right):
            return False, f"profile string field differs: {column}"
    maximum_difference = 0.0
    for column in set(expected) - set(string_columns):
        left = pd.to_numeric(expected[column], errors="coerce").to_numpy(dtype=float)
        right = pd.to_numeric(observed[column], errors="coerce").to_numpy(dtype=float)
        if not np.allclose(left, right, rtol=0.0, atol=1e-10, equal_nan=True):
            finite = np.isfinite(left) & np.isfinite(right)
            difference = (
                float(np.max(np.abs(left[finite] - right[finite])))
                if finite.any()
                else float("inf")
            )
            return False, f"profile numeric field differs: {column}; max_abs={difference}"
        finite = np.isfinite(left) & np.isfinite(right)
        if finite.any():
            maximum_difference = max(
                maximum_difference, float(np.max(np.abs(left[finite] - right[finite])))
            )
    return True, f"descriptive_profiles_reconstruct; max_abs={maximum_difference}"


def _model_check(
    lsoa: pd.DataFrame,
    composition: pd.DataFrame,
    mechanism: pd.DataFrame,
    results: pd.DataFrame,
) -> tuple[bool, str]:
    required_ids = {
        "continuous_misalignment_association",
        "four_block_cross_validated_association",
        "baseline_burden_pathway_association",
        "price_uplift_pathway_association",
        "new_crossing_pathway_association",
        "support_composition_pathway_association",
    }
    if not required_ids <= set(results.get("model_id", pd.Series(dtype=str)).astype(str)):
        return False, "missing model families"
    text = results.astype("string").fillna("").agg(" ".join, axis=1)
    if text.str.contains(r"\bcausal(?:ity)?\b|causal effect|policy impact", case=False, regex=True).any():
        return False, "causal language"
    hashes = results["model_matrix_sha256"].astype(str)
    folds_hash = results["fold_assignment_sha256"].astype(str)
    if hashes.nunique() != 1 or folds_hash.nunique() != 1:
        return False, "non-unique model hashes"
    try:
        predictors = tuple(json.loads(str(results["registered_predictors_json"].iloc[0])))
        fixed_columns = tuple(json.loads(str(results["registered_fixed_effect_columns_json"].iloc[0])))
    except Exception:
        return False, "invalid predictor metadata"
    try:
        model = (
            _reconstruct_model_input(lsoa, composition, mechanism)
            if predictors
            else _reconstruct_fixture_profile_input(lsoa, mechanism)
        )
    except (KeyError, ValueError, TypeError) as exc:
        return False, f"model input reconstruction failed: {type(exc).__name__}: {exc}"
    profile_ok, profile_detail = _descriptive_profile_reconstruction_check(
        model, results
    )
    if not profile_ok:
        return False, profile_detail
    if not predictors:
        # Tiny fixtures use a sealed empty reference matrix.
        contributions = results.loc[results["model_id"].astype(str).eq("four_block_cross_validated_association")]
        total = pd.to_numeric(contributions["coefficient"], errors="coerce").sum()
        target = pd.to_numeric(contributions["full_minus_control_cv_r2"], errors="coerce").iloc[0]
        valid_fixture = (
            len(contributions) == 4
            and set(contributions["term"].astype(str)) == set(BLOCK_NAMES)
            and np.isclose(total, target, atol=1e-10)
        )
        return valid_fixture, f"fixture_reference; {profile_detail}"
    for predictor in predictors:
        if not predictor.startswith("z__"):
            return False, f"unexpected predictor {predictor}"
        source = predictor[3:]
        if source not in model:
            return False, f"missing predictor source {source}"
        model[predictor] = _robust_scale(model[source])
    fixed = _fixed_effect_dummies(model)
    if tuple(fixed.columns.astype(str)) != fixed_columns:
        return False, "fixed-effect columns differ"
    matrix_columns = ["lsoa21cd", "ladcd", "msoa21cd", "robust_visibility_misalignment", *predictors]
    matrix_frame = pd.concat([model[matrix_columns], fixed], axis=1)
    matrix_bytes = matrix_frame.sort_values("lsoa21cd", kind="mergesort").to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    if sha256(matrix_bytes).hexdigest() != hashes.iloc[0]:
        return False, "model matrix hash differs"
    fold = _deterministic_folds(model)
    fold_bytes = pd.DataFrame({"msoa21cd": model["msoa21cd"].astype(str), "fold": fold}).drop_duplicates().sort_values("msoa21cd", kind="mergesort").to_csv(index=False, lineterminator="\n").encode()
    if sha256(fold_bytes).hexdigest() != folds_hash.iloc[0]:
        return False, "fold hash differs"
    x = pd.concat([model.loc[:, list(predictors)].astype(float), fixed], axis=1)
    x = sm.add_constant(x, has_constant="add")
    y = pd.to_numeric(model["robust_visibility_misalignment"], errors="coerce")
    fit = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": model["msoa21cd"].astype(str)})
    published = results.loc[results["model_id"].astype(str).eq("continuous_misalignment_association")].set_index("term")
    if set(fit.params.index.astype(str)) != set(published.index.astype(str)):
        return False, "primary model terms differ"
    coefficient_difference = max(abs(float(fit.params[term]) - float(published.loc[term, "coefficient"])) for term in fit.params.index)
    if coefficient_difference > 1e-10:
        return False, f"primary coefficient max_abs={coefficient_difference}"
    contributions = results.loc[results["model_id"].astype(str).eq("four_block_cross_validated_association")]
    if len(contributions) != 4 or set(contributions["term"].astype(str)) != set(BLOCK_NAMES) or not pd.to_numeric(contributions["ordering_count"], errors="coerce").eq(24).all():
        return False, "four-block rows differ"
    if not np.isclose(pd.to_numeric(contributions["coefficient"], errors="coerce").sum(), pd.to_numeric(contributions["full_minus_control_cv_r2"], errors="coerce").iloc[0], atol=1e-10):
        return False, "block contributions do not telescope"
    return (
        True,
        f"matrix_fold_primary_fit_block_total_and_{profile_detail}",
    )


def _spatial_check(frame: pd.DataFrame) -> tuple[bool, str]:
    status = set(frame.get("spatial_status", pd.Series(dtype=str)).astype(str))
    if status == {"not_built_no_approved_geometry"}:
        return len(frame) == 1 and int(pd.to_numeric(frame["permutation_count"], errors="coerce").iloc[0]) == 0, "not_built"
    if status != {"built_approved_geometry"} or len(frame) != 6:
        return False, str(status)
    p = pd.to_numeric(frame["permutation_p_two_sided"], errors="coerce").to_numpy(dtype=float)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adjusted_ranked = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    adjusted = np.empty_like(p)
    adjusted[order] = np.clip(adjusted_ranked, 0, 1)
    observed = pd.to_numeric(frame["permutation_p_bh_six_lads"], errors="coerce").to_numpy(dtype=float)
    return pd.to_numeric(frame["permutation_count"], errors="coerce").eq(999).all() and np.allclose(adjusted, observed, atol=1e-12), "built_bh_reconstructed"


def _metadata_check(run: Path, frames: dict[str, pd.DataFrame]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    symlinks = [path.relative_to(run).as_posix() for path in run.rglob("*") if path.is_symlink()]
    failures.extend(f"symlink:{path}" for path in symlinks)
    dictionary_path = run / "qa" / "data_dictionary.csv"
    try:
        dictionary = pd.read_csv(dictionary_path)
        expected = {(name, str(column)) for name, frame in frames.items() for column in frame.columns}
        observed = set(zip(dictionary["artifact_name"], dictionary["column_name"]))
        if observed != expected or dictionary.duplicated(["artifact_name", "column_name"]).any():
            failures.append("data_dictionary")
        official = dictionary["column_name"].astype(str).str.contains("official_fuel_poverty")
        if dictionary.loc[official, "official_statistics_caution"].isna().any():
            failures.append("data_dictionary_official_caution")
    except Exception:
        failures.append("data_dictionary_unreadable")
    expected_registries = {source.name for source, _, _ in REGISTRY_CONTRACTS} | {"housing_group_registry.csv"}
    observed_registries = {path.name for path in (run / "qa").glob("*_registry.csv") if path.is_file()}
    if not expected_registries <= observed_registries:
        failures.append("registry_copies")
    notes = {
        "build_notes.md": ("structural required-energy", "not an observed household bill"),
        "construct_interpretation.md": ("not a household diagnosis", "not causal"),
        "official_statistics_limitations.md": ("2024", "2026", "no exact"),
        "policy_visibility_boundary.md": ("does not establish policy", "blind spot"),
        "wp6_manuscript_handoff.md": ("unauthorised", "intervention"),
    }
    for name, phrases in notes.items():
        path = run / "notes" / name
        text = path.read_text(encoding="utf-8").casefold() if path.is_file() else ""
        if any(phrase.casefold() not in text for phrase in phrases):
            failures.append(f"note:{name}")
    direct = re.compile(r"(?:address|postcode|uprn|certificate|source_row|property_id)", re.IGNORECASE)
    rank = re.compile(r"(?:fuel_poverty_rank|fuel_poverty_percentile_rank|divergence_rank)", re.IGNORECASE)
    for name, frame in frames.items():
        bad = [column for column in frame if direct.search(str(column)) or rank.search(str(column))]
        if bad:
            failures.append(f"public_schema:{name}:{bad}")
    return not failures, failures


def _source_check(
    run: Path,
    source_root: Path | None,
    *,
    require_wp4_pointer: bool = True,
) -> tuple[bool, list[str]]:
    manifest_path = run / "qa" / "source_manifest.csv"
    try:
        manifest = pd.read_csv(manifest_path, dtype="string", keep_default_na=False)
    except Exception:
        return False, ["source manifest unreadable"]
    if manifest.empty:
        return True, []
    if source_root is None:
        return False, ["source root required for non-empty source manifest"]
    root = Path(source_root).resolve(strict=True)
    failures = []
    for row in manifest.itertuples(index=False):
        source_id = str(row.source_id)
        path = (root / str(row.relative_path)).resolve(strict=False)
        try:
            path.relative_to(root)
        except ValueError:
            failures.append(f"outside_root:{source_id}")
            continue
        if not path.is_file() or path.is_symlink():
            failures.append(f"unsafe:{source_id}")
        elif path.stat().st_size != int(row.byte_size) or _hash(path) != str(row.sha256):
            failures.append(f"hash_or_size:{source_id}")
        if (
            source_id in PINNED_INPUT_HASHES
            and str(row.sha256) != PINNED_INPUT_HASHES[source_id]
        ):
            failures.append(f"pinned_hash:{source_id}")
    if require_wp4_pointer:
        try:
            pointer = root / DEFAULT_WP4_POINTER.relative_to(REPO_ROOT)
            payload = json.loads(pointer.read_text(encoding="utf-8"))
            if (
                pointer.is_symlink()
                or payload.get("relative_path") != PINNED_WP4_RUN_NAME
                or payload.get("run_manifest_sha256")
                != PINNED_INPUT_HASHES["wp4_run_manifest"]
            ):
                failures.append("wp4_pointer")
        except Exception:
            failures.append("wp4_pointer_unreadable")
    return not failures, failures


def _normalise_source_value(value: object) -> str:
    if pd.isna(value):
        return "<missing>"
    text = unicodedata.normalize("NFKC", str(value)).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip().casefold()


def _source_paths(run: Path, source_root: Path) -> dict[str, Path]:
    manifest = pd.read_csv(
        run / "qa" / "source_manifest.csv", dtype="string", keep_default_na=False
    )
    root = Path(source_root).resolve(strict=True)
    return {
        str(row.source_id): root / str(row.relative_path)
        for row in manifest.itertuples(index=False)
    }


def _independent_central_property_aggregate(path: Path) -> pd.DataFrame:
    columns = [
        "property_id",
        "lsoa21cd",
        "income_anchor",
        "price_geography",
        "payment_method",
        "risk_scenario_set",
        "FPaR_P90",
    ]
    parts = []
    previous = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=columns):
        frame = batch.to_pandas()
        selected = frame.loc[
            frame["income_anchor"].astype(str).eq("msoa_mean")
            & frame["price_geography"].astype(str).eq("actual_region")
            & frame["payment_method"].astype(str).eq("Direct Debit")
            & frame["risk_scenario_set"].astype(str).eq("equal_weight_S1_S2_S3")
        ].copy()
        if selected.empty:
            continue
        ids = selected["property_id"].astype("string")
        if ids.isna().any() or ids.duplicated().any() or not ids.is_monotonic_increasing:
            raise ValueError("independent central property path is not unique and ordered")
        if previous is not None and str(ids.iloc[0]) <= previous:
            raise ValueError("independent central property path is not globally ordered")
        previous = str(ids.iloc[-1])
        values = pd.to_numeric(selected["FPaR_P90"], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError("independent central FPaR values are not finite")
        selected["FPaR_P90"] = values
        parts.append(
            selected.groupby("lsoa21cd", sort=True, as_index=False).agg(
                fpar_sum=("FPaR_P90", "sum"),
                core_property_count=("property_id", "size"),
            )
        )
    if not parts:
        raise ValueError("independent central property path is empty")
    result = (
        pd.concat(parts, ignore_index=True)
        .groupby("lsoa21cd", sort=True, as_index=False)
        .agg(fpar_sum=("fpar_sum", "sum"), core_property_count=("core_property_count", "sum"))
    )
    result["mean_FPaR_P90"] = result["fpar_sum"] / result["core_property_count"]
    return result.drop(columns="fpar_sum")


def _independent_scenario_aggregate(path: Path) -> pd.DataFrame:
    contributions = (
        "unit_electricity_burden_contribution",
        "unit_gas_burden_contribution",
        "unit_oil_burden_contribution",
        "standing_total_burden_contribution",
        "zero_floor_burden_contribution",
        "total_uplift_burden_contribution",
    )
    columns = [
        "property_id",
        "lsoa21cd",
        "income_anchor",
        "price_geography",
        "payment_method",
        "scenario_id",
        *contributions,
    ]
    parts = []
    scenario_counts: dict[str, int] = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=columns):
        frame = batch.to_pandas()
        selected = frame.loc[
            frame["income_anchor"].astype(str).eq("msoa_mean")
            & frame["price_geography"].astype(str).eq("actual_region")
            & frame["payment_method"].astype(str).eq("Direct Debit")
            & frame["scenario_id"].astype(str).isin(["S1", "S2", "S3"])
        ].copy()
        if selected.empty:
            continue
        for scenario_id, count in selected["scenario_id"].astype(str).value_counts().items():
            scenario_counts[scenario_id] = scenario_counts.get(scenario_id, 0) + int(count)
        numeric = selected.loc[:, list(contributions)].apply(pd.to_numeric, errors="coerce")
        non_oil = [column for column in contributions if column != "unit_oil_burden_contribution"]
        if numeric[non_oil].isna().any().any() or not np.isfinite(numeric[non_oil].to_numpy()).all():
            raise ValueError("independent scenario contributions are incomplete")
        reconstructed = (
            numeric["unit_electricity_burden_contribution"]
            + numeric["unit_gas_burden_contribution"]
            + numeric["unit_oil_burden_contribution"].fillna(0.0)
            + numeric["standing_total_burden_contribution"]
            + numeric["zero_floor_burden_contribution"]
        )
        if not np.allclose(
            reconstructed,
            numeric["total_uplift_burden_contribution"],
            rtol=0.0,
            atol=1e-10,
        ):
            raise ValueError("independent raw scenario identity differs")
        work = selected[["lsoa21cd"]].copy()
        for column in contributions:
            work[column] = numeric[column]
        grouped_parts = []
        for column in contributions:
            grouped_parts.append(
                work.groupby("lsoa21cd", sort=True)[column]
                .agg(**{f"{column}__sum": "sum", f"{column}__count": "count"})
                .reset_index()
            )
        grouped = grouped_parts[0]
        for part in grouped_parts[1:]:
            grouped = grouped.merge(part, on="lsoa21cd", validate="one_to_one")
        parts.append(grouped)
    if not parts or set(scenario_counts) != {"S1", "S2", "S3"} or len(set(scenario_counts.values())) != 1:
        raise ValueError("independent S1/S2/S3 path is incomplete")
    combined = pd.concat(parts, ignore_index=True)
    aggregate_columns = [column for column in combined if column != "lsoa21cd"]
    result = combined.groupby("lsoa21cd", sort=True, as_index=False)[aggregate_columns].sum()
    for column in contributions:
        result[f"mean_{column}"] = result[f"{column}__sum"] / result[f"{column}__count"]
    return result[["lsoa21cd", *[f"mean_{column}" for column in contributions]]]


def _selected_source_composition(
    run: Path,
    eligibility_path: Path,
    epc_path: Path,
    lsoa: pd.DataFrame,
) -> tuple[bool, float, int]:
    targets = set(
        lsoa.sort_values(["ladcd", "lsoa21cd"], kind="mergesort")
        .groupby("ladcd", sort=True)
        .head(1)["lsoa21cd"]
        .astype(str)
    )
    eligibility_columns = [
        "property_id",
        "lsoa21cd",
        "msoa21cd",
        "ladcd",
        "ladnm",
        "sample_coverage",
        "core_scenario_eligible",
        "inferred_method_class",
        "sap_version_transition_uncertain",
        "canonical_price_carrier",
    ]
    epc_columns = [
        "property_id",
        "lsoa21cd",
        "msoa21cd",
        "ladcd",
        "ladnm",
        "property_type_group",
        "built_form_group",
        "tenure_group",
        "current_energy_rating",
        "construction_age_band",
        "walls_energy_eff",
        "roof_energy_eff",
        "windows_energy_eff",
        "floor_energy_eff",
        "current_energy_efficiency",
        "energy_consumption_current",
        "total_floor_area",
    ]
    eligibility = pd.read_parquet(
        eligibility_path,
        columns=eligibility_columns,
        filters=[("lsoa21cd", "in", sorted(targets))],
    )
    epc = pd.read_parquet(
        epc_path,
        columns=epc_columns,
        filters=[("lsoa21cd", "in", sorted(targets))],
    )
    if eligibility["property_id"].duplicated().any() or epc["property_id"].duplicated().any() or set(eligibility["property_id"].astype(str)) != set(epc["property_id"].astype(str)):
        return False, float("inf"), 1
    joined = eligibility.merge(epc, on="property_id", suffixes=("_risk", "_epc"), validate="one_to_one")
    for identity in ("lsoa21cd", "msoa21cd", "ladcd", "ladnm"):
        if not joined[f"{identity}_risk"].astype("string").equals(joined[f"{identity}_epc"].astype("string")):
            return False, float("inf"), 1
        joined[identity] = joined[f"{identity}_risk"]
    registry = pd.read_csv(run / "qa" / "housing_group_registry.csv", dtype="string", keep_default_na=False)
    maps = {
        name: dict(zip(group["source_value_normalized"], group["target_group"]))
        for name, group in registry.groupby("registry_source", sort=True)
    }
    source_dimensions = {
        "property_type": ("property_type_group", "property_type_registry.csv"),
        "built_form": ("built_form_group", "built_form_registry.csv"),
        "tenure_proxy": ("tenure_group", "tenure_proxy_registry.csv"),
        "epc_band": ("current_energy_rating", "epc_group_registry.csv"),
        "construction_age": ("construction_age_band", "construction_age_registry.csv"),
        "wall_efficiency": ("walls_energy_eff", "fabric_registry.csv"),
        "roof_efficiency": ("roof_energy_eff", "fabric_registry.csv"),
        "window_efficiency": ("windows_energy_eff", "fabric_registry.csv"),
        "floor_efficiency": ("floor_energy_eff", "fabric_registry.csv"),
    }
    for dimension, (source, registry_name) in source_dimensions.items():
        normalised = joined[source].map(_normalise_source_value)
        mapping = maps[registry_name]
        if not set(normalised.astype(str)) <= set(mapping):
            return False, float("inf"), 1
        joined[dimension] = normalised.map(mapping)
    joined["price_carrier"] = joined["canonical_price_carrier"].astype("string")
    joined["method"] = joined["inferred_method_class"].astype("string")
    joined["transition_flag"] = joined["sap_version_transition_uncertain"].astype("string")
    identity = ["lsoa21cd", "msoa21cd", "ladcd", "ladnm"]
    rows = []
    for population, mask in {
        "coverage": joined["sample_coverage"].fillna(False).astype(bool),
        "core": joined["core_scenario_eligible"].fillna(False).astype(bool),
    }.items():
        selected = joined.loc[mask]
        for dimension in (*source_dimensions, "price_carrier", "method", "transition_flag"):
            work = selected[identity].copy()
            work["group_value"] = selected[dimension].astype("string").fillna("unknown")
            count = work.groupby(identity + ["group_value"], sort=True, as_index=False).size().rename(columns={"size": "property_count"})
            count["population"] = population
            count["dimension"] = dimension
            count["population_property_count"] = count.groupby(identity, sort=False)["property_count"].transform("sum")
            count["share"] = count["property_count"] / count["population_property_count"]
            rows.append(count)
    expected = pd.concat(rows, ignore_index=True)
    published = pd.read_parquet(run / "analytical" / "lsoa_housing_composition.parquet")
    published = published.loc[
        published.get("summary_type", pd.Series("categorical_share", index=published.index)).astype(str).eq("categorical_share")
        & published["lsoa21cd"].astype(str).isin(targets)
    ]
    keys = identity + ["population", "dimension", "group_value"]
    merged = expected.merge(published, on=keys, suffixes=("_expected", "_observed"), validate="one_to_one")
    maximum = max(
        float(np.max(np.abs(pd.to_numeric(merged[f"{column}_expected"]) - pd.to_numeric(merged[f"{column}_observed"]))))
        for column in ("property_count", "population_property_count", "share")
    )
    return len(merged) == len(expected) == len(published) and maximum <= 1e-10, maximum, abs(len(expected) - len(published))


def _source_reconstruction_check(
    run: Path,
    source_root: Path | None,
    frames: dict[str, pd.DataFrame],
) -> tuple[bool, str]:
    manifest = pd.read_csv(run / "qa" / "source_manifest.csv", dtype="string", keep_default_na=False)
    if manifest.empty:
        return True, "fixture_sources_not_applicable"
    if source_root is None:
        return False, "source_root_missing"
    paths = _source_paths(run, source_root)
    required = {
        "wp1_lsoa_context",
        "wp4_core_risk",
        "wp4_scenario_burdens",
        "wp4_eligibility",
        "epc_property_master",
    }
    if not required <= set(paths):
        return False, f"missing_sources={sorted(required-set(paths))}"
    lsoa = frames["lsoa_hidden_exposure_core"]
    context = pd.read_parquet(
        paths["wp1_lsoa_context"],
        columns=[
            "lsoa21cd",
            "ladcd",
            "msoa21cd",
            "fuel_poverty_households",
            "fuel_poverty_households_in_fuel_poverty",
            "official_fuel_poverty_rate",
        ],
    ).rename(
        columns={
            "fuel_poverty_households": "official_fuel_poverty_households_2024",
            "fuel_poverty_households_in_fuel_poverty": "official_fuel_poor_households_2024",
            "official_fuel_poverty_rate": "official_fuel_poverty_rate_2024",
        }
    )
    compare = lsoa.merge(context, on=["lsoa21cd", "ladcd", "msoa21cd"], suffixes=("_published", "_source"), validate="one_to_one")
    official_difference = max(
        float(np.max(np.abs(pd.to_numeric(compare[f"{column}_published"]) - pd.to_numeric(compare[f"{column}_source"]))))
        for column in (
            "official_fuel_poverty_households_2024",
            "official_fuel_poor_households_2024",
            "official_fuel_poverty_rate_2024",
        )
    )
    central = _independent_central_property_aggregate(paths["wp4_core_risk"])
    core_compare = lsoa.merge(central, on="lsoa21cd", validate="one_to_one")
    central_difference = max(
        float(np.max(np.abs(core_compare["mean_property_FPaR_P90_core_eligible"] - core_compare["mean_FPaR_P90"]))),
        float(np.max(np.abs(core_compare["core_risk_eligible_count"] - core_compare["core_property_count"]))),
    )
    scenario = _independent_scenario_aggregate(paths["wp4_scenario_burdens"])
    mechanism = frames["lsoa_mechanism_profile"].merge(scenario, on="lsoa21cd", suffixes=("_published", "_source"), validate="one_to_one")
    scenario_columns = (
        "mean_unit_electricity_burden_contribution",
        "mean_unit_gas_burden_contribution",
        "mean_unit_oil_burden_contribution",
        "mean_standing_total_burden_contribution",
        "mean_zero_floor_burden_contribution",
        "mean_total_uplift_burden_contribution",
    )
    scenario_differences = []
    for column in scenario_columns:
        published = pd.to_numeric(
            mechanism[f"{column}_published"], errors="coerce"
        ).to_numpy(dtype=float)
        sourced = pd.to_numeric(
            mechanism[f"{column}_source"], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.array_equal(np.isnan(published), np.isnan(sourced)):
            scenario_differences.append(float("inf"))
            continue
        finite = np.isfinite(published) & np.isfinite(sourced)
        scenario_differences.append(
            float(np.max(np.abs(published[finite] - sourced[finite])))
            if finite.any()
            else 0.0
        )
    scenario_difference = max(scenario_differences)
    composition_ok, composition_difference, composition_invalid = _selected_source_composition(
        run,
        paths["wp4_eligibility"],
        paths["epc_property_master"],
        lsoa,
    )
    maximum = max(official_difference, central_difference, scenario_difference, composition_difference)
    return maximum <= 1e-10 and composition_ok, (
        f"max_abs={maximum}; selected_composition_invalid={composition_invalid}"
    )


def validate_independently(
    run_dir: Path,
    *,
    require_run_manifest: bool,
    source_root: Path | None = None,
    require_wp4_pointer: bool = True,
) -> list[IndependentCheck]:
    run = Path(run_dir)
    frames, read_failures = _read_artifact_frames(run)
    if read_failures or "lsoa_hidden_exposure_core" not in frames:
        return [
            _result(
                "independent_artifact_families",
                False,
                read_failures,
                "none",
                "every aggregate artifact family must be readable",
            )
        ]
    frame = frames["lsoa_hidden_exposure_core"]
    checks: list[IndependentCheck] = []
    checks.append(
        _result(
            "independent_artifact_families",
            set(frames) == set(AGGREGATE_ARTIFACTS),
            sorted(frames),
            sorted(AGGREGATE_ARTIFACTS),
            "all registered aggregate families are present",
        )
    )
    rank_columns = [
        f"{name}.{column}"
        for name, artifact in frames.items()
        for column in artifact
        if "rank" in column.casefold()
    ]
    checks.append(
        _result(
            "independent_rank_prohibition",
            not rank_columns,
            rank_columns,
            "none",
            "no published official-rank field",
        )
    )
    support_ok, support_mismatches = _support_check(frame)
    checks.append(
        _result(
            "independent_support_nulls",
            support_ok,
            support_mismatches,
            0,
            "support status and below-floor null semantics",
        )
    )
    try:
        source_manifest_nonempty = not pd.read_csv(
            run / "qa" / "source_manifest.csv"
        ).empty
    except Exception:
        source_manifest_nonempty = False
    if source_manifest_nonempty:
        observed_support = (
            frame["hidden_exposure_assessability_status"].astype(str).value_counts().to_dict()
        )
        expected_support = {
            "hidden_exposure_assessable_high_support": CANONICAL_EXPECTATIONS.high_support_lsoas,
            "hidden_exposure_bounded_incomplete_support": CANONICAL_EXPECTATIONS.bounded_support_lsoas,
            "hidden_exposure_not_assessable": CANONICAL_EXPECTATIONS.not_assessable_lsoas,
        }
        checks.append(
            _result(
                "independent_canonical_support_counts",
                observed_support == expected_support,
                observed_support,
                expected_support,
                "canonical 1,663 / 91 / 27 support split",
            )
        )
    construct_ok, difference, class_mismatches = _construct_check(frame)
    checks.append(
        _result(
            "independent_lsoa_constructs",
            construct_ok,
            f"max_abs={difference}; class_mismatches={class_mismatches}",
            "max_abs<=1e-10; class_mismatches=0",
            "local robust-scale and class reconstruction",
        )
    )
    official_ok, official_difference, official_invalid = _official_check(frame)
    checks.append(
        _result(
            "independent_official_counts_rate",
            official_ok,
            f"max_abs={official_difference}; invalid={official_invalid}",
            "max_abs<=1e-10; invalid=0",
            "official household counts independently reconstruct the 2024 rate",
        )
    )
    msoa_ok, msoa_difference, msoa_mismatches = _msoa_check(
        frame, frames["msoa_hidden_exposure_sensitivity"]
    )
    checks.append(
        _result(
            "independent_msoa_reconstruction",
            msoa_ok,
            f"max_abs={msoa_difference}; mismatches={msoa_mismatches}",
            "max_abs<=1e-10; mismatches=0",
            "MSOA counts, official rates, weighted risk and classes reconstruct",
        )
    )
    lad_ok, lad_difference, lad_mismatches = _lad_check(
        frame, frames["lad_hidden_exposure_summary"]
    )
    checks.append(
        _result(
            "independent_lad_reconstruction",
            lad_ok,
            f"max_abs={lad_difference}; mismatches={lad_mismatches}",
            "max_abs<=1e-10; mismatches=0",
            "LAD support and located-in-area summaries reconstruct",
        )
    )
    composition_ok, composition_difference, composition_invalid = _composition_check(
        frames["lsoa_housing_composition"],
        frames["lsoa_support_composition_diagnostics"],
    )
    checks.append(
        _result(
            "independent_composition_reconstruction",
            composition_ok,
            f"max_abs={composition_difference}; invalid={composition_invalid}",
            "max_abs<=1e-10; invalid=0",
            "composition counts, shares and support-selection contrasts reconstruct",
        )
    )
    mechanism_ok, mechanism_difference, mechanism_invalid = _mechanism_check(
        frames["lsoa_mechanism_profile"]
    )
    checks.append(
        _result(
            "independent_mechanism_reconstruction",
            mechanism_ok,
            f"max_abs={mechanism_difference}; invalid={mechanism_invalid}",
            "max_abs<=1e-10; invalid=0",
            "signed additive mean mechanism contributions reconstruct",
        )
    )
    archetype_ok, archetype_invalid = _archetype_check(
        frames["archetype_hidden_exposure_summary"]
    )
    checks.append(
        _result(
            "independent_archetype_privacy",
            archetype_ok,
            archetype_invalid,
            0,
            "public archetype cells meet the pooled small-cell contract",
        )
    )
    sensitivity_ok, sensitivity_invalid = _sensitivity_check(
        frames["classification_sensitivity_summary"], frame
    )
    checks.append(
        _result(
            "independent_sensitivity_reconstruction",
            sensitivity_ok,
            sensitivity_invalid,
            0,
            "the complete one-factor sensitivity registry and transitions reconcile",
        )
    )
    model_ok, model_detail = _model_check(
        frame,
        frames["lsoa_housing_composition"],
        frames["lsoa_mechanism_profile"],
        frames["mechanism_association_results"],
    )
    checks.append(
        _result(
            "independent_model_reconstruction",
            model_ok,
            model_detail,
            "matrix, folds, primary fit, block total and complete profiles reconstruct",
            "registered model matrix, folds, primary fit, block total and complete descriptive profiles reconstruct",
        )
    )
    spatial_ok, spatial_detail = _spatial_check(
        frames["spatial_autocorrelation_summary"]
    )
    checks.append(
        _result(
            "independent_spatial_contract",
            spatial_ok,
            spatial_detail,
            "registered built or clean not-built state",
            "spatial state and six-LAD BH correction reconstruct",
        )
    )
    metadata_ok, metadata_failures = _metadata_check(run, frames)
    checks.append(
        _result(
            "independent_metadata_privacy",
            metadata_ok,
            metadata_failures,
            "none",
            "dictionary, registries, notes, privacy and regular-file contracts",
        )
    )
    source_ok, source_failures = _source_check(
        run,
        source_root,
        require_wp4_pointer=require_wp4_pointer,
    )
    checks.append(
        _result(
            "independent_source_pointer_hashes",
            source_ok,
            source_failures,
            "none",
            "source bytes revalidate; the accepted WP4 pointer is also required in canonical mode",
        )
    )
    source_reconstruction_ok, source_reconstruction_detail = (
        _source_reconstruction_check(run, source_root, frames)
    )
    checks.append(
        _result(
            "independent_source_reconstruction",
            source_reconstruction_ok,
            source_reconstruction_detail,
            "max_abs<=1e-10 and selected mappings reconcile",
            "official context, central property risk, scenario accounting and selected EPC composition independently reconstruct",
        )
    )
    pair_ok, pair_mismatches = _pair_check(run)
    checks.append(
        _result(
            "independent_csv_parquet_equivalence",
            pair_ok,
            pair_mismatches,
            "none",
            "aggregate CSV/Parquet pairs agree",
        )
    )
    if require_run_manifest:
        hashes_ok, hash_mismatches = _artifact_hash_check(run)
        checks.append(
            _result(
                "independent_artifact_hashes",
                hashes_ok,
                hash_mismatches,
                "none",
                "final artifact tree matches the sealed manifest",
            )
        )
    else:
        checks.append(
            _result(
                "independent_artifact_hashes",
                True,
                "pre_manifest_not_applicable",
                "pre_manifest_not_applicable",
                "manifest hash check runs after seal",
            )
        )
    return checks


def checks_frame(checks: list[IndependentCheck]) -> pd.DataFrame:
    return pd.DataFrame([check.__dict__ for check in checks])
