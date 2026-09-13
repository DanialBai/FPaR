"""Build the full six-area LSOA MQD income layer in an isolated scratch run.

The script fits finite-variance Dagum distributions to the published 2018
administrative P10--P90 values on 2011 LSOA geography, converts the fitted
distributions to 2021 LSOAs with the official ONS exact-fit lookup, and applies
one household-weighted scale factor per MSOA to match the official FYE 2023 AHC
mean. It never writes to canonical output directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq

import evaluate_dagum_tail_constraints as dagum_fit
import mqd_fit_independent as base


PROBABILITIES = base.PROBABILITIES
QUANTILE_LABELS = base.QUANTILE_LABELS
OBSERVED_COLUMNS = tuple(f"observed_{label}_gbp" for label in QUANTILE_LABELS)
FITTED_COLUMNS = tuple(f"fitted_{label}_gbp" for label in QUANTILE_LABELS)
CALIBRATED_COLUMNS = tuple(f"calibrated_{label}_gbp" for label in QUANTILE_LABELS)
EXPECTED_WORKBOOK_SHA256 = (
    "a6b7966821fcc8c61a437486cd5d3cfc746b3331b22b3a6e942f209d682e80f0"
)
EXPECTED_CONTEXT_SHA256 = (
    "f4097cfa2bb9d617ffce70b6131fdcbeab970063aa85d315a36202f9aa5159cf"
)
EXPECTED_ONS_LOOKUP_SHA256 = (
    "7cac152d20679fe18aade0dc2d4292b4624f23ba45a43fca7cafce716429e500"
)
EXPECTED_NOMIS_SHA256 = (
    "8364ebed000dd9aa5a642830283d3547198c50224705fdceaeb31043bfeda91e"
)
ONS_LOOKUP_URL = (
    "https://open-geography-portalx-ons.hub.arcgis.com/api/download/v1/items/"
    "cbfe64cc03d74af982c1afec639bafd1/csv?layers=0"
)
ONS_LOOKUP_CATALOGUE_URL = (
    "https://ckan.publishing.service.gov.uk/dataset/"
    "lsoa-2011-to-lsoa-2021-to-local-authority-district-2022-exact-fit-"
    "lookup-for-ew-v3"
)
NOMIS_DATASET_URL = "https://www.nomisweb.co.uk/api/v01/dataset/NM_605_1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def find_quantile_columns(columns: pd.Index) -> list[str]:
    result: list[str] = []
    text_columns = [str(column) for column in columns]
    for percentile in range(10, 100, 10):
        prefix = f"{percentile}th percentile ("
        candidates = [column for column in text_columns if column.startswith(prefix)]
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one workbook column beginning {prefix!r}; found {candidates}."
            )
        result.append(candidates[0])
    return result


def load_admin_income(workbook: Path) -> pd.DataFrame:
    raw = pd.read_excel(
        workbook,
        sheet_name="Net Occupied Address LSOA",
        header=2,
        dtype={"LSOA code": "string", "LSOA name": "string"},
    )
    quantile_columns = find_quantile_columns(raw.columns)
    coverage_column = "Percentage of occupied addresses with income information (%)"
    required = ["LSOA code", "LSOA name", *quantile_columns, coverage_column]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Administrative workbook is missing columns: {missing}")
    result = raw.loc[:, required].rename(
        columns={
            "LSOA code": "source_lsoa11cd",
            "LSOA name": "source_lsoa11nm",
            coverage_column: "abis_income_coverage_pct",
            **{
                source: target
                for source, target in zip(quantile_columns, OBSERVED_COLUMNS)
            },
        }
    )
    result["source_lsoa11cd"] = (
        result["source_lsoa11cd"].astype("string").str.strip()
    )
    if result["source_lsoa11cd"].isna().any():
        raise ValueError("Administrative workbook has missing LSOA codes.")
    if result["source_lsoa11cd"].duplicated().any():
        raise ValueError("Administrative workbook has duplicate LSOA codes.")
    numeric_columns = [*OBSERVED_COLUMNS, "abis_income_coverage_pct"]
    result.loc[:, numeric_columns] = result.loc[:, numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    observed = result.loc[:, OBSERVED_COLUMNS].to_numpy(float)
    invalid = (
        ~np.isfinite(observed).all(axis=1)
        | (observed <= 0.0).any(axis=1)
        | (np.diff(observed, axis=1) <= 0.0).any(axis=1)
    )
    if invalid.any():
        examples = result.loc[invalid, "source_lsoa11cd"].head(10).tolist()
        raise ValueError(f"Invalid administrative quantiles, examples: {examples}")
    coverage = result["abis_income_coverage_pct"].to_numpy(float)
    if np.any(~np.isfinite(coverage)) or np.any((coverage <= 0.0) | (coverage > 100.0)):
        raise ValueError("Administrative coverage percentages must be in (0, 100].")
    return result.sort_values("source_lsoa11cd").reset_index(drop=True)


def load_context(context_csv: Path) -> pd.DataFrame:
    context = pd.read_csv(
        context_csv,
        dtype={"lsoa21cd": "string", "msoa21cd": "string", "ladcd": "string"},
    )
    required = [
        "lsoa21cd",
        "lsoa21nm",
        "msoa21cd",
        "msoa21nm",
        "ladcd",
        "ladnm",
        "msoa_income_mean",
        "fuel_poverty_households",
        "coverage_property_count",
    ]
    missing = sorted(set(required) - set(context.columns))
    if missing:
        raise ValueError(f"Accepted context is missing columns: {missing}")
    result = context.loc[:, required].copy()
    if result["lsoa21cd"].duplicated().any():
        raise ValueError("Accepted context has duplicate LSOA codes.")
    numeric_columns = [
        "msoa_income_mean",
        "fuel_poverty_households",
        "coverage_property_count",
    ]
    result.loc[:, numeric_columns] = result.loc[:, numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    if result.loc[:, numeric_columns].isna().any().any():
        raise ValueError("Accepted context has missing calibration fields.")
    if (result.loc[:, numeric_columns] <= 0.0).any().any():
        raise ValueError("Accepted context has non-positive calibration fields.")
    return result.sort_values("lsoa21cd").reset_index(drop=True)


def load_crosswalk(lookup_csv: Path, context: pd.DataFrame) -> pd.DataFrame:
    lookup = pd.read_csv(
        lookup_csv,
        dtype={"LSOA11CD": "string", "LSOA21CD": "string", "CHGIND": "string"},
    )
    required = ["LSOA11CD", "LSOA11NM", "LSOA21CD", "LSOA21NM", "CHGIND"]
    missing = sorted(set(required) - set(lookup.columns))
    if missing:
        raise ValueError(f"ONS lookup is missing columns: {missing}")
    target_codes = set(context["lsoa21cd"])
    result = lookup.loc[lookup["LSOA21CD"].isin(target_codes), required].rename(
        columns={
            "LSOA11CD": "source_lsoa11cd",
            "LSOA11NM": "source_lsoa11nm_lookup",
            "LSOA21CD": "lsoa21cd",
            "LSOA21NM": "lsoa21nm_lookup",
            "CHGIND": "change_indicator",
        }
    )
    if result.duplicated(["source_lsoa11cd", "lsoa21cd"]).any():
        raise ValueError("ONS lookup has duplicate source-target relationships.")
    mapped = set(result["lsoa21cd"])
    if mapped != target_codes:
        raise ValueError(
            f"ONS lookup coverage differs from context: missing={len(target_codes-mapped)}, "
            f"extra={len(mapped-target_codes)}"
        )
    indicators = set(result["change_indicator"].dropna())
    if not indicators.issubset({"U", "S", "M"}):
        raise ValueError(f"Unsupported irregular crosswalk indicators: {indicators}")
    per_target_indicator = result.groupby("lsoa21cd")["change_indicator"].nunique()
    if not per_target_indicator.eq(1).all():
        raise ValueError("A target LSOA has multiple change indicators.")
    return result.sort_values(["lsoa21cd", "source_lsoa11cd"]).reset_index(drop=True)


def load_nomis_households(nomis_csv: Path) -> pd.DataFrame:
    raw = pd.read_csv(nomis_csv, dtype={"GEOGRAPHY_CODE": "string"})
    required = ["GEOGRAPHY_CODE", "GEOGRAPHY_NAME", "OBS_VALUE"]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Nomis response is missing columns: {missing}")
    result = raw.loc[:, required].rename(
        columns={
            "GEOGRAPHY_CODE": "source_lsoa11cd",
            "GEOGRAPHY_NAME": "source_lsoa11nm_nomis",
            "OBS_VALUE": "census2011_households",
        }
    )
    result["census2011_households"] = pd.to_numeric(
        result["census2011_households"], errors="coerce"
    )
    if result["source_lsoa11cd"].duplicated().any():
        raise ValueError("Nomis response has duplicate LSOA rows.")
    if result["census2011_households"].isna().any() or (
        result["census2011_households"] <= 0
    ).any():
        raise ValueError("Nomis response has invalid household counts.")
    return result.sort_values("source_lsoa11cd").reset_index(drop=True)


def fit_sources(
    sources: pd.DataFrame, workers: int
) -> pd.DataFrame:
    payloads = [
        (
            str(item.source_lsoa11cd),
            tuple(float(getattr(item, column)) for column in OBSERVED_COLUMNS),
        )
        for item in sources.itertuples(index=False)
    ]
    rows: list[dict[str, object]] = []
    if workers == 1:
        for index, payload in enumerate(payloads, start=1):
            rows.append(dagum_fit.fit_row(payload))
            if index % 100 == 0 or index == len(payloads):
                print(f"fitted {index}/{len(payloads)} source LSOAs", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(dagum_fit.fit_row, payload) for payload in payloads]
            for index, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                if index % 100 == 0 or index == len(payloads):
                    print(f"fitted {index}/{len(payloads)} source LSOAs", flush=True)
    fits = pd.DataFrame(rows).rename(columns={"lsoa21cd": "source_lsoa11cd"})
    fits = fits.merge(sources, on="source_lsoa11cd", how="left", validate="one_to_one")
    if not fits["fit_usable"].fillna(False).all():
        bad = fits.loc[~fits["fit_usable"].fillna(False), "source_lsoa11cd"].tolist()
        raise ValueError(f"Unusable finite-variance Dagum fits: {bad[:10]}")
    if not fits["finite_variance"].fillna(False).all():
        raise ValueError("At least one selected Dagum fit lacks finite variance.")
    q10 = fits["observed_p10_gbp"].to_numpy(float)
    q90 = fits["observed_p90_gbp"].to_numpy(float)
    nuisance_bound = (
        np.isclose(fits["param_a"] - 2.0, 99.0, rtol=1.0e-4)
        | np.isclose(fits["param_b_gbp"], q10 * 0.01, rtol=1.0e-4)
        | np.isclose(fits["param_b_gbp"], q90 * 100.0, rtol=1.0e-4)
        | np.isclose(fits["param_p"], 0.005, rtol=1.0e-4)
        | np.isclose(fits["param_p"], 200.0, rtol=1.0e-4)
    )
    fits["nuisance_parameter_bound"] = nuisance_bound
    if nuisance_bound.any():
        bad = fits.loc[nuisance_bound, "source_lsoa11cd"].tolist()
        raise ValueError(f"Dagum fits reached arbitrary numerical bounds: {bad[:10]}")
    return fits.sort_values("source_lsoa11cd").reset_index(drop=True)


def dagum_cdf(value: float, a: float, b: float, p: float) -> float:
    if value <= 0.0:
        return 0.0
    log_ratio = a * (math.log(value) - math.log(b))
    if log_ratio >= 0.0:
        z = 1.0 / (1.0 + math.exp(-log_ratio))
    else:
        exp_ratio = math.exp(log_ratio)
        z = exp_ratio / (1.0 + exp_ratio)
    return float(z**p)


def dagum_quantile(probability: float, a: float, b: float, p: float) -> float:
    z = math.exp(math.log(probability) / p)
    return float(math.exp(math.log(b) + (math.log(z) - math.log1p(-z)) / a))


def mixture_cdf(value: float, components: pd.DataFrame) -> float:
    return float(
        sum(
            float(row.component_weight)
            * dagum_cdf(
                value,
                float(row.param_a),
                float(row.param_b_gbp),
                float(row.param_p),
            )
            for row in components.itertuples(index=False)
        )
    )


def mixture_quantile(probability: float, components: pd.DataFrame) -> float:
    high = max(
        dagum_quantile(
            max(probability, 0.999),
            float(row.param_a),
            float(row.param_b_gbp),
            float(row.param_p),
        )
        for row in components.itertuples(index=False)
    )
    while mixture_cdf(high, components) < probability:
        high *= 2.0
        if not np.isfinite(high) or high > 1.0e12:
            raise ValueError("Unable to bracket a mixture quantile.")
    return float(
        brentq(
            lambda value: mixture_cdf(value, components) - probability,
            0.0,
            high,
            xtol=1.0e-8,
            rtol=1.0e-12,
            maxiter=500,
        )
    )


def build_components(
    crosswalk: pd.DataFrame,
    fits: pd.DataFrame,
    nomis: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.DataFrame:
    fit_columns = [
        "source_lsoa11cd",
        "source_lsoa11nm",
        "abis_income_coverage_pct",
        "param_a",
        "param_b_gbp",
        "param_p",
        "param_q",
        "raw_mean_gbp",
        "raw_mean_to_fitted_p50_ratio",
        "lsoa_mape_pct",
        "rms_log_quantile_error",
        "variance_constraint_binding",
        "nuisance_parameter_bound",
        *OBSERVED_COLUMNS,
        *FITTED_COLUMNS,
    ]
    components = crosswalk.merge(
        fits.loc[:, fit_columns],
        on="source_lsoa11cd",
        how="left",
        validate="many_to_one",
    )
    if components["param_a"].isna().any():
        missing = components.loc[
            components["param_a"].isna(), "source_lsoa11cd"
        ].unique()
        raise ValueError(f"Crosswalk source fits are missing: {missing[:10].tolist()}")
    components = components.merge(
        nomis, on="source_lsoa11cd", how="left", validate="many_to_one"
    )
    components = components.merge(
        context.loc[:, ["lsoa21cd", "msoa21cd", "ladcd", "ladnm"]],
        on="lsoa21cd",
        how="left",
        validate="many_to_one",
    )
    method_map = {
        "U": "direct_unchanged",
        "S": "split_parent_inherited",
        "M": "merge_household_weighted_mixture",
    }
    components["mapping_method"] = components["change_indicator"].map(method_map)
    target_source_counts = components.groupby("lsoa21cd")["source_lsoa11cd"].nunique()
    indicator = components.groupby("lsoa21cd")["change_indicator"].first()
    invalid = (
        (indicator.eq("U") & ~target_source_counts.eq(1))
        | (indicator.eq("S") & ~target_source_counts.eq(1))
        | (indicator.eq("M") & (target_source_counts < 2))
    )
    if invalid.any():
        raise ValueError(f"Invalid exact-fit relationship structure: {invalid[invalid].index[:10].tolist()}")
    merge_mask = components["change_indicator"].eq("M")
    if components.loc[merge_mask, "census2011_households"].isna().any():
        missing = components.loc[
            merge_mask & components["census2011_households"].isna(),
            "source_lsoa11cd",
        ].unique()
        raise ValueError(f"Merge sources lack Census household counts: {missing.tolist()}")
    components["merge_effective_observed_address_weight"] = np.where(
        merge_mask,
        components["census2011_households"]
        * components["abis_income_coverage_pct"]
        / 100.0,
        1.0,
    )
    denominator = components.groupby("lsoa21cd")[
        "merge_effective_observed_address_weight"
    ].transform("sum")
    components["component_weight"] = (
        components["merge_effective_observed_address_weight"] / denominator
    )
    weight_sums = components.groupby("lsoa21cd")["component_weight"].sum()
    if not np.allclose(weight_sums.to_numpy(float), 1.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("Target component weights do not sum to one.")
    return components.sort_values(["lsoa21cd", "source_lsoa11cd"]).reset_index(drop=True)


def build_target_distributions(
    components: pd.DataFrame, context: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    context_indexed = context.set_index("lsoa21cd", verify_integrity=True)
    for lsoa21cd, group in components.groupby("lsoa21cd", sort=True):
        meta = context_indexed.loc[lsoa21cd]
        change_indicator = str(group["change_indicator"].iloc[0])
        component_weights = group["component_weight"].to_numpy(float)
        raw_mean = float(np.average(group["raw_mean_gbp"], weights=component_weights))
        if len(group) == 1:
            raw_quantiles = group.loc[:, FITTED_COLUMNS].iloc[0].to_numpy(float)
        else:
            raw_quantiles = np.array(
                [mixture_quantile(probability, group) for probability in PROBABILITIES],
                dtype=float,
            )
        if np.any(~np.isfinite(raw_quantiles)) or np.any(np.diff(raw_quantiles) <= 0):
            raise ValueError(f"Invalid target quantiles for {lsoa21cd}.")
        row: dict[str, object] = {
            "lsoa21cd": lsoa21cd,
            "lsoa21nm": meta["lsoa21nm"],
            "msoa21cd": meta["msoa21cd"],
            "msoa21nm": meta["msoa21nm"],
            "ladcd": meta["ladcd"],
            "ladnm": meta["ladnm"],
            "change_indicator": change_indicator,
            "mapping_method": group["mapping_method"].iloc[0],
            "distribution_representation": (
                "single_finite_variance_dagum"
                if len(group) == 1
                else "finite_variance_dagum_mixture"
            ),
            "source_lsoa11_count": int(group["source_lsoa11cd"].nunique()),
            "source_lsoa11_codes": "|".join(group["source_lsoa11cd"].astype(str)),
            "raw_mean_gbp": raw_mean,
            "raw_mean_to_p50_ratio": float(raw_mean / raw_quantiles[4]),
            "source_fit_mape_pct_weighted": float(
                np.average(group["lsoa_mape_pct"], weights=component_weights)
            ),
            "abis_income_coverage_pct_weighted": float(
                np.average(group["abis_income_coverage_pct"], weights=component_weights)
            ),
            "variance_constraint_binding_any": bool(
                group["variance_constraint_binding"].any()
            ),
            "msoa_income_mean": float(meta["msoa_income_mean"]),
            "household_weight": float(meta["fuel_poverty_households"]),
            "coverage_property_count": int(meta["coverage_property_count"]),
        }
        for label, value in zip(QUANTILE_LABELS, raw_quantiles):
            row[f"raw_{label}_gbp"] = float(value)
        rows.append(row)
    targets = pd.DataFrame(rows)
    if set(targets["lsoa21cd"]) != set(context["lsoa21cd"]):
        raise ValueError("Target distribution coverage does not match context.")
    return targets.sort_values("lsoa21cd").reset_index(drop=True)


def calibrate_to_msoa_mean(
    targets: pd.DataFrame, components: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for msoa21cd, group in targets.groupby("msoa21cd", sort=True):
        target_values = group["msoa_income_mean"].unique()
        if len(target_values) != 1:
            raise ValueError(f"MSOA {msoa21cd} has multiple official mean values.")
        weights = group["household_weight"].to_numpy(float)
        raw_means = group["raw_mean_gbp"].to_numpy(float)
        raw_weighted_mean = float(np.average(raw_means, weights=weights))
        official_mean = float(target_values[0])
        scale_factor = official_mean / raw_weighted_mean
        rows.append(
            {
                "msoa21cd": msoa21cd,
                "msoa21nm": group["msoa21nm"].iloc[0],
                "ladcd": group["ladcd"].iloc[0],
                "ladnm": group["ladnm"].iloc[0],
                "lsoa_count": int(len(group)),
                "household_weight_sum": float(weights.sum()),
                "raw_household_weighted_mean_gbp": raw_weighted_mean,
                "official_fye2023_msoa_ahc_mean_gbp": official_mean,
                "common_scale_factor": scale_factor,
                "reconciled_household_weighted_mean_gbp": raw_weighted_mean
                * scale_factor,
                "reconciliation_abs_error_gbp": abs(
                    raw_weighted_mean * scale_factor - official_mean
                ),
            }
        )
    calibration = pd.DataFrame(rows)
    calibrated = targets.merge(
        calibration.loc[:, ["msoa21cd", "common_scale_factor"]],
        on="msoa21cd",
        how="left",
        validate="many_to_one",
    )
    calibrated["calibrated_mean_gbp"] = (
        calibrated["raw_mean_gbp"] * calibrated["common_scale_factor"]
    )
    for label in QUANTILE_LABELS:
        calibrated[f"calibrated_{label}_gbp"] = (
            calibrated[f"raw_{label}_gbp"] * calibrated["common_scale_factor"]
        )
    component_output = components.merge(
        calibration.loc[:, ["msoa21cd", "common_scale_factor"]],
        on="msoa21cd",
        how="left",
        validate="many_to_one",
    )
    component_output["calibrated_param_b_gbp"] = (
        component_output["param_b_gbp"] * component_output["common_scale_factor"]
    )
    component_output["calibrated_component_mean_gbp"] = (
        component_output["raw_mean_gbp"] * component_output["common_scale_factor"]
    )
    checks = calibrated.groupby("msoa21cd").apply(
        lambda group: np.average(
            group["calibrated_mean_gbp"], weights=group["household_weight"]
        ),
        include_groups=False,
    )
    expected = calibration.set_index("msoa21cd")[
        "official_fye2023_msoa_ahc_mean_gbp"
    ]
    errors = (checks - expected).abs()
    if not np.allclose(checks, expected, rtol=0.0, atol=1.0e-8):
        raise ValueError(f"MSOA calibration failed; max error={errors.max()}")
    return (
        calibrated.sort_values("lsoa21cd").reset_index(drop=True),
        calibration.sort_values("msoa21cd").reset_index(drop=True),
        component_output.sort_values(["lsoa21cd", "source_lsoa11cd"]).reset_index(
            drop=True
        ),
    )


def build_source_residuals(fits: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    fixed = [
        "source_lsoa11cd",
        "source_lsoa11nm",
        "abis_income_coverage_pct",
        "fit_usable",
        "optimizer_success",
        "variance_constraint_binding",
        "nuisance_parameter_bound",
    ]
    for probability, label in zip(PROBABILITIES, QUANTILE_LABELS):
        part = fits.loc[:, fixed].copy()
        part["probability"] = probability
        part["quantile"] = label.upper()
        part["observed_gbp"] = fits[f"observed_{label}_gbp"]
        part["fitted_gbp"] = fits[f"fitted_{label}_gbp"]
        part["residual_gbp"] = part["fitted_gbp"] - part["observed_gbp"]
        part["absolute_percentage_error_pct"] = (
            part["residual_gbp"].abs() / part["observed_gbp"] * 100.0
        )
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def geography_summary(
    targets: pd.DataFrame, components: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for ladcd, group in targets.groupby("ladcd", sort=True):
        component_group = components.loc[components["ladcd"].eq(ladcd)]
        rows.append(
            {
                "ladcd": ladcd,
                "ladnm": group["ladnm"].iloc[0],
                "target_lsoa21_count": int(len(group)),
                "direct_unchanged_count": int(
                    group["mapping_method"].eq("direct_unchanged").sum()
                ),
                "split_child_count": int(
                    group["mapping_method"].eq("split_parent_inherited").sum()
                ),
                "merged_target_count": int(
                    group["mapping_method"].eq(
                        "merge_household_weighted_mixture"
                    ).sum()
                ),
                "source_lsoa11_count": int(
                    component_group["source_lsoa11cd"].nunique()
                ),
                "crosswalk_relationship_count": int(len(component_group)),
                "coverage_property_count": int(group["coverage_property_count"].sum()),
            }
        )
    rows.append(
        {
            "ladcd": "ALL_SIX",
            "ladnm": "Six-area total",
            "target_lsoa21_count": int(len(targets)),
            "direct_unchanged_count": int(
                targets["mapping_method"].eq("direct_unchanged").sum()
            ),
            "split_child_count": int(
                targets["mapping_method"].eq("split_parent_inherited").sum()
            ),
            "merged_target_count": int(
                targets["mapping_method"].eq(
                    "merge_household_weighted_mixture"
                ).sum()
            ),
            "source_lsoa11_count": int(components["source_lsoa11cd"].nunique()),
            "crosswalk_relationship_count": int(len(components)),
            "coverage_property_count": int(targets["coverage_property_count"].sum()),
        }
    )
    return pd.DataFrame(rows)


def fit_summary_by_lad(
    fits: pd.DataFrame, components: pd.DataFrame
) -> pd.DataFrame:
    source_geography = components.loc[:, ["source_lsoa11cd", "ladcd", "ladnm"]].drop_duplicates()
    if source_geography["source_lsoa11cd"].duplicated().any():
        raise ValueError("A source LSOA maps across study LADs unexpectedly.")
    enriched = fits.merge(
        source_geography, on="source_lsoa11cd", how="left", validate="one_to_one"
    )
    rows: list[dict[str, object]] = []
    groups = list(enriched.groupby(["ladcd", "ladnm"], sort=True))
    groups.append((("ALL_SIX", "Six-area total"), enriched))
    for (ladcd, ladnm), group in groups:
        rows.append(
            {
                "ladcd": ladcd,
                "ladnm": ladnm,
                "source_lsoa11_count": int(len(group)),
                "usable_fit_count": int(group["fit_usable"].sum()),
                "variance_constraint_binding_count": int(
                    group["variance_constraint_binding"].sum()
                ),
                "nuisance_parameter_bound_count": int(
                    group["nuisance_parameter_bound"].sum()
                ),
                "median_p10_p90_mape_pct": float(group["lsoa_mape_pct"].median()),
                "p95_p10_p90_mape_pct": float(group["lsoa_mape_pct"].quantile(0.95)),
                "median_p10_ape_pct": float(group["ape_p10_pct"].median()),
                "median_p90_ape_pct": float(group["ape_p90_pct"].median()),
                "median_raw_mean_to_fitted_p50_ratio": float(
                    group["raw_mean_to_fitted_p50_ratio"].median()
                ),
                "p95_raw_mean_to_fitted_p50_ratio": float(
                    group["raw_mean_to_fitted_p50_ratio"].quantile(0.95)
                ),
                "max_raw_mean_to_fitted_p50_ratio": float(
                    group["raw_mean_to_fitted_p50_ratio"].max()
                ),
            }
        )
    return pd.DataFrame(rows)


def compact_component_output(components: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "lsoa21cd",
        "msoa21cd",
        "ladcd",
        "ladnm",
        "change_indicator",
        "mapping_method",
        "source_lsoa11cd",
        "source_lsoa11nm",
        "source_lsoa11nm_lookup",
        "source_lsoa11nm_nomis",
        "census2011_households",
        "abis_income_coverage_pct",
        "merge_effective_observed_address_weight",
        "component_weight",
        "param_a",
        "param_b_gbp",
        "param_p",
        "param_q",
        "raw_mean_gbp",
        "raw_mean_to_fitted_p50_ratio",
        "lsoa_mape_pct",
        "variance_constraint_binding",
        "nuisance_parameter_bound",
        "common_scale_factor",
        "calibrated_param_b_gbp",
        "calibrated_component_mean_gbp",
    ]
    return components.loc[:, columns].copy()


def format_findings(
    summary: dict[str, object], geography: pd.DataFrame, fit_summary: pd.DataFrame
) -> str:
    all_geo = geography.loc[geography["ladcd"].eq("ALL_SIX")].iloc[0]
    all_fit = fit_summary.loc[fit_summary["ladcd"].eq("ALL_SIX")].iloc[0]
    calibration = summary["calibration"]
    adopted_sentence = (
        "We fitted a continuous income distribution to nine published 2018 "
        "administrative quantiles (P10--P90) for each LSOA using minimum "
        "quantile distance following Spasova (2024), and rescaled all LSOA "
        "distributions within each MSOA by a common factor so that their "
        "household-weighted mean matched the official FYE 2023 MSOA "
        "after-housing-cost mean."
    )
    return f"""# Full-coverage MQD income layer: technical findings

## Model decision

The central specification is a finite-variance Dagum distribution estimated by
two-step feasible minimum quantile distance. This supersedes the provisional
GB2 choice for the mean-calibrated layer: GB2 fits the nine observed quantiles
slightly more closely, but its unobserved upper tail makes implied means unstable
in several Westminster LSOAs. Spasova (2024) likewise finds GB2 best for fitted
quantiles but Dagum best for the mean. Because the next operation is an official
mean benchmark, the Dagum result is the relevant selection criterion. GB2 remains
a distribution-shape sensitivity, not the central mean-bearing specification.

Across {int(all_fit['source_lsoa11_count']):,} fitted 2011 source LSOAs, every
Dagum fit is usable and has finite variance. Median P10--P90 MAPE is
{float(all_fit['median_p10_p90_mape_pct']):.3f}%, median P10 APE is
{float(all_fit['median_p10_ape_pct']):.3f}%, and median P90 APE is
{float(all_fit['median_p90_ape_pct']):.3f}%. The largest implied mean-to-fitted-
median ratio is {float(all_fit['max_raw_mean_to_fitted_p50_ratio']):.3f}. The
finite-variance restriction binds for
{int(all_fit['variance_constraint_binding_count']):,} source LSOAs; no fit reaches
an arbitrary scale or shape bound.

## 2011-to-2021 geography conversion

The official ONS version-3 exact-fit lookup covers all
{int(all_geo['target_lsoa21_count']):,} current study LSOAs. It identifies
{int(all_geo['direct_unchanged_count']):,} unchanged LSOAs,
{int(all_geo['split_child_count']):,} regular split children and
{int(all_geo['merged_target_count']):,} regular merged targets, with no irregular
`X` relationships. Split children inherit the fitted distribution of their 2011
parent. Each merged target is represented as a mixture of its source Dagum
distributions, weighted by 2011 Census household counts multiplied by the
administrative-income coverage rate. This preserves the official many-to-one
relationship rather than averaging published quantiles.

## MSOA common-mean calibration

All {int(calibration['msoa_count']):,} MSOAs are calibrated. A single factor per
MSOA rescales every component distribution, using the official LSOA household
denominator as weights. The calibrated household-weighted mean reproduces the
official FYE 2023 MSOA AHC mean with maximum absolute error
{float(calibration['max_abs_error_gbp']):.3e} GBP. Scale factors have median
{float(calibration['scale_factor_median']):.3f}, 5th--95th percentiles
{float(calibration['scale_factor_p05']):.3f}--{float(calibration['scale_factor_p95']):.3f},
and range {float(calibration['scale_factor_min']):.3f}--{float(calibration['scale_factor_max']):.3f}.

## Adopted main-text wording

> {adopted_sentence}

## Scope boundary

This is an isolated technical candidate. No canonical income output, burden/risk
result, figure, or manuscript source has been replaced in this run.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--lookup", type=Path, required=True)
    parser.add_argument("--nomis-households", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 1))
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.time()
    output = args.output.resolve()
    if "scratch" not in {part.lower() for part in output.parts}:
        raise ValueError("This isolated builder may write only below a scratch directory.")
    output.mkdir(parents=True, exist_ok=False)

    input_hashes = {
        "admin_income_workbook_sha256": sha256_file(args.workbook),
        "accepted_context_sha256": sha256_file(args.context),
        "ons_exact_fit_lookup_sha256": sha256_file(args.lookup),
        "nomis_household_response_sha256": sha256_file(args.nomis_households),
    }
    expected_hashes = {
        "admin_income_workbook_sha256": EXPECTED_WORKBOOK_SHA256,
        "accepted_context_sha256": EXPECTED_CONTEXT_SHA256,
        "ons_exact_fit_lookup_sha256": EXPECTED_ONS_LOOKUP_SHA256,
        "nomis_household_response_sha256": EXPECTED_NOMIS_SHA256,
    }
    mismatches = {
        key: {"actual": input_hashes[key], "expected": expected}
        for key, expected in expected_hashes.items()
        if input_hashes[key].lower() != expected.lower()
    }
    if mismatches:
        raise ValueError(f"Pinned input hashes changed: {mismatches}")

    admin = load_admin_income(args.workbook)
    context = load_context(args.context)
    crosswalk = load_crosswalk(args.lookup, context)
    nomis = load_nomis_households(args.nomis_households)
    required_sources = sorted(crosswalk["source_lsoa11cd"].unique())
    sources = admin.loc[admin["source_lsoa11cd"].isin(required_sources)].copy()
    if set(sources["source_lsoa11cd"]) != set(required_sources):
        missing = set(required_sources) - set(sources["source_lsoa11cd"])
        raise ValueError(f"Administrative source LSOAs missing: {sorted(missing)[:10]}")

    fits = fit_sources(sources, workers=args.workers)
    components = build_components(crosswalk, fits, nomis, context)
    targets_raw = build_target_distributions(components, context)
    targets, calibration, components_calibrated = calibrate_to_msoa_mean(
        targets_raw, components
    )
    residuals = build_source_residuals(fits)
    geography = geography_summary(targets, components_calibrated)
    fit_summary = fit_summary_by_lad(fits, components_calibrated)

    calibration_summary = {
        "msoa_count": int(len(calibration)),
        "max_abs_error_gbp": float(calibration["reconciliation_abs_error_gbp"].max()),
        "scale_factor_min": float(calibration["common_scale_factor"].min()),
        "scale_factor_p05": float(calibration["common_scale_factor"].quantile(0.05)),
        "scale_factor_median": float(calibration["common_scale_factor"].median()),
        "scale_factor_p95": float(calibration["common_scale_factor"].quantile(0.95)),
        "scale_factor_max": float(calibration["common_scale_factor"].max()),
    }
    direct_mask = fits["source_lsoa11cd"].isin(
        crosswalk.loc[crosswalk["change_indicator"].eq("U"), "source_lsoa11cd"]
    )
    summary: dict[str, object] = {
        "run_kind": "isolated_full_coverage_mqd_income_candidate",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "workers": args.workers,
        "central_family": "dagum",
        "estimator": "two_step_feasible_minimum_quantile_distance",
        "moment_restriction": "finite variance: Dagum a >= 2.01",
        "source_lsoa11_fit_count": int(len(fits)),
        "direct_unchanged_source_count": int(direct_mask.sum()),
        "target_lsoa21_count": int(len(targets)),
        "crosswalk_relationship_count": int(len(components_calibrated)),
        "msoa_count": int(targets["msoa21cd"].nunique()),
        "lad_count": int(targets["ladcd"].nunique()),
        "coverage_property_count": int(targets["coverage_property_count"].sum()),
        "mapping_counts": {
            key: int(value)
            for key, value in targets["mapping_method"].value_counts().items()
        },
        "fit": {
            "usable_count": int(fits["fit_usable"].sum()),
            "variance_constraint_binding_count": int(
                fits["variance_constraint_binding"].sum()
            ),
            "nuisance_parameter_bound_count": int(
                fits["nuisance_parameter_bound"].sum()
            ),
            "median_p10_p90_mape_pct": float(fits["lsoa_mape_pct"].median()),
            "median_p10_ape_pct": float(fits["ape_p10_pct"].median()),
            "median_p90_ape_pct": float(fits["ape_p90_pct"].median()),
            "max_mean_to_fitted_p50_ratio": float(
                fits["raw_mean_to_fitted_p50_ratio"].max()
            ),
        },
        "calibration": calibration_summary,
        "input_hashes": input_hashes,
        "source_urls": {
            "ons_lookup_catalogue": ONS_LOOKUP_CATALOGUE_URL,
            "ons_lookup_download": ONS_LOOKUP_URL,
            "nomis_ks105ew": NOMIS_DATASET_URL,
        },
        "canonical_outputs_modified": False,
    }

    fits.to_csv(output / "lsoa11_mqd_dagum_fits.csv", index=False)
    residuals.to_csv(output / "lsoa11_quantile_residuals.csv", index=False)
    targets.to_csv(output / "lsoa21_income_distributions.csv", index=False)
    compact_component_output(components_calibrated).to_csv(
        output / "lsoa21_distribution_components.csv", index=False
    )
    calibration.to_csv(output / "msoa_common_mean_calibration.csv", index=False)
    geography.to_csv(output / "geography_conversion_summary.csv", index=False)
    fit_summary.to_csv(output / "fit_tail_stability_summary.csv", index=False)
    crosswalk.to_csv(output / "ons_crosswalk_six_area_subset.csv", index=False)
    write_json(output / "run_summary.json", summary)
    (output / "phase4_findings.md").write_text(
        format_findings(summary, geography, fit_summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
