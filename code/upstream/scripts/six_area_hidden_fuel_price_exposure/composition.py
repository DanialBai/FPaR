"""Privacy-safe housing composition and support-selection diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import (
    ELIGIBILITY_COLUMNS,
    EPC_PROJECTION_COLUMNS,
    PROPERTY_BATCH_SIZE,
    PUBLIC_CELL_MINIMUM,
)
from .groupings import GroupingRegistries, harmonise_epc_projection


DIMENSIONS = {
    "property_type": "property_type_harmonised",
    "built_form": "built_form_harmonised",
    "tenure_proxy": "tenure_proxy_harmonised",
    "epc_band": "epc_band_harmonised",
    "construction_age": "construction_age_harmonised",
    "wall_efficiency": "wall_efficiency_harmonised",
    "roof_efficiency": "roof_efficiency_harmonised",
    "window_efficiency": "window_efficiency_harmonised",
    "floor_efficiency": "floor_efficiency_harmonised",
    "price_carrier": "canonical_price_carrier",
    "method": "inferred_method_class",
    "transition_flag": "sap_version_transition_uncertain",
}
NUMERIC_STOCK_COLUMNS = (
    "current_energy_efficiency",
    "energy_consumption_current",
    "total_floor_area",
)


@dataclass(frozen=True)
class CompositionBundle:
    housing_composition: pd.DataFrame
    numeric_summaries: pd.DataFrame
    support_diagnostics: pd.DataFrame


def publish_housing_composition(bundle: CompositionBundle) -> pd.DataFrame:
    """Combine categorical shares and numeric stock summaries in one long artifact."""
    categorical = bundle.housing_composition.copy()
    categorical["summary_type"] = "categorical_share"
    for column in (
        "nonmissing_property_count",
        "missing_property_count",
        "mean",
        "median",
        "q25",
        "q75",
    ):
        categorical[column] = np.nan
    numeric = bundle.numeric_summaries.copy()
    numeric["summary_type"] = "numeric_stock_summary"
    numeric["dimension"] = "numeric_stock"
    numeric["group_value"] = numeric["variable"].astype(str)
    numeric["property_count"] = numeric["nonmissing_property_count"]
    numeric["population_property_count"] = (
        numeric["nonmissing_property_count"] + numeric["missing_property_count"]
    )
    numeric["share"] = np.nan
    columns = [
        "lsoa21cd",
        "msoa21cd",
        "ladcd",
        "ladnm",
        "population",
        "summary_type",
        "dimension",
        "group_value",
        "property_count",
        "population_property_count",
        "share",
        "nonmissing_property_count",
        "missing_property_count",
        "mean",
        "median",
        "q25",
        "q75",
    ]
    return pd.concat(
        [categorical.loc[:, columns], numeric.loc[:, columns]],
        ignore_index=True,
    ).sort_values(
        [
            "ladcd",
            "lsoa21cd",
            "population",
            "summary_type",
            "dimension",
            "group_value",
        ],
        kind="mergesort",
    ).reset_index(drop=True)


def _validate_property_join(
    eligibility: pd.DataFrame, epc: pd.DataFrame
) -> pd.DataFrame:
    for name, frame in (("eligibility", eligibility), ("EPC", epc)):
        if "property_id" not in frame:
            raise ValueError(f"{name} lacks property_id")
        if frame["property_id"].isna().any() or not frame["property_id"].is_unique:
            raise ValueError(f"{name} property IDs must be complete and unique")
    if set(eligibility["property_id"].astype(str)) != set(epc["property_id"].astype(str)):
        raise ValueError("eligibility and EPC property key sets differ")
    joined = eligibility.merge(
        epc,
        on="property_id",
        how="inner",
        suffixes=("_risk", "_epc"),
        validate="one_to_one",
    )
    for identity in (
        "source_lad_code",
        "ladcd",
        "ladnm",
        "lsoa21cd",
        "msoa21cd",
        "sample_coverage",
        "sample_valid10",
        "sample_strict_uprn",
        "sample_valid10_strict_uprn",
    ):
        left_name = f"{identity}_risk"
        right_name = f"{identity}_epc"
        if left_name in joined and right_name in joined:
            left = joined[left_name].astype("string").fillna("<NA>")
            right = joined[right_name].astype("string").fillna("<NA>")
            if not left.equals(right):
                raise ValueError(f"eligibility/EPC identity differs for {identity}")
            joined[identity] = joined[left_name]
            joined = joined.drop(columns=[left_name, right_name])
    return joined


def _prepared(
    eligibility: pd.DataFrame,
    epc: pd.DataFrame,
    registries: GroupingRegistries | None,
) -> pd.DataFrame:
    joined = _validate_property_join(eligibility, epc)
    return harmonise_epc_projection(joined, registries or GroupingRegistries.default())


def _population_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    coverage = frame["sample_coverage"].fillna(False).astype(bool)
    if "core_scenario_eligible" in frame:
        core = frame["core_scenario_eligible"].fillna(False).astype(bool)
    else:
        core = frame["risk_estimability_status"].astype(str).eq("core_risk_estimable")
    if (core & ~coverage).any():
        raise ValueError("core population must be nested within coverage")
    return {"coverage": coverage, "core": core}


def _categorical_composition(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    identity = ["lsoa21cd", "msoa21cd", "ladcd", "ladnm"]
    for population, mask in _population_masks(frame).items():
        selected = frame.loc[mask].copy()
        for dimension, column in DIMENSIONS.items():
            values = selected[column].astype("string").fillna("unknown")
            work = selected.loc[:, identity].copy()
            work["group_value"] = values
            counts = (
                work.groupby(identity + ["group_value"], sort=True, as_index=False)
                .size()
                .rename(columns={"size": "property_count"})
            )
            counts["population"] = population
            counts["dimension"] = dimension
            counts["population_property_count"] = counts.groupby(
                identity, sort=False
            )["property_count"].transform("sum")
            counts["share"] = (
                counts["property_count"] / counts["population_property_count"]
            )
            rows.append(counts)
    output = pd.concat(rows, ignore_index=True)
    columns = identity + [
        "population",
        "dimension",
        "group_value",
        "property_count",
        "population_property_count",
        "share",
    ]
    return output.loc[:, columns].sort_values(
        ["ladcd", "lsoa21cd", "population", "dimension", "group_value"],
        kind="mergesort",
    ).reset_index(drop=True)


def _numeric_summaries(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for population, mask in _population_masks(frame).items():
        selected = frame.loc[mask]
        for keys, group in selected.groupby(
            ["lsoa21cd", "msoa21cd", "ladcd", "ladnm"], sort=True
        ):
            for variable in NUMERIC_STOCK_COLUMNS:
                values = pd.to_numeric(group[variable], errors="coerce")
                finite = values[np.isfinite(values)]
                rows.append(
                    {
                        "lsoa21cd": keys[0],
                        "msoa21cd": keys[1],
                        "ladcd": keys[2],
                        "ladnm": keys[3],
                        "population": population,
                        "variable": variable,
                        "nonmissing_property_count": len(finite),
                        "missing_property_count": int(values.isna().sum()),
                        "mean": float(finite.mean()) if len(finite) else np.nan,
                        "median": float(finite.median()) if len(finite) else np.nan,
                        "q25": float(finite.quantile(0.25, interpolation="linear"))
                        if len(finite)
                        else np.nan,
                        "q75": float(finite.quantile(0.75, interpolation="linear"))
                        if len(finite)
                        else np.nan,
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["ladcd", "lsoa21cd", "population", "variable"], kind="mergesort"
    ).reset_index(drop=True)


def _standardised_difference(core: float, coverage: float) -> float:
    pooled = np.sqrt((core * (1 - core) + coverage * (1 - coverage)) / 2.0)
    if pooled == 0:
        return 0.0 if np.isclose(core, coverage) else np.nan
    return float((core - coverage) / pooled)


def _support_diagnostics(composition: pd.DataFrame) -> pd.DataFrame:
    identity = ["lsoa21cd", "msoa21cd", "ladcd", "ladnm", "dimension", "group_value"]
    pivot = composition.pivot_table(
        index=identity,
        columns="population",
        values="share",
        aggfunc="first",
        fill_value=0.0,
    ).reset_index()
    pivot.columns.name = None
    for population in ("coverage", "core"):
        if population not in pivot:
            pivot[population] = 0.0
    pivot = pivot.rename(
        columns={"coverage": "coverage_share", "core": "core_share"}
    )
    pivot["core_minus_coverage_share"] = (
        pivot["core_share"] - pivot["coverage_share"]
    )
    pivot["standardised_difference"] = [
        _standardised_difference(core, coverage)
        for core, coverage in zip(
            pivot["core_share"], pivot["coverage_share"]
        )
    ]
    return pivot.sort_values(
        ["ladcd", "lsoa21cd", "dimension", "group_value"], kind="mergesort"
    ).reset_index(drop=True)


def aggregate_housing_composition(
    eligibility: pd.DataFrame,
    epc: pd.DataFrame,
    registries: GroupingRegistries | None = None,
) -> CompositionBundle:
    prepared = _prepared(eligibility, epc, registries)
    composition = _categorical_composition(prepared)
    return CompositionBundle(
        housing_composition=composition,
        numeric_summaries=_numeric_summaries(prepared),
        support_diagnostics=_support_diagnostics(composition),
    )


def aggregate_housing_composition_chunks(
    chunks: Iterable[tuple[pd.DataFrame, pd.DataFrame]],
    registries: GroupingRegistries | None = None,
) -> CompositionBundle:
    prepared_chunks = (
        _prepared(eligibility, epc, registries or GroupingRegistries.default())
        for eligibility, epc in chunks
    )
    return _aggregate_prepared_chunks(prepared_chunks)


def _aggregate_prepared_chunks(chunks: Iterable[pd.DataFrame]) -> CompositionBundle:
    categorical_parts: list[pd.DataFrame] = []
    numeric_values: dict[tuple[object, ...], list[np.ndarray]] = {}
    numeric_missing: dict[tuple[object, ...], int] = {}
    saw_chunk = False
    identity = ["lsoa21cd", "msoa21cd", "ladcd", "ladnm"]
    for prepared in chunks:
        if prepared.empty:
            continue
        saw_chunk = True
        categorical = _categorical_composition(prepared)
        categorical_parts.append(
            categorical[
                identity
                + ["population", "dimension", "group_value", "property_count"]
            ]
        )
        for population, mask in _population_masks(prepared).items():
            selected = prepared.loc[mask]
            for keys, group in selected.groupby(identity, sort=True):
                for variable in NUMERIC_STOCK_COLUMNS:
                    values = pd.to_numeric(group[variable], errors="coerce")
                    finite = values[np.isfinite(values)].to_numpy(dtype=float)
                    key = (*keys, population, variable)
                    numeric_values.setdefault(key, []).append(finite)
                    numeric_missing[key] = numeric_missing.get(key, 0) + int(
                        values.isna().sum()
                    )
    if not saw_chunk:
        raise ValueError("at least one non-empty composition chunk is required")

    categorical = pd.concat(categorical_parts, ignore_index=True)
    categorical = (
        categorical.groupby(
            identity + ["population", "dimension", "group_value"],
            sort=True,
            as_index=False,
        )["property_count"]
        .sum()
    )
    categorical["population_property_count"] = categorical.groupby(
        identity + ["population", "dimension"], sort=False
    )["property_count"].transform("sum")
    categorical["share"] = (
        categorical["property_count"] / categorical["population_property_count"]
    )
    categorical = categorical[
        identity
        + [
            "population",
            "dimension",
            "group_value",
            "property_count",
            "population_property_count",
            "share",
        ]
    ].sort_values(
        ["ladcd", "lsoa21cd", "population", "dimension", "group_value"],
        kind="mergesort",
    ).reset_index(drop=True)

    numeric_rows: list[dict[str, object]] = []
    for key in sorted(numeric_values, key=lambda value: (value[2], value[0], value[4], value[5])):
        arrays = numeric_values[key]
        values = np.concatenate(arrays) if arrays else np.asarray([], dtype=float)
        numeric_rows.append(
            {
                "lsoa21cd": key[0],
                "msoa21cd": key[1],
                "ladcd": key[2],
                "ladnm": key[3],
                "population": key[4],
                "variable": key[5],
                "nonmissing_property_count": len(values),
                "missing_property_count": numeric_missing[key],
                "mean": float(np.mean(values)) if len(values) else np.nan,
                "median": float(np.median(values)) if len(values) else np.nan,
                "q25": float(np.quantile(values, 0.25, method="linear"))
                if len(values)
                else np.nan,
                "q75": float(np.quantile(values, 0.75, method="linear"))
                if len(values)
                else np.nan,
            }
        )
    numeric = pd.DataFrame(numeric_rows).sort_values(
        ["ladcd", "lsoa21cd", "population", "variable"], kind="mergesort"
    ).reset_index(drop=True)
    return CompositionBundle(
        housing_composition=categorical,
        numeric_summaries=numeric,
        support_diagnostics=_support_diagnostics(categorical),
    )


def aggregate_housing_composition_parquet(
    eligibility_path: Path,
    epc_path: Path,
    *,
    registries: GroupingRegistries | None = None,
    batch_size: int = PROPERTY_BATCH_SIZE,
) -> CompositionBundle:
    """Stream the accepted eligibility/EPC projection into aggregate-only outputs."""
    from .streaming import iter_aligned_property_batches

    registry = registries or GroupingRegistries.default()

    def prepared_chunks():
        for eligibility, epc in iter_aligned_property_batches(
            eligibility_path,
            epc_path,
            left_columns=ELIGIBILITY_COLUMNS,
            right_columns=EPC_PROJECTION_COLUMNS,
            batch_size=int(batch_size),
        ):
            yield _prepared(eligibility, epc, registry)

    return _aggregate_prepared_chunks(prepared_chunks())


def build_archetype_summary(
    eligibility: pd.DataFrame,
    epc: pd.DataFrame,
    core_risk: pd.DataFrame,
    *,
    public_cell_minimum: int = PUBLIC_CELL_MINIMUM,
) -> pd.DataFrame:
    prepared = _prepared(eligibility, epc, None)
    central = core_risk.copy()
    for column, expected in (
        ("income_anchor", "msoa_mean"),
        ("price_geography", "actual_region"),
        ("payment_method", "Direct Debit"),
        ("risk_scenario_set", "equal_weight_S1_S2_S3"),
    ):
        if column in central:
            central = central.loc[central[column].astype(str).eq(expected)]
    if central["property_id"].isna().any() or not central["property_id"].is_unique:
        raise ValueError("central risk must contain one row per core property")
    core = prepared.loc[
        prepared["risk_estimability_status"].astype(str).eq("core_risk_estimable")
    ].merge(
        central[["property_id", "FPaR_P90"]],
        on="property_id",
        validate="one_to_one",
    )
    core["archetype"] = (
        core["property_type_harmonised"].astype(str)
        + "|"
        + core["epc_band_harmonised"].astype(str)
        + "|"
        + core["tenure_proxy_harmonised"].astype(str)
        + "|"
        + core["canonical_price_carrier"].astype(str)
    )
    grouped = (
        core.groupby(["ladcd", "ladnm", "archetype"], sort=True, as_index=False)
        .agg(
            property_count=("property_id", "size"),
            mean_property_FPaR_P90=("FPaR_P90", "mean"),
        )
    )
    grouped["archetype_publication_status"] = np.where(
        grouped["property_count"] >= int(public_cell_minimum),
        "publishable",
        "pooled_small_cell",
    )
    publishable = grouped.loc[
        grouped["archetype_publication_status"].eq("publishable")
    ].copy()
    small = grouped.loc[grouped["archetype_publication_status"].eq("pooled_small_cell")].copy()
    if not small.empty:
        small["weighted_risk"] = small["mean_property_FPaR_P90"] * small["property_count"]
        pooled = (
            small.groupby(["ladcd", "ladnm"], sort=True, as_index=False)
            .agg(
                property_count=("property_count", "sum"),
                weighted_risk=("weighted_risk", "sum"),
            )
        )
        pooled["archetype"] = "suppressed_small_cell_pool"
        pooled["mean_property_FPaR_P90"] = (
            pooled["weighted_risk"] / pooled["property_count"]
        )
        pooled["archetype_publication_status"] = "pooled_small_cell"
        pooled = pooled.drop(columns=["weighted_risk"])
        publishable = pd.concat([publishable, pooled], ignore_index=True)
    columns = [
        "ladcd",
        "ladnm",
        "archetype",
        "property_count",
        "mean_property_FPaR_P90",
        "archetype_publication_status",
    ]
    return publishable.loc[:, columns].sort_values(
        ["ladcd", "archetype"], kind="mergesort"
    ).reset_index(drop=True)


def build_archetype_summary_parquet(
    eligibility_path: Path,
    epc_path: Path,
    core_risk_path: Path,
    *,
    public_cell_minimum: int = PUBLIC_CELL_MINIMUM,
    batch_size: int = PROPERTY_BATCH_SIZE,
) -> pd.DataFrame:
    """Stream housing descriptors and join only a two-column central-risk projection."""
    from .streaming import iter_aligned_property_batches, load_property_metric_path

    central = load_property_metric_path(
        core_risk_path,
        metric_column="FPaR_P90",
        filters={
            "income_anchor": "msoa_mean",
            "price_geography": "actual_region",
            "payment_method": "Direct Debit",
            "risk_scenario_set": "equal_weight_S1_S2_S3",
        },
        batch_size=int(batch_size),
    )
    central_index = central.set_index("property_id")["FPaR_P90"]
    grouped_parts: list[pd.DataFrame] = []
    seen_core = 0
    for eligibility, epc in iter_aligned_property_batches(
        eligibility_path,
        epc_path,
        left_columns=ELIGIBILITY_COLUMNS,
        right_columns=EPC_PROJECTION_COLUMNS,
        batch_size=int(batch_size),
    ):
        prepared = _prepared(eligibility, epc, GroupingRegistries.default())
        core = prepared.loc[
            prepared["risk_estimability_status"].astype(str).eq("core_risk_estimable")
        ].copy()
        if core.empty:
            continue
        risk = central_index.reindex(core["property_id"].astype(str))
        if risk.isna().any():
            raise ValueError("streamed archetype core property lacks central FPaR")
        core["FPaR_P90"] = risk.to_numpy(dtype=float)
        core["archetype"] = (
            core["property_type_harmonised"].astype(str)
            + "|"
            + core["epc_band_harmonised"].astype(str)
            + "|"
            + core["tenure_proxy_harmonised"].astype(str)
            + "|"
            + core["canonical_price_carrier"].astype(str)
        )
        part = (
            core.assign(weighted_risk=core["FPaR_P90"])
            .groupby(["ladcd", "ladnm", "archetype"], sort=True, as_index=False)
            .agg(property_count=("property_id", "size"), risk_sum=("weighted_risk", "sum"))
        )
        grouped_parts.append(part)
        seen_core += len(core)
    if seen_core != len(central):
        raise ValueError("streamed archetype core denominator differs from central risk")
    grouped = (
        pd.concat(grouped_parts, ignore_index=True)
        .groupby(["ladcd", "ladnm", "archetype"], sort=True, as_index=False)
        .agg(property_count=("property_count", "sum"), risk_sum=("risk_sum", "sum"))
    )
    grouped["mean_property_FPaR_P90"] = grouped["risk_sum"] / grouped["property_count"]
    grouped = grouped.drop(columns=["risk_sum"])
    grouped["archetype_publication_status"] = np.where(
        grouped["property_count"] >= int(public_cell_minimum),
        "publishable",
        "pooled_small_cell",
    )
    publishable = grouped.loc[
        grouped["archetype_publication_status"].eq("publishable")
    ].copy()
    small = grouped.loc[
        grouped["archetype_publication_status"].eq("pooled_small_cell")
    ].copy()
    if not small.empty:
        small["weighted_risk"] = small["mean_property_FPaR_P90"] * small["property_count"]
        pooled = (
            small.groupby(["ladcd", "ladnm"], sort=True, as_index=False)
            .agg(property_count=("property_count", "sum"), weighted_risk=("weighted_risk", "sum"))
        )
        pooled["archetype"] = "suppressed_small_cell_pool"
        pooled["mean_property_FPaR_P90"] = pooled["weighted_risk"] / pooled["property_count"]
        pooled["archetype_publication_status"] = "pooled_small_cell"
        publishable = pd.concat(
            [publishable, pooled.drop(columns=["weighted_risk"])], ignore_index=True
        )
    columns = [
        "ladcd",
        "ladnm",
        "archetype",
        "property_count",
        "mean_property_FPaR_P90",
        "archetype_publication_status",
    ]
    return publishable.loc[:, columns].sort_values(
        ["ladcd", "archetype"], kind="mergesort"
    ).reset_index(drop=True)
