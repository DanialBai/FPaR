"""Bounded-memory readers for accepted WP5 property-level inputs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import PROPERTY_BATCH_SIZE


def _parquet_batches(
    path: Path,
    columns: Sequence[str],
    batch_size: int,
) -> Iterator[pd.DataFrame]:
    parquet = pq.ParquetFile(path)
    missing = sorted(set(columns) - set(parquet.schema_arrow.names))
    if missing:
        raise ValueError(f"Parquet source is missing projected columns: {missing}")
    for batch in parquet.iter_batches(batch_size=int(batch_size), columns=list(columns)):
        yield batch.to_pandas()


def _property_order_state(path: Path, batch_size: int) -> tuple[int, bool]:
    """Return row count and whether property IDs are globally strictly ordered."""
    rows = 0
    ordered = True
    previous_id: str | None = None
    for batch in _parquet_batches(path, ("property_id",), int(batch_size)):
        ids = batch["property_id"].astype("string")
        if ids.isna().any():
            raise ValueError("aligned property identity/order contains missing IDs")
        if ids.duplicated().any() or not ids.is_monotonic_increasing:
            ordered = False
        if previous_id is not None and str(ids.iloc[0]) <= previous_id:
            ordered = False
        previous_id = str(ids.iloc[-1])
        rows += len(ids)
    if rows == 0:
        raise ValueError("aligned property tables must not be empty")
    return rows, ordered


def _ordered_projection_batches(
    path: Path,
    columns: Sequence[str],
    batch_size: int,
    *,
    already_ordered: bool,
) -> Iterator[pd.DataFrame]:
    if already_ordered:
        yield from _parquet_batches(path, columns, int(batch_size))
        return

    # The approved contract permits selected property columns to be projected
    # in memory.  Sort only an unordered side; never materialise raw fact tables.
    frame = pq.read_table(path, columns=list(columns)).to_pandas()
    ids = frame["property_id"].astype("string")
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("aligned property identity/order contains missing or duplicate IDs")
    frame["property_id"] = ids
    frame = frame.sort_values("property_id", kind="mergesort").reset_index(drop=True)
    for start in range(0, len(frame), int(batch_size)):
        yield frame.iloc[start : start + int(batch_size)].copy().reset_index(drop=True)


def iter_aligned_property_batches(
    left_path: Path,
    right_path: Path,
    *,
    left_columns: Sequence[str],
    right_columns: Sequence[str],
    batch_size: int = PROPERTY_BATCH_SIZE,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Align property projections by ID despite physical order/row-group differences."""
    if int(batch_size) <= 0:
        raise ValueError("aligned batch size must be positive")
    left_projection = tuple(dict.fromkeys(("property_id", *left_columns)))
    right_projection = tuple(dict.fromkeys(("property_id", *right_columns)))
    left_rows, left_ordered = _property_order_state(left_path, int(batch_size))
    right_rows, right_ordered = _property_order_state(right_path, int(batch_size))
    if left_rows != right_rows:
        raise ValueError("aligned property tables have different row counts")
    left_iterator = iter(
        _ordered_projection_batches(
            left_path,
            left_projection,
            int(batch_size),
            already_ordered=left_ordered,
        )
    )
    right_iterator = iter(
        _ordered_projection_batches(
            right_path,
            right_projection,
            int(batch_size),
            already_ordered=right_ordered,
        )
    )
    left_buffer = pd.DataFrame(columns=left_projection)
    right_buffer = pd.DataFrame(columns=right_projection)
    left_done = False
    right_done = False
    previous_id: str | None = None
    while True:
        if left_buffer.empty and not left_done:
            try:
                left_buffer = next(left_iterator).reset_index(drop=True)
            except StopIteration:
                left_done = True
        if right_buffer.empty and not right_done:
            try:
                right_buffer = next(right_iterator).reset_index(drop=True)
            except StopIteration:
                right_done = True
        if left_buffer.empty or right_buffer.empty:
            if left_done and right_done and left_buffer.empty and right_buffer.empty:
                break
            if (left_done and left_buffer.empty) != (right_done and right_buffer.empty):
                raise ValueError("aligned property tables have different row counts")
            continue
        take = min(len(left_buffer), len(right_buffer), int(batch_size))
        left = left_buffer.iloc[:take].copy().reset_index(drop=True)
        right = right_buffer.iloc[:take].copy().reset_index(drop=True)
        left_ids = left["property_id"].astype("string")
        right_ids = right["property_id"].astype("string")
        if left_ids.isna().any() or right_ids.isna().any() or not left_ids.equals(right_ids):
            raise ValueError("aligned property identity/order differs between sources")
        if left_ids.duplicated().any():
            raise ValueError("aligned property stream contains duplicate IDs")
        if previous_id is not None and str(left_ids.iloc[0]) <= previous_id:
            raise ValueError("aligned property stream is not globally strictly ordered")
        if not left_ids.is_monotonic_increasing:
            raise ValueError("aligned property stream is not ordered within a batch")
        left["property_id"] = left_ids
        right["property_id"] = right_ids
        previous_id = str(left_ids.iloc[-1])
        yield left.loc[:, left_projection], right.loc[:, right_projection]
        left_buffer = left_buffer.iloc[take:].reset_index(drop=True)
        right_buffer = right_buffer.iloc[take:].reset_index(drop=True)


def _apply_filters(frame: pd.DataFrame, filters: Mapping[str, object]) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for column, expected in filters.items():
        if column not in frame:
            raise ValueError(f"stream filter column is missing: {column}")
        if isinstance(expected, (tuple, list, set, frozenset)):
            mask &= frame[column].astype(str).isin([str(value) for value in expected])
        else:
            mask &= frame[column].astype(str).eq(str(expected))
    return mask


def aggregate_lsoa_metric_parquet(
    path: Path,
    *,
    metric_column: str,
    filters: Mapping[str, object],
    sample_flag: str | None = None,
    exclude_property_ids: set[str] | None = None,
    batch_size: int = PROPERTY_BATCH_SIZE,
) -> pd.DataFrame:
    """Aggregate one predeclared property-risk path without materialising the table."""
    columns = ["property_id", "lsoa21cd", "ladcd", "msoa21cd", metric_column, *filters]
    if sample_flag:
        columns.append(sample_flag)
    columns = list(dict.fromkeys(columns))
    partials: list[pd.DataFrame] = []
    previous_property: str | None = None
    selected_rows = 0
    for batch in _parquet_batches(path, columns, int(batch_size)):
        mask = _apply_filters(batch, filters)
        if sample_flag:
            mask &= batch[sample_flag].fillna(False).astype(bool)
        if exclude_property_ids:
            mask &= ~batch["property_id"].astype(str).isin(exclude_property_ids)
        selected = batch.loc[
            mask,
            ["property_id", "lsoa21cd", "ladcd", "msoa21cd", metric_column],
        ].copy()
        if selected.empty:
            continue
        ids = selected["property_id"].astype("string")
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError("selected metric path has missing or duplicate property IDs")
        if previous_property is not None and str(ids.iloc[0]) <= previous_property:
            raise ValueError("selected metric path is not globally property ordered or unique")
        if not ids.is_monotonic_increasing:
            raise ValueError("selected metric path is not property ordered within batch")
        previous_property = str(ids.iloc[-1])
        values = pd.to_numeric(selected[metric_column], errors="coerce")
        if values.isna().any() or (~np.isfinite(values)).any():
            raise ValueError("selected metric path contains non-finite values")
        selected[metric_column] = values
        grouped = (
            selected.groupby(["lsoa21cd", "ladcd", "msoa21cd"], sort=True, as_index=False)
            .agg(metric_sum=(metric_column, "sum"), metric_property_count=("property_id", "size"))
        )
        partials.append(grouped)
        selected_rows += len(selected)
    if selected_rows == 0:
        raise ValueError("selected metric path is empty")
    combined = pd.concat(partials, ignore_index=True)
    identity_counts = combined.groupby("lsoa21cd")[["ladcd", "msoa21cd"]].nunique()
    if (identity_counts > 1).any().any():
        raise ValueError("selected metric path has inconsistent LSOA geography")
    result = (
        combined.groupby(["lsoa21cd", "ladcd", "msoa21cd"], sort=True, as_index=False)
        .agg(metric_sum=("metric_sum", "sum"), metric_property_count=("metric_property_count", "sum"))
    )
    result["metric_mean"] = result["metric_sum"] / result["metric_property_count"]
    return result.drop(columns=["metric_sum"]).sort_values(
        ["ladcd", "lsoa21cd"], kind="mergesort"
    ).reset_index(drop=True)


def load_property_metric_path(
    path: Path,
    *,
    metric_column: str,
    filters: Mapping[str, object],
    batch_size: int = PROPERTY_BATCH_SIZE,
) -> pd.DataFrame:
    """Load only property identity and one metric from one unique registered path."""
    columns = list(dict.fromkeys(["property_id", "lsoa21cd", metric_column, *filters]))
    parts: list[pd.DataFrame] = []
    previous_property: str | None = None
    for batch in _parquet_batches(path, columns, int(batch_size)):
        selected = batch.loc[
            _apply_filters(batch, filters),
            ["property_id", "lsoa21cd", metric_column],
        ].copy()
        if selected.empty:
            continue
        ids = selected["property_id"].astype("string")
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError("selected property metric path has duplicate IDs")
        if previous_property is not None and str(ids.iloc[0]) <= previous_property:
            raise ValueError("selected property metric path is not globally ordered")
        if not ids.is_monotonic_increasing:
            raise ValueError("selected property metric path is not batch ordered")
        previous_property = str(ids.iloc[-1])
        values = pd.to_numeric(selected[metric_column], errors="coerce")
        if values.isna().any() or (~np.isfinite(values)).any():
            raise ValueError("selected property metric contains non-finite values")
        selected[metric_column] = values
        parts.append(selected)
    if not parts:
        raise ValueError("selected property metric path is empty")
    result = pd.concat(parts, ignore_index=True)
    if result["property_id"].duplicated().any():
        raise ValueError("selected property metric path is not unique")
    return result


def aggregate_lsoa_denominators_parquet(
    path: Path,
    *,
    sample_flag: str = "sample_coverage",
    population_filters: Mapping[str, object] | None = None,
    exclude_property_ids: set[str] | None = None,
    batch_size: int = PROPERTY_BATCH_SIZE,
) -> pd.DataFrame:
    """Count coverage and nested core properties for one registered population."""
    filters = dict(population_filters or {})
    columns = list(
        dict.fromkeys(
            [
                "property_id",
                "lsoa21cd",
                "ladcd",
                "msoa21cd",
                sample_flag,
                "core_scenario_eligible",
                *filters,
            ]
        )
    )
    partials: list[pd.DataFrame] = []
    previous_property: str | None = None
    for batch in _parquet_batches(path, columns, int(batch_size)):
        ids = batch["property_id"].astype("string")
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError("eligibility denominator source has duplicate property IDs")
        if previous_property is not None and str(ids.iloc[0]) <= previous_property:
            raise ValueError("eligibility denominator source is not globally ordered")
        if not ids.is_monotonic_increasing:
            raise ValueError("eligibility denominator source is not batch ordered")
        previous_property = str(ids.iloc[-1])
        population = batch[sample_flag].fillna(False).astype(bool)
        if filters:
            population &= _apply_filters(batch, filters)
        if exclude_property_ids:
            population &= ~batch["property_id"].astype(str).isin(exclude_property_ids)
        core = population & batch["core_scenario_eligible"].fillna(False).astype(bool)
        work = batch[["lsoa21cd", "ladcd", "msoa21cd"]].copy()
        work["coverage_property_count"] = population.astype("int64")
        work["core_risk_eligible_count"] = core.astype("int64")
        partials.append(
            work.groupby(
                ["lsoa21cd", "ladcd", "msoa21cd"], sort=True, as_index=False
            )[["coverage_property_count", "core_risk_eligible_count"]].sum()
        )
    if not partials:
        raise ValueError("eligibility denominator source is empty")
    result = (
        pd.concat(partials, ignore_index=True)
        .groupby(["lsoa21cd", "ladcd", "msoa21cd"], sort=True, as_index=False)[
            ["coverage_property_count", "core_risk_eligible_count"]
        ]
        .sum()
    )
    result["core_eligible_share_of_coverage"] = np.where(
        result["coverage_property_count"] > 0,
        result["core_risk_eligible_count"] / result["coverage_property_count"],
        0.0,
    )
    return result.sort_values(["ladcd", "lsoa21cd"], kind="mergesort").reset_index(drop=True)


def scan_epc_property_ids_equal(
    path: Path,
    *,
    column: str,
    value: object,
    batch_size: int = PROPERTY_BATCH_SIZE,
) -> set[str]:
    """Return the bounded set of property IDs matching one pre-registered EPC flag."""
    matches: set[str] = set()
    for batch in _parquet_batches(path, ("property_id", column), int(batch_size)):
        selected = batch.loc[batch[column].eq(value), "property_id"].astype("string")
        if selected.isna().any() or selected.duplicated().any():
            raise ValueError("EPC equality scan returned missing or duplicate IDs")
        overlap = matches.intersection(selected.astype(str))
        if overlap:
            raise ValueError("EPC equality scan encountered repeated property IDs")
        matches.update(selected.astype(str))
    return matches


def aggregate_price_geography_parquet(
    path: Path,
    *,
    batch_size: int = PROPERTY_BATCH_SIZE,
) -> pd.DataFrame:
    """Aggregate accepted actual-minus-common property differences by LSOA."""
    parquet = pq.ParquetFile(path)
    difference_columns = sorted(
        column
        for column in parquet.schema_arrow.names
        if column.startswith("actual_minus_common_")
    )
    if "actual_minus_common_FPaR_P90" not in difference_columns:
        raise ValueError("price-geography comparison lacks the FPaR difference")
    columns = ["property_id", "lsoa21cd", "ladcd", "msoa21cd", *difference_columns]
    partials: list[pd.DataFrame] = []
    total_rows = 0
    previous_property: str | None = None
    for batch in _parquet_batches(path, columns, int(batch_size)):
        ids = batch["property_id"].astype("string")
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError("price-geography path has missing or duplicate property IDs")
        if previous_property is not None and str(ids.iloc[0]) <= previous_property:
            raise ValueError("price-geography path is not globally ordered")
        if not ids.is_monotonic_increasing:
            raise ValueError("price-geography path is not ordered within batch")
        previous_property = str(ids.iloc[-1])
        numeric = batch[difference_columns].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any() or (~np.isfinite(numeric.to_numpy(dtype=float))).any():
            raise ValueError("price-geography differences must be complete and finite")
        work = batch[["lsoa21cd", "ladcd", "msoa21cd"]].copy()
        work[difference_columns] = numeric
        grouped = work.groupby(
            ["lsoa21cd", "ladcd", "msoa21cd"], sort=True, as_index=False
        )[difference_columns].agg(["sum", "count"])
        grouped.columns = [
            "lsoa21cd",
            "ladcd",
            "msoa21cd",
            *[
                f"{column}__{stat}"
                for column in difference_columns
                for stat in ("sum", "count")
            ],
        ]
        partials.append(grouped)
        total_rows += len(batch)
    if total_rows == 0:
        raise ValueError("price-geography comparison is empty")
    combined = pd.concat(partials, ignore_index=True)
    aggregate_columns = [
        column for column in combined if column.endswith("__sum") or column.endswith("__count")
    ]
    result = combined.groupby(
        ["lsoa21cd", "ladcd", "msoa21cd"], sort=True, as_index=False
    )[aggregate_columns].sum()
    for column in difference_columns:
        result[f"mean_{column}"] = result[f"{column}__sum"] / result[f"{column}__count"]
    count_columns = [f"{column}__count" for column in difference_columns]
    if not result[count_columns].nunique(axis=1).eq(1).all():
        raise ValueError("price-geography comparison metric denominators differ")
    result["property_count"] = result[count_columns[0]].astype("int64")
    result = result.drop(columns=aggregate_columns)
    return result.sort_values(["ladcd", "lsoa21cd"], kind="mergesort").reset_index(drop=True)
