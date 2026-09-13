"""Read-only ordering, warning, and resource diagnostics for WP4 preflight."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from typing import Mapping

import pandas as pd
import pyarrow.parquet as pq

from .config import SUPPORT_BANDS


@dataclass(frozen=True)
class FactOrderAudit:
    artifact: str
    row_count: int
    property_count: int
    rows_per_property: int
    row_group_count: int
    maximum_row_group_rows: int
    globally_ordered: bool
    complete_groups: bool


@dataclass(frozen=True)
class PreflightReport:
    coverage_properties: int
    core_properties: int
    oil_properties: int
    partial_fact_properties: int
    unsupported_no_fact_properties: int
    lsoa_count: int
    lad_count: int
    source_receipt_count: int
    core_fact_audit: FactOrderAudit
    oil_fact_audit: FactOrderAudit
    representative_property_count: int
    representative_fact_rows: int
    representative_elapsed_seconds: float
    peak_memory_bytes: int
    projected_final_output_bytes: int
    projected_required_disk_bytes: int
    free_disk_bytes: int
    warning_inventory: tuple[Mapping[str, object], ...]
    hard_gate_passed: bool

    def as_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["warning_inventory"] = [dict(row) for row in self.warning_inventory]
        return value


def audit_fact_order(path: Path, *, rows_per_property: int) -> FactOrderAudit:
    """Scan only property IDs and prove global ordering plus exact group size."""
    if rows_per_property <= 0:
        raise ValueError("rows_per_property must be positive")
    path = Path(path)
    parquet = pq.ParquetFile(path)
    if "property_id" not in parquet.schema_arrow.names:
        raise ValueError(f"fact artifact lacks property_id: {path}")
    row_groups = parquet.metadata.num_row_groups
    maximum_row_group = max(
        (
            parquet.metadata.row_group(index).num_rows
            for index in range(row_groups)
        ),
        default=0,
    )
    previous_value: str | None = None
    current_value: str | None = None
    current_count = 0
    property_count = 0
    ordered = True
    complete = True
    observed_rows = 0
    for batch in parquet.iter_batches(
        batch_size=100_000, columns=["property_id"], use_threads=False
    ):
        values = batch.column(0).to_pylist()
        observed_rows += len(values)
        for raw in values:
            if raw is None:
                ordered = complete = False
                continue
            value = str(raw)
            if previous_value is not None and value < previous_value:
                ordered = False
            previous_value = value
            if current_value is None:
                current_value = value
                current_count = 1
            elif value == current_value:
                current_count += 1
            else:
                property_count += 1
                complete &= current_count == rows_per_property
                current_value = value
                current_count = 1
    if current_value is not None:
        property_count += 1
        complete &= current_count == rows_per_property
    complete &= observed_rows == parquet.metadata.num_rows
    return FactOrderAudit(
        artifact=path.name,
        row_count=int(observed_rows),
        property_count=int(property_count),
        rows_per_property=int(rows_per_property),
        row_group_count=int(row_groups),
        maximum_row_group_rows=int(maximum_row_group),
        globally_ordered=bool(ordered),
        complete_groups=bool(complete),
    )


def build_warning_inventory(
    eligibility: pd.DataFrame,
    baseline_burden: pd.DataFrame,
) -> tuple[dict[str, object], ...]:
    """Quantify predeclared construct warnings without selecting a model."""
    rows: list[dict[str, object]] = []

    def add(warning_id: str, affected_count: int, scope: str, consequence: str) -> None:
        rows.append(
            {
                "warning_id": warning_id,
                "affected_count": int(affected_count),
                "scope": scope,
                "consequence": consequence,
            }
        )

    status = eligibility["risk_estimability_status"]
    add(
        "partial_diagnostic_available_not_in_risk",
        int(status.eq("partial_diagnostic_available_not_in_risk").sum()),
        "coverage properties",
        "retained outside the canonical risk denominator",
    )
    add(
        "unsupported_or_unpriced_not_estimable",
        int(status.eq("unsupported_or_unpriced_not_estimable").sum()),
        "coverage properties",
        "retained as not estimable rather than zero risk",
    )
    add(
        "income_source_fit_mape_over_5pct",
        int((baseline_burden["income_source_fit_mape_pct_weighted"] > 5.0).sum()),
        "coverage properties",
        "published-decile fit diagnostic retained; no exclusion or refit",
    )
    add(
        "income_finite_variance_constraint_binding",
        int(baseline_burden["income_variance_constraint_binding_any"].fillna(False).sum()),
        "coverage properties",
        "finite-variance boundary diagnostic retained; no exclusion or refit",
    )
    add(
        "income_merged_mixture",
        int(baseline_burden["income_component_count"].eq(2).sum()),
        "coverage properties",
        "two-component CDF evaluated exactly for merged 2021 LSOAs",
    )
    add(
        "transition_window",
        int(baseline_burden["sap_version_transition_uncertain"].fillna(False).sum()),
        "coverage properties",
        "requires method stratification; no alternative property cost bridge in WP4",
    )
    add(
        "score_100_zero_baseline",
        int(baseline_burden["sap_zero_cost_flag"].fillna(False).sum()),
        "coverage properties",
        "retained subject to the registered exclusion sensitivity",
    )
    for method, count in (
        baseline_burden["inferred_method_class"].astype(str).value_counts().sort_index().items()
    ):
        add(
            f"method_composition:{method}",
            int(count),
            "coverage properties",
            "method-specific structural basis must remain visible",
        )
    lsoa = eligibility.groupby("lsoa21cd", observed=True).agg(
        coverage=("property_id", "count"),
        core=(
            "risk_estimability_status",
            lambda value: int(value.eq("core_risk_estimable").sum()),
        ),
    )
    share = lsoa["core"] / lsoa["coverage"]
    for band in SUPPORT_BANDS:
        add(
            f"lsoa_core_support_below_{int(100 * band)}pct",
            int(share.lt(band).sum()),
            "LSOAs",
            "diagnostic only; not an assessability cutoff",
        )
    oil = eligibility.loc[status.eq("oil_risk_estimable")].groupby("ladcd").size()
    for ladcd in eligibility["ladcd"].astype(str).drop_duplicates().sort_values():
        count = int(oil.get(ladcd, 0))
        if count < 30:
            add(
                f"sparse_oil:{ladcd}",
                count,
                "oil-eligible properties",
                "LAD oil results require sparse interpretation",
            )
    return tuple(rows)


def projected_output_bytes(
    representative_products: Mapping[str, pd.DataFrame],
    *,
    representative_properties: int,
    total_properties: int,
    coverage_frames: tuple[pd.DataFrame, ...],
) -> int:
    """Conservative uncompressed projection from one bounded logical batch."""
    if representative_properties <= 0 or total_properties <= 0:
        raise ValueError("projection denominators must be positive")
    sampled = sum(
        int(frame.memory_usage(index=False, deep=True).sum())
        for frame in representative_products.values()
    )
    scaled = sampled * float(total_properties) / float(representative_properties)
    coverage = sum(
        int(frame.memory_usage(index=False, deep=True).sum())
        for frame in coverage_frames
    )
    return int(ceil(scaled + coverage))
