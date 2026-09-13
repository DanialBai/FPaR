"""Outcome-blind real-input resource and schema preflight for WP5."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import time

import pandas as pd
import pyarrow.parquet as pq

from .config import (
    COMPOSITION_REFERENCE_CATEGORIES,
    DEFAULT_GEOMETRY_FILE,
    GEOMETRY_CRS,
    GEOMETRY_LAYER,
    GEOMETRY_SHA256,
)
from .groupings import GroupingRegistries, harmonise_epc_projection, normalise_source_value
from .inputs import load_accepted_inputs, load_geometry_input_receipt
from .models import cluster_bootstrap_contrast
from .spatial import load_approved_geometry, queen_adjacency
from .support import BOUNDED_SUPPORT, HIGH_SUPPORT, NOT_ASSESSABLE, assign_assessability
from .streaming import iter_aligned_property_batches


_LOCK_NAME = ".six_area_hidden_fuel_price_exposure.publication.lock"
_GROUPING_SOURCES = {
    "property_type_group": "property_type",
    "built_form_group": "built_form",
    "tenure_group": "tenure_proxy",
    "current_energy_rating": "epc_band",
    "construction_age_band": "construction_age",
    "walls_energy_eff": "fabric",
    "roof_energy_eff": "fabric",
    "windows_energy_eff": "fabric",
    "floor_energy_eff": "fabric",
}


@dataclass(frozen=True)
class PreflightReport:
    hard_gate_passed: bool
    source_receipt_count: int
    coverage_property_count: int
    core_property_count: int
    lsoa_count: int
    msoa_count: int
    lad_count: int
    classifiable_lsoa_count: int
    high_support_lsoa_count: int
    bounded_support_lsoa_count: int
    not_assessable_lsoa_count: int
    representative_property_count: int
    representative_scan_seconds: float
    full_identity_property_count: int
    full_identity_scan_seconds: float
    peak_working_set_bytes: int
    source_schema_summary_json: str
    grouping_unique_counts_json: str
    grouping_missing_counts_json: str
    model_matrix_row_count: int
    model_matrix_registered_column_count: int
    model_cluster_count: int
    model_fold_count: int
    bootstrap_benchmark_seconds_json: str
    descriptive_profile_projected_variable_upper_bound: int
    descriptive_profile_projected_row_upper_bound: int
    descriptive_profile_projected_bootstrap_call_upper_bound: int
    descriptive_profile_projected_bootstrap_seconds_upper_bound: float
    geometry_status: str
    geometry_lsoa_count: int
    geometry_island_count: int
    geometry_undirected_link_count: int
    geometry_crs: str
    projected_final_output_bytes: int
    projected_required_disk_bytes: int
    free_disk_bytes: int
    output_root_existed_before: bool
    output_root_existed_after: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _current_peak_rss() -> int:
    try:
        import psutil

        memory = psutil.Process(os.getpid()).memory_info()
        return int(getattr(memory, "peak_wset", memory.rss))
    except Exception:
        return 1


def _trusted_output_without_create(output_root: Path, trusted_root: Path) -> tuple[Path, bool]:
    root = Path(trusted_root)
    if not root.exists() or not root.is_dir() or root.is_symlink():
        raise ValueError("trusted root must be a regular directory")
    root = root.resolve(strict=True)
    output = Path(output_root)
    if output.exists() and output.is_symlink():
        raise ValueError("preflight output root must not be a symlink")
    output = output.resolve(strict=False)
    try:
        output.relative_to(root)
    except ValueError as exc:
        raise ValueError("preflight output root is outside trusted root") from exc
    existed = output.exists()
    if existed and not output.is_dir():
        raise ValueError("preflight output root must be a directory when present")
    if (output / _LOCK_NAME).exists() or (output / _LOCK_NAME).is_symlink():
        raise ValueError("preflight refuses an existing publication lock")
    return output, existed


def _output_tree_state(path: Path) -> tuple[tuple[str, int, int], ...]:
    if not path.exists():
        return ()
    return tuple(
        sorted(
            (
                item.relative_to(path).as_posix(),
                int(item.stat().st_size) if item.is_file() else -1,
                int(item.stat().st_mtime_ns),
            )
            for item in path.rglob("*")
        )
    )


def _grouping_registry_map(registries: GroupingRegistries, registry_name: str):
    return getattr(registries, registry_name)


def _scan_grouping_coverage(
    epc_path: Path,
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    parquet = pq.ParquetFile(epc_path)
    observed: dict[str, set[str]] = {column: set() for column in _GROUPING_SOURCES}
    missing: dict[str, int] = {column: 0 for column in _GROUPING_SOURCES}
    for batch in parquet.iter_batches(
        batch_size=100_000, columns=list(_GROUPING_SOURCES)
    ):
        frame = batch.to_pandas()
        for column in _GROUPING_SOURCES:
            missing[column] += int(frame[column].isna().sum())
            observed[column].update(frame[column].map(normalise_source_value).astype(str))
    registries = GroupingRegistries.default()
    target_counts: dict[str, int] = {}
    for column, registry_name in _GROUPING_SOURCES.items():
        registry = _grouping_registry_map(registries, registry_name)
        allowed = set(registry)
        uncovered = sorted(observed[column] - allowed)
        if uncovered:
            raise ValueError(f"unregistered real EPC grouping values for {column}: {uncovered}")
        dimension = {
            "property_type_group": "property_type",
            "built_form_group": "built_form",
            "tenure_group": "tenure_proxy",
            "current_energy_rating": "epc_band",
            "construction_age_band": "construction_age",
            "walls_energy_eff": "wall_efficiency",
            "roof_energy_eff": "roof_efficiency",
            "windows_energy_eff": "window_efficiency",
            "floor_energy_eff": "floor_efficiency",
        }[column]
        targets = {str(registry[value]) for value in observed[column]}
        reference = str(COMPOSITION_REFERENCE_CATEGORIES[dimension])
        if reference not in targets:
            raise ValueError(f"registered model reference is absent in real EPC data: {dimension}")
        target_counts[dimension] = len(targets)
    return (
        {column: len(values) for column, values in observed.items()},
        missing,
        target_counts,
    )


def _full_identity_scan(
    eligibility_path: Path,
    epc_path: Path,
) -> tuple[int, float, dict[str, int]]:
    identity = (
        "source_lad_code",
        "ladcd",
        "ladnm",
        "lsoa21cd",
        "msoa21cd",
        "sample_coverage",
        "sample_valid10",
        "sample_strict_uprn",
        "sample_valid10_strict_uprn",
    )
    left_columns = (*identity, "inferred_method_class", "sap_version_transition_uncertain", "canonical_price_carrier")
    started = time.perf_counter()
    count = 0
    categories = {
        "method": set(),
        "transition_flag": set(),
        "price_carrier": set(),
    }
    for eligibility, epc in iter_aligned_property_batches(
        eligibility_path,
        epc_path,
        left_columns=left_columns,
        right_columns=identity,
    ):
        for column in identity:
            left = eligibility[column].astype("string").fillna("<NA>")
            right = epc[column].astype("string").fillna("<NA>")
            if not left.equals(right):
                raise ValueError(f"full eligibility/EPC identity differs for {column}")
        categories["method"].update(
            eligibility["inferred_method_class"].astype("string").dropna().astype(str)
        )
        categories["transition_flag"].update(
            eligibility["sap_version_transition_uncertain"].astype("string").dropna().astype(str)
        )
        categories["price_carrier"].update(
            eligibility["canonical_price_carrier"].astype("string").dropna().astype(str)
        )
        count += len(eligibility)
    for dimension, values in categories.items():
        reference = str(COMPOSITION_REFERENCE_CATEGORIES[dimension])
        if reference not in values:
            raise ValueError(f"registered model reference is absent: {dimension}")
    return count, float(time.perf_counter() - started), {
        dimension: len(values) for dimension, values in categories.items()
    }


def _source_schema_summary(root: Path, receipts) -> dict[str, object]:
    summary: dict[str, object] = {}
    for receipt in receipts:
        path = Path(root) / receipt.relative_path
        if path.suffix.casefold() == ".parquet":
            parquet = pq.ParquetFile(path)
            summary[str(receipt.source_id)] = {
                "format": "parquet",
                "row_count": int(parquet.metadata.num_rows),
                "column_count": len(parquet.schema_arrow.names),
                "columns": list(parquet.schema_arrow.names),
            }
        else:
            summary[str(receipt.source_id)] = {
                "format": path.suffix.casefold().lstrip(".") or "extensionless",
                "byte_size": int(receipt.byte_size),
            }
    return summary


def _representative_join(
    eligibility_path: Path,
    epc_path: Path,
    requested: int,
) -> tuple[int, float, int]:
    if int(requested) <= 0:
        raise ValueError("representative property count must be positive")
    eligibility_columns = [
        "property_id",
        "source_lad_code",
        "ladcd",
        "ladnm",
        "lsoa21cd",
        "msoa21cd",
        "sample_coverage",
        "sample_valid10",
        "sample_strict_uprn",
        "sample_valid10_strict_uprn",
        "inferred_method_class",
        "sap_version_transition_uncertain",
        "canonical_price_carrier",
        "core_scenario_eligible",
        "risk_estimability_status",
    ]
    eligibility_pf = pq.ParquetFile(eligibility_path)
    batch = next(
        eligibility_pf.iter_batches(
            batch_size=max(int(requested), 1), columns=eligibility_columns
        )
    ).to_pandas()
    selected = batch.iloc[: min(int(requested), len(batch))].copy()
    ids = set(selected["property_id"].astype(str))
    epc_columns = [
        "property_id",
        "source_lad_code",
        "ladcd",
        "ladnm",
        "lsoa21cd",
        "msoa21cd",
        "sample_coverage",
        "sample_valid10",
        "sample_strict_uprn",
        "sample_valid10_strict_uprn",
        "property_type_group",
        "built_form_group",
        "tenure_group",
        "current_energy_rating",
        "construction_age_band",
        "walls_energy_eff",
        "roof_energy_eff",
        "windows_energy_eff",
        "floor_energy_eff",
    ]
    started = time.perf_counter()
    matches: list[pd.DataFrame] = []
    found: set[str] = set()
    for epc_batch in pq.ParquetFile(epc_path).iter_batches(
        batch_size=100_000, columns=epc_columns
    ):
        frame = epc_batch.to_pandas()
        mask = frame["property_id"].astype(str).isin(ids - found)
        if mask.any():
            part = frame.loc[mask].copy()
            matches.append(part)
            found.update(part["property_id"].astype(str))
        if found == ids:
            break
    if found != ids:
        raise ValueError("representative eligibility IDs are missing from EPC master")
    epc = pd.concat(matches, ignore_index=True)
    joined = selected.merge(
        epc,
        on="property_id",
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
        if not joined[f"{identity}_risk"].astype("string").equals(
            joined[f"{identity}_epc"].astype("string")
        ):
            raise ValueError(f"representative identity differs for {identity}")
    harmonise_epc_projection(epc)
    elapsed = time.perf_counter() - started
    return len(joined), float(elapsed), max(_current_peak_rss(), 1)


def _geometry_topology(geometry) -> tuple[int, int]:
    islands = 0
    links = 0
    for _, group in geometry.groupby("ladcd", sort=True):
        adjacency, group_islands = queen_adjacency(group.reset_index(drop=True))
        islands += len(group_islands)
        links += int(adjacency.sum() // 2)
    return islands, links


def _benchmark_cluster_bootstrap(context: pd.DataFrame) -> dict[str, float]:
    clusters = context[["msoa21cd", "ladcd"]].drop_duplicates()
    if clusters["msoa21cd"].duplicated().any():
        raise ValueError("preflight MSOA cluster crosses LAD")
    rows: list[dict[str, object]] = []
    for position, row in enumerate(clusters.sort_values(["ladcd", "msoa21cd"]).itertuples(index=False)):
        for group in (False, True):
            rows.append(
                {
                    "msoa21cd": row.msoa21cd,
                    "ladcd": row.ladcd,
                    "preflight_group": group,
                    "preflight_value": float((position % 17) / 17.0 + (0.1 if group else 0.0)),
                }
            )
    benchmark = pd.DataFrame(rows)
    timings: dict[str, float] = {}
    for draws in (200, 500, 1000):
        started = time.perf_counter()
        result = cluster_bootstrap_contrast(
            benchmark,
            value_col="preflight_value",
            group_col="preflight_group",
            cluster_col="msoa21cd",
            strata_col="ladcd",
            draws=draws,
            seed=20260804,
        )
        if result["model_status"] != "fit_descriptive_cluster_bootstrap":
            raise ValueError(f"preflight bootstrap benchmark failed at {draws} draws")
        timings[str(draws)] = float(time.perf_counter() - started)
    return timings


def _disk_anchor(path: Path) -> Path:
    candidate = Path(path)
    while not candidate.exists():
        if candidate.parent == candidate:
            raise ValueError("cannot resolve disk anchor")
        candidate = candidate.parent
    return candidate


def run_hidden_exposure_preflight(
    inputs,
    output_root: Path,
    *,
    geometry_file: Path | None = DEFAULT_GEOMETRY_FILE,
    representative_properties: int = 10_000,
) -> PreflightReport:
    output, existed = _trusted_output_without_create(
        output_root, inputs.trusted_repo_root
    )
    output_state_before = _output_tree_state(output)
    accepted = load_accepted_inputs(inputs)
    expectations = inputs.expectations

    support = assign_assessability(
        accepted.handoff[
            ["coverage_property_count", "core_risk_eligible_count"]
        ]
    )
    counts = support["hidden_exposure_assessability_status"].value_counts().to_dict()
    high = int(counts.get(HIGH_SUPPORT, 0))
    bounded = int(counts.get(BOUNDED_SUPPORT, 0))
    not_assessable = int(counts.get(NOT_ASSESSABLE, 0))
    classifiable = high + bounded
    expected_status = (
        int(expectations.high_support_lsoas),
        int(expectations.bounded_support_lsoas),
        int(expectations.not_assessable_lsoas),
        int(expectations.classifiable_lsoas),
    )
    if (high, bounded, not_assessable, classifiable) != expected_status:
        raise ValueError("support-only status counts differ from the locked contract")

    unique_counts, missing_counts, epc_target_counts = _scan_grouping_coverage(
        accepted.epc_master_path
    )
    representative_count, representative_seconds, peak_memory = _representative_join(
        accepted.eligibility_path,
        accepted.epc_master_path,
        int(representative_properties),
    )
    full_identity_count, full_identity_seconds, eligibility_target_counts = (
        _full_identity_scan(accepted.eligibility_path, accepted.epc_master_path)
    )
    eligibility_rows = pq.ParquetFile(accepted.eligibility_path).metadata.num_rows
    epc_rows = pq.ParquetFile(accepted.epc_master_path).metadata.num_rows
    if eligibility_rows != int(expectations.coverage_properties) or epc_rows != int(
        expectations.coverage_properties
    ):
        raise ValueError("coverage property metadata differs from the locked contract")
    if full_identity_count != int(expectations.coverage_properties):
        raise ValueError("full identity scan differs from the locked coverage denominator")

    geometry_status = "not_built_no_approved_geometry"
    source_receipt_count = len(accepted.receipts)
    geometry_count = 0
    geometry_islands = 0
    geometry_links = 0
    geometry_crs = "not_applicable"
    if geometry_file is not None:
        load_geometry_input_receipt(inputs.trusted_repo_root, geometry_file)
        source_receipt_count += 1
        mapping = accepted.lsoa_context[["lsoa21cd", "ladcd"]]
        geometry = load_approved_geometry(
            geometry_file,
            expected_sha256=GEOMETRY_SHA256,
            layer=GEOMETRY_LAYER,
            lsoa_to_lad=mapping,
            expected_crs=GEOMETRY_CRS,
        )
        geometry_count = len(geometry)
        geometry_islands, geometry_links = _geometry_topology(geometry)
        geometry_status = "approved_geometry_topology_validated_no_map_built"
        geometry_crs = str(geometry.crs)

    model_rows = classifiable
    model_clusters = int(accepted.lsoa_context["msoa21cd"].nunique())
    composition_columns = sum(
        count - 1 for count in {**epc_target_counts, **eligibility_target_counts}.values()
    )
    model_columns = 1 + 5 + composition_columns + 3 + 3 + 5 + 1
    model_folds = 5
    if model_clusters < model_folds:
        raise ValueError("model clusters are insufficient for registered folds")
    bootstrap_timings = _benchmark_cluster_bootstrap(accepted.lsoa_context)
    # Coverage-observed harmonised categories conservatively bound the later
    # core-only design matrix; categories absent from the core can reduce the
    # realised profile registry without weakening its completeness contract.
    profile_composition_variables = sum(
        count - 1 for count in epc_target_counts.values()
    ) + eligibility_target_counts["price_carrier"] - 1
    # Seven accounting quantities, three income-tail quantities, three numeric
    # stock summaries and five price-transmission quantities are non-compositional.
    profile_variable_upper_bound = 18 + profile_composition_variables
    profile_row_upper_bound = (
        2 * profile_variable_upper_bound * (int(expectations.lads) + 1)
    )
    profile_bootstrap_call_upper_bound = profile_row_upper_bound
    profile_bootstrap_seconds_upper_bound = float(
        bootstrap_timings["1000"] * profile_bootstrap_call_upper_bound
    )

    projected_final = max(
        64 * 1024 * 1024,
        int(expectations.lsoas) * 100_000
        + int(expectations.msoas) * 20_000
        + int(expectations.coverage_properties) * 20,
    )
    projected_required = int(projected_final * 2.5)
    free_disk = int(shutil.disk_usage(_disk_anchor(output)).free)
    if free_disk < projected_required:
        raise ValueError("free disk is below the conservative WP5 build requirement")

    output_state_after = _output_tree_state(output)
    if output_state_after != output_state_before:
        raise ValueError("preflight changed the output tree")
    return PreflightReport(
        hard_gate_passed=True,
        source_receipt_count=source_receipt_count,
        coverage_property_count=int(expectations.coverage_properties),
        core_property_count=int(expectations.core_properties),
        lsoa_count=int(expectations.lsoas),
        msoa_count=int(expectations.msoas),
        lad_count=int(expectations.lads),
        classifiable_lsoa_count=classifiable,
        high_support_lsoa_count=high,
        bounded_support_lsoa_count=bounded,
        not_assessable_lsoa_count=not_assessable,
        representative_property_count=representative_count,
        representative_scan_seconds=representative_seconds,
        full_identity_property_count=full_identity_count,
        full_identity_scan_seconds=full_identity_seconds,
        peak_working_set_bytes=peak_memory,
        source_schema_summary_json=json.dumps(
            _source_schema_summary(inputs.trusted_repo_root, accepted.receipts),
            sort_keys=True,
        ),
        grouping_unique_counts_json=json.dumps(unique_counts, sort_keys=True),
        grouping_missing_counts_json=json.dumps(missing_counts, sort_keys=True),
        model_matrix_row_count=model_rows,
        model_matrix_registered_column_count=model_columns,
        model_cluster_count=model_clusters,
        model_fold_count=model_folds,
        bootstrap_benchmark_seconds_json=json.dumps(bootstrap_timings, sort_keys=True),
        descriptive_profile_projected_variable_upper_bound=profile_variable_upper_bound,
        descriptive_profile_projected_row_upper_bound=profile_row_upper_bound,
        descriptive_profile_projected_bootstrap_call_upper_bound=profile_bootstrap_call_upper_bound,
        descriptive_profile_projected_bootstrap_seconds_upper_bound=profile_bootstrap_seconds_upper_bound,
        geometry_status=geometry_status,
        geometry_lsoa_count=geometry_count,
        geometry_island_count=geometry_islands,
        geometry_undirected_link_count=geometry_links,
        geometry_crs=geometry_crs,
        projected_final_output_bytes=projected_final,
        projected_required_disk_bytes=projected_required,
        free_disk_bytes=free_disk,
        output_root_existed_before=existed,
        output_root_existed_after=output.exists(),
    )
