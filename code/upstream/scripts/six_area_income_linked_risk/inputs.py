"""Fail-closed loading of the accepted WP1 and WP3 consumer contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import Mapping, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import (
    CANONICAL_EXPECTATIONS,
    CORE_SCENARIO_IDS,
    DEFAULT_ELIGIBILITY_REASON_REGISTRY,
    DEFAULT_INCOME_ANCHOR_REGISTRY,
    DEFAULT_INCOME_RUN,
    DEFAULT_METRIC_REGISTRY,
    DEFAULT_REQUIRED_COST_RUN,
    DEFAULT_SCENARIO_MIXTURE_REGISTRY,
    FORBIDDEN_INPUT_TOKENS,
    INCOME_ANCHOR_REGISTRY_COLUMNS,
    LEGACY_PATH_TOKENS,
    METHOD_CLASSES,
    METRIC_REGISTRY_COLUMNS,
    OIL_SCENARIO_IDS,
    PINNED_INPUT_HASHES,
    REGISTRY_CONTRACTS,
    REPO_ROOT,
    SAMPLE_FLAGS,
    SCENARIO_MIXTURE_REGISTRY_COLUMNS,
    ELIGIBILITY_REASON_REGISTRY_COLUMNS,
    STRUCTURAL_COST_BASIS,
    WP1_LSOA_COLUMNS,
    WP1_PROPERTY_COLUMNS,
    WP3_BASELINE_COLUMNS,
    WP3_FACT_COLUMNS,
)


@dataclass(frozen=True)
class InputReceipt:
    source_id: str
    relative_path: str
    byte_size: int
    sha256: str
    source_run_id: str


@dataclass(frozen=True)
class RiskInputs:
    income_run_dir: Path = DEFAULT_INCOME_RUN
    required_cost_run_dir: Path = DEFAULT_REQUIRED_COST_RUN
    metric_registry: Path = DEFAULT_METRIC_REGISTRY
    scenario_mixture_registry: Path = DEFAULT_SCENARIO_MIXTURE_REGISTRY
    income_anchor_registry: Path = DEFAULT_INCOME_ANCHOR_REGISTRY
    eligibility_reason_registry: Path = DEFAULT_ELIGIBILITY_REASON_REGISTRY
    trusted_repo_root: Path = REPO_ROOT
    canonical: bool = True
    expected_hashes: Mapping[str, str] = field(
        default_factory=lambda: dict(PINNED_INPUT_HASHES)
    )
    qa_expectations: object | None = None


@dataclass(frozen=True)
class AcceptedRiskInputs:
    property_bridge: pd.DataFrame
    lsoa_income: pd.DataFrame
    baseline: pd.DataFrame
    partial_fact_ids: frozenset[str]
    core_fact_path: Path
    oil_fact_path: Path
    partial_fact_path: Path
    service_weights_path: Path
    metric_registry: pd.DataFrame
    scenario_mixture_registry: pd.DataFrame
    income_anchor_registry: pd.DataFrame
    eligibility_reason_registry: pd.DataFrame
    upstream_scenario_registry: pd.DataFrame
    upstream_method_registry: pd.DataFrame
    receipts: Tuple[InputReceipt, ...]


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_legacy_risk_path(trusted_repo_root: Path, path: Path) -> None:
    trusted = Path(trusted_repo_root).resolve(strict=False)
    candidate = Path(path).resolve(strict=False)
    try:
        relative = candidate.relative_to(trusted).as_posix().casefold()
    except ValueError as exc:
        raise ValueError(f"input is outside trusted repository: {path}") from exc
    if any(token.casefold() in relative for token in LEGACY_PATH_TOKENS):
        raise ValueError(f"legacy risk input path is prohibited: {relative}")


def _trusted_root(path: Path) -> Path:
    root = Path(path)
    if not root.exists() or not root.is_dir() or root.is_symlink():
        raise ValueError("trusted repository root must be an existing non-symlink directory")
    return root.resolve(strict=True)


def _trusted_file(root: Path, path: Path) -> Path:
    reject_legacy_risk_path(root, path)
    candidate = Path(path)
    if not candidate.exists() or not candidate.is_file() or candidate.is_symlink():
        raise ValueError(f"input must be a regular non-symlink file: {path}")
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"input is outside trusted repository: {path}") from exc
    return resolved


def _trusted_run(root: Path, path: Path) -> Path:
    reject_legacy_risk_path(root, path)
    candidate = Path(path)
    if not candidate.exists() or not candidate.is_dir() or candidate.is_symlink():
        raise ValueError(f"input run must be a regular non-symlink directory: {path}")
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"input run is outside trusted repository: {path}") from exc
    return resolved


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _verify_hash(path: Path, expected: str, source_id: str) -> str:
    observed = sha256_file(path)
    if observed != str(expected):
        raise ValueError(
            f"hash mismatch for {source_id}: observed {observed}, expected {expected}"
        )
    return observed


def _receipt(
    root: Path, path: Path, source_id: str, run_id: str, expected_hash: str | None = None
) -> InputReceipt:
    observed = (
        _verify_hash(path, expected_hash, source_id)
        if expected_hash is not None
        else sha256_file(path)
    )
    return InputReceipt(
        source_id=source_id,
        relative_path=path.relative_to(root).as_posix(),
        byte_size=path.stat().st_size,
        sha256=observed,
        source_run_id=run_id,
    )


def _assert_required_columns(path: Path, required: tuple[str, ...], name: str) -> None:
    observed = tuple(pq.ParquetFile(path).schema_arrow.names)
    missing = sorted(set(required) - set(observed))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _values_equal(left: pd.Series, right: pd.Series) -> bool:
    if len(left) != len(right):
        return False
    if pd.api.types.is_bool_dtype(left) and pd.api.types.is_bool_dtype(right):
        return np.array_equal(left.to_numpy(dtype=bool), right.to_numpy(dtype=bool))
    return np.array_equal(
        left.astype("string").fillna("<NA>").to_numpy(dtype=str),
        right.astype("string").fillna("<NA>").to_numpy(dtype=str),
    )


def _assert_identity_contract(bridge: pd.DataFrame, baseline: pd.DataFrame) -> None:
    for name, frame in (("WP1 bridge", bridge), ("WP3 baseline", baseline)):
        if frame["property_id"].isna().any() or not frame["property_id"].is_unique:
            raise ValueError(f"{name} property IDs must be complete and unique")
    left = bridge.set_index("property_id").sort_index()
    right = baseline.set_index("property_id").sort_index()
    if not _values_equal(left.index.to_series(), right.index.to_series()):
        raise ValueError("WP1 and WP3 property IDs differ")
    for column in ("source_lad_code", "ladcd", "ladnm", "lsoa21cd", "msoa21cd", *SAMPLE_FLAGS):
        if not _values_equal(left[column], right[column]):
            raise ValueError(f"WP1/WP3 identity differs for {column}")


def _load_registry(path: Path, columns: tuple[str, ...], key: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if tuple(frame.columns) != columns:
        raise ValueError(f"registry schema differs for {path.name}")
    if frame[key].isna().any() or not frame[key].is_unique:
        raise ValueError(f"registry key must be complete and unique: {path.name}")
    if set(frame["review_status"].astype(str)) != {"reviewed"}:
        raise ValueError(f"every registry row must be reviewed: {path.name}")
    return frame


def _expectations(inputs: RiskInputs):
    return inputs.qa_expectations or CANONICAL_EXPECTATIONS


def _validate_counts(
    inputs: RiskInputs,
    bridge: pd.DataFrame,
    lsoa: pd.DataFrame,
    baseline: pd.DataFrame,
    core_path: Path,
    oil_path: Path,
    partial_ids: frozenset[str],
) -> None:
    expected = _expectations(inputs)
    if len(bridge) != int(expected.coverage_properties) or len(baseline) != int(
        expected.coverage_properties
    ):
        raise ValueError("coverage property count differs from contract")
    if bridge["ladcd"].nunique() != int(expected.lad_count):
        raise ValueError("LAD count differs from contract")
    if bridge["lsoa21cd"].nunique() != int(expected.lsoa_count):
        raise ValueError("LSOA count differs from contract")
    if bridge["msoa21cd"].nunique() != int(expected.msoa_count):
        raise ValueError("MSOA count differs from contract")
    if len(lsoa) != int(expected.lsoa_count):
        raise ValueError("income LSOA row count differs from contract")
    for flag, count in expected.sample_counts.items():
        if int(bridge[flag].sum()) != int(count):
            raise ValueError(f"{flag} count differs from contract")
    if int(baseline["core_scenario_eligible"].sum()) != int(expected.core_properties):
        raise ValueError("core eligible count differs from contract")
    if int(baseline["oil_scenario_eligible"].sum()) != int(expected.oil_properties):
        raise ValueError("oil eligible count differs from contract")
    partial_total = int(baseline["partial_exposure_only"].sum())
    if partial_total != int(expected.partial_fact_properties) + int(
        expected.unsupported_no_fact_properties
    ):
        raise ValueError("partial/unsupported count differs from contract")
    if len(partial_ids) != int(expected.partial_fact_properties):
        raise ValueError("partial fact property count differs from contract")
    core_rows = pq.ParquetFile(core_path).metadata.num_rows
    oil_rows = pq.ParquetFile(oil_path).metadata.num_rows
    if core_rows != int(expected.core_properties) * 48:
        raise ValueError("core fact row count differs from 48-row contract")
    if oil_rows != int(expected.oil_properties) * 2:
        raise ValueError("oil fact row count differs from two-row contract")


def load_accepted_inputs(inputs: RiskInputs) -> AcceptedRiskInputs:
    """Verify accepted identities, bytes, schemas, and denominator contracts."""
    if not isinstance(inputs, RiskInputs):
        raise TypeError("inputs must be RiskInputs")
    root = _trusted_root(inputs.trusted_repo_root)
    income_run = _trusted_run(root, inputs.income_run_dir)
    cost_run = _trusted_run(root, inputs.required_cost_run_dir)
    hashes = dict(inputs.expected_hashes)
    if set(hashes) != set(PINNED_INPUT_HASHES):
        raise ValueError("expected input hash keys differ from the locked contract")

    income_pointer_path = income_run.parent / "canonical_run.json"
    cost_pointer_path = _trusted_file(root, cost_run.parent / "canonical_run.json")
    if inputs.canonical:
        income_pointer_path = _trusted_file(root, income_pointer_path)
        income_pointer = _read_json(income_pointer_path)
    else:
        income_pointer = {
            "relative_path": income_run.name,
            "run_id": income_run.name.removeprefix("run_"),
        }
    cost_pointer = _read_json(cost_pointer_path)
    if income_pointer.get("relative_path") != income_run.name:
        raise ValueError("income pointer and input run disagree")
    if cost_pointer.get("relative_path") != cost_run.name:
        raise ValueError("required-cost pointer and input run disagree")
    if inputs.canonical:
        if income_run.name != "run_20260904_02" or income_pointer.get("run_id") != "20260904_02":
            raise ValueError("income canonical pointer targets an unaccepted run")
        if cost_run.name != "run_20260803_02" or cost_pointer.get("run_id") != "20260803_02":
            raise ValueError("required-cost canonical pointer targets an unaccepted run")

    paths = {
        "wp1_run_manifest": _trusted_file(root, income_run / "manifest" / "run_manifest.json"),
        "wp1_property_bridge": _trusted_file(
            root, income_run / "analytical" / "property_income_context_bridge.parquet"
        ),
        "wp1_lsoa_context": _trusted_file(
            root, income_run / "analytical" / "lsoa_income_context.parquet"
        ),
        "wp3_run_manifest": _trusted_file(root, cost_run / "qa" / "run_manifest.json"),
        "wp3_baseline": _trusted_file(
            root, cost_run / "analytical" / "property_required_cost_baseline.parquet"
        ),
        "wp3_service_weights": _trusted_file(
            root, cost_run / "analytical" / "property_service_fuel_weights.parquet"
        ),
        "wp3_core_facts": _trusted_file(
            root, cost_run / "analytical" / "property_core_scenario_costs.parquet"
        ),
        "wp3_oil_facts": _trusted_file(
            root, cost_run / "analytical" / "property_oil_scenario_costs.parquet"
        ),
        "wp3_partial_facts": _trusted_file(
            root, cost_run / "analytical" / "property_partial_supported_service_costs.parquet"
        ),
    }
    for source_id, path in paths.items():
        _verify_hash(path, hashes[source_id], source_id)

    income_manifest = _read_json(paths["wp1_run_manifest"])
    income_artifacts = income_manifest.get("output_sha256", {})
    for relative, source_id in (
        ("analytical/property_income_context_bridge.parquet", "wp1_property_bridge"),
        ("analytical/lsoa_income_context.parquet", "wp1_lsoa_context"),
    ):
        if str(income_artifacts.get(relative, "")) != hashes[source_id]:
            raise ValueError(f"WP1 manifest hash mismatch: {relative}")
    cost_manifest = _read_json(paths["wp3_run_manifest"])
    cost_artifacts = cost_manifest.get("artifact_hashes", {})
    for relative, source_id in (
        ("analytical/property_required_cost_baseline.parquet", "wp3_baseline"),
        ("analytical/property_service_fuel_weights.parquet", "wp3_service_weights"),
        ("analytical/property_core_scenario_costs.parquet", "wp3_core_facts"),
        ("analytical/property_oil_scenario_costs.parquet", "wp3_oil_facts"),
        ("analytical/property_partial_supported_service_costs.parquet", "wp3_partial_facts"),
    ):
        if str(cost_artifacts.get(relative, "")) != hashes[source_id]:
            raise ValueError(f"WP3 manifest hash mismatch: {relative}")
    if str(cost_pointer.get("run_manifest_sha256", hashes["wp3_run_manifest"])) != hashes[
        "wp3_run_manifest"
    ]:
        raise ValueError("WP3 pointer and manifest hash disagree")

    _assert_required_columns(paths["wp1_property_bridge"], WP1_PROPERTY_COLUMNS, "WP1 bridge")
    _assert_required_columns(paths["wp1_lsoa_context"], WP1_LSOA_COLUMNS, "WP1 LSOA context")
    _assert_required_columns(paths["wp3_baseline"], WP3_BASELINE_COLUMNS, "WP3 baseline")
    _assert_required_columns(paths["wp3_core_facts"], WP3_FACT_COLUMNS, "WP3 core facts")
    _assert_required_columns(paths["wp3_oil_facts"], WP3_FACT_COLUMNS, "WP3 oil facts")

    bridge = pd.read_parquet(paths["wp1_property_bridge"], columns=list(WP1_PROPERTY_COLUMNS))
    lsoa = pd.read_parquet(paths["wp1_lsoa_context"], columns=list(WP1_LSOA_COLUMNS))
    baseline = pd.read_parquet(paths["wp3_baseline"], columns=list(WP3_BASELINE_COLUMNS))
    if any(
        token.casefold() in column.casefold()
        for column in lsoa.columns
        for token in FORBIDDEN_INPUT_TOKENS
    ):
        raise ValueError("official fuel-poverty field entered the projected income frame")
    if lsoa["lsoa21cd"].isna().any() or not lsoa["lsoa21cd"].is_unique:
        raise ValueError("income LSOA keys must be complete and unique")
    _assert_identity_contract(bridge, baseline)
    if set(baseline["structural_cost_basis"].dropna().astype(str)) != {STRUCTURAL_COST_BASIS}:
        raise ValueError("WP3 structural cost basis differs from the accepted contract")

    partial_values = pq.read_table(
        paths["wp3_partial_facts"], columns=["property_id"]
    ).column("property_id").to_pylist()
    partial_ids = frozenset(str(value) for value in partial_values)
    partial_baseline_ids = set(
        baseline.loc[baseline["partial_exposure_only"], "property_id"].astype(str)
    )
    if not partial_ids <= partial_baseline_ids:
        raise ValueError("partial facts contain IDs outside the partial-only baseline set")
    core_ids = set(baseline.loc[baseline["core_scenario_eligible"], "property_id"].astype(str))
    oil_ids = set(baseline.loc[baseline["oil_scenario_eligible"], "property_id"].astype(str))
    if core_ids & oil_ids or core_ids & partial_baseline_ids or oil_ids & partial_baseline_ids:
        raise ValueError("WP3 eligibility partitions overlap")
    _validate_counts(inputs, bridge, lsoa, baseline, paths["wp3_core_facts"], paths["wp3_oil_facts"], partial_ids)

    registry_paths = (
        _trusted_file(root, inputs.metric_registry),
        _trusted_file(root, inputs.scenario_mixture_registry),
        _trusted_file(root, inputs.income_anchor_registry),
        _trusted_file(root, inputs.eligibility_reason_registry),
    )
    registry_specs = (
        (METRIC_REGISTRY_COLUMNS, "metric_id"),
        (SCENARIO_MIXTURE_REGISTRY_COLUMNS, "scenario_id"),
        (INCOME_ANCHOR_REGISTRY_COLUMNS, "income_anchor"),
        (ELIGIBILITY_REASON_REGISTRY_COLUMNS, "reason_code"),
    )
    registries = tuple(
        _load_registry(path, columns, key)
        for path, (columns, key) in zip(registry_paths, registry_specs)
    )
    upstream_scenario_path = _trusted_file(
        root, cost_run / "qa" / "scenario_applicability_registry.csv"
    )
    upstream_method_path = _trusted_file(root, cost_run / "qa" / "method_version_registry.csv")
    upstream_scenario = pd.read_csv(upstream_scenario_path)
    upstream_method = pd.read_csv(upstream_method_path)
    if set(upstream_scenario["scenario_id"].astype(str)) != set(
        CORE_SCENARIO_IDS + OIL_SCENARIO_IDS
    ):
        raise ValueError("upstream scenario registry differs from the accepted contract")
    if inputs.canonical and set(upstream_method["method_class"].astype(str)) != set(METHOD_CLASSES):
        raise ValueError("upstream method registry differs from the accepted contract")

    receipts = [
        _receipt(root, paths[source_id], source_id, income_pointer.get("run_id", "") if source_id.startswith("wp1") else cost_pointer.get("run_id", ""), hashes[source_id])
        for source_id in paths
    ]
    for path, source_id in zip(
        registry_paths,
        ("metric_registry", "scenario_mixture_registry", "income_anchor_registry", "eligibility_reason_registry"),
    ):
        receipts.append(_receipt(root, path, source_id, "tracked_registry"))

    return AcceptedRiskInputs(
        property_bridge=bridge,
        lsoa_income=lsoa,
        baseline=baseline,
        partial_fact_ids=partial_ids,
        core_fact_path=paths["wp3_core_facts"],
        oil_fact_path=paths["wp3_oil_facts"],
        partial_fact_path=paths["wp3_partial_facts"],
        service_weights_path=paths["wp3_service_weights"],
        metric_registry=registries[0],
        scenario_mixture_registry=registries[1],
        income_anchor_registry=registries[2],
        eligibility_reason_registry=registries[3],
        upstream_scenario_registry=upstream_scenario,
        upstream_method_registry=upstream_method,
        receipts=tuple(sorted(receipts, key=lambda receipt: receipt.source_id)),
    )


def default_risk_inputs() -> RiskInputs:
    return RiskInputs()
