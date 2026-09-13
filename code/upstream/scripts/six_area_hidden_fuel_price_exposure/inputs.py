"""Fail-closed resolution of accepted WP4, WP1 and EPC inputs for WP5."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import (
    CANONICAL_EXPECTATIONS,
    CORE_RISK_COLUMNS,
    DEFAULT_EPC_RUN,
    DEFAULT_GEOMETRY_RECEIPT,
    DEFAULT_OFFICIAL_WORKBOOK,
    DEFAULT_WP1_RUN,
    DEFAULT_WP4_POINTER,
    DEFAULT_WP4_RUN,
    ELIGIBILITY_COLUMNS,
    EPC_PROJECTION_COLUMNS,
    FORBIDDEN_RANK_FIELDS,
    GEOMETRY_CRS,
    GEOMETRY_LAYER,
    GEOMETRY_RECEIPT_SHA256,
    GEOMETRY_SHA256,
    GEOMETRY_SOURCE_ID,
    LEGACY_PATH_TOKENS,
    PINNED_INPUT_HASHES,
    PINNED_WP4_RUN_NAME,
    REPO_ROOT,
    INCOME_SENSITIVITY_COLUMNS,
    METHOD_DIAGNOSTIC_COLUMNS,
    PAYMENT_SENSITIVITY_COLUMNS,
    PRICE_GEOGRAPHY_COLUMNS,
    SCENARIO_BURDEN_COLUMNS,
    WP1_LSOA_COLUMNS,
    WP4_HANDOFF_COLUMNS,
)


@dataclass(frozen=True)
class InputReceipt:
    source_id: str
    relative_path: str
    byte_size: int
    sha256: str
    source_run_id: str


@dataclass(frozen=True)
class HiddenExposureInputs:
    wp4_pointer: Path = DEFAULT_WP4_POINTER
    wp4_run_dir: Path = DEFAULT_WP4_RUN
    wp1_run_dir: Path = DEFAULT_WP1_RUN
    epc_run_dir: Path = DEFAULT_EPC_RUN
    official_workbook: Path = DEFAULT_OFFICIAL_WORKBOOK
    trusted_repo_root: Path = REPO_ROOT
    expected_hashes: Mapping[str, str] = field(
        default_factory=lambda: dict(PINNED_INPUT_HASHES)
    )
    expectations: object = CANONICAL_EXPECTATIONS
    canonical: bool = True


@dataclass(frozen=True)
class AcceptedHiddenExposureInputs:
    handoff: pd.DataFrame
    lsoa_context: pd.DataFrame
    eligibility_path: Path
    core_risk_path: Path
    scenario_burdens_path: Path
    income_sensitivity_path: Path
    payment_sensitivity_path: Path
    price_geography_path: Path
    method_diagnostics_path: Path
    epc_master_path: Path
    official_workbook_path: Path
    receipts: tuple[InputReceipt, ...]


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_legacy_path(trusted_repo_root: Path, path: Path) -> None:
    trusted = Path(trusted_repo_root).resolve(strict=False)
    candidate = Path(path).resolve(strict=False)
    try:
        relative = candidate.relative_to(trusted).as_posix().casefold()
    except ValueError as exc:
        raise ValueError(f"input is outside trusted repository: {path}") from exc
    if any(token.casefold() in relative for token in LEGACY_PATH_TOKENS):
        raise ValueError(f"legacy WP5 input path is prohibited: {relative}")


def _regular_file(path: Path) -> Path:
    candidate = Path(path)
    if not candidate.exists() or not candidate.is_file() or candidate.is_symlink():
        raise ValueError(f"input must be a regular non-symlink file: {path}")
    return candidate.resolve(strict=True)


def _trusted_root(path: Path) -> Path:
    candidate = Path(path)
    if not candidate.exists() or not candidate.is_dir() or candidate.is_symlink():
        raise ValueError("trusted repository root must be a regular directory")
    return candidate.resolve(strict=True)


def _trusted_file(root: Path, path: Path) -> Path:
    reject_legacy_path(root, path)
    resolved = _regular_file(path)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"input is outside trusted repository: {path}") from exc
    return resolved


def verify_file_hash(path: Path, expected_sha256: str) -> str:
    resolved = _regular_file(path)
    observed = sha256_file(resolved)
    if observed != str(expected_sha256).casefold():
        raise ValueError(
            f"hash mismatch for {resolved.name}: observed {observed}, expected {expected_sha256}"
        )
    return observed


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(_regular_file(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def resolve_canonical_wp4_run(
    pointer_path: Path, expected_run_name: str, expected_manifest_hash: str
) -> Path:
    pointer = _read_json(pointer_path)
    relative_path = str(pointer.get("relative_path", ""))
    if relative_path != expected_run_name or Path(relative_path).name != relative_path:
        raise ValueError("WP4 pointer does not resolve to the pinned run")
    expected_run_id = expected_run_name.removeprefix("run_")
    if str(pointer.get("run_id", "")) != expected_run_id:
        raise ValueError("WP4 pointer run ID differs from the pinned run")
    if str(pointer.get("run_manifest_sha256", "")) != expected_manifest_hash:
        raise ValueError("WP4 pointer manifest hash differs from the pinned hash")
    run = Path(pointer_path).parent / relative_path
    if not run.exists() or not run.is_dir() or run.is_symlink():
        raise ValueError("WP4 pointer target must be a regular directory")
    manifest = run / "qa" / "run_manifest.json"
    verify_file_hash(manifest, expected_manifest_hash)
    return run.resolve(strict=True)


def _forbidden_rank_columns(frame: pd.DataFrame) -> list[str]:
    forbidden = {value.casefold() for value in FORBIDDEN_RANK_FIELDS}
    return sorted(column for column in frame.columns if column.casefold() in forbidden)


def validate_lsoa_interface(
    handoff: pd.DataFrame, context: pd.DataFrame, *, expected_lsoas: int
) -> pd.DataFrame:
    for name, frame in (("WP4 handoff", handoff), ("WP1 context", context)):
        if "lsoa21cd" not in frame:
            raise ValueError(f"{name} lacks lsoa21cd")
        if frame["lsoa21cd"].isna().any() or not frame["lsoa21cd"].is_unique:
            raise ValueError(f"{name} LSOA keys must be complete and unique")
        violations = _forbidden_rank_columns(frame)
        if violations:
            raise ValueError(f"official fuel-poverty rank fields are prohibited: {violations}")
    if len(handoff) != int(expected_lsoas) or len(context) != int(expected_lsoas):
        raise ValueError("LSOA row count differs from contract")
    if set(handoff["lsoa21cd"].astype(str)) != set(context["lsoa21cd"].astype(str)):
        raise ValueError("WP1 and WP4 LSOA key sets differ")
    required_context = {
        "lsoa21cd",
        "ladcd",
        "ladnm",
        "msoa21cd",
        "fuel_poverty_households",
        "fuel_poverty_households_in_fuel_poverty",
        "official_fuel_poverty_rate",
    }
    missing = sorted(required_context - set(context.columns))
    if missing:
        raise ValueError(f"WP1 LSOA context is missing columns: {missing}")
    joined = handoff.merge(
        context,
        on="lsoa21cd",
        how="inner",
        suffixes=("_wp4", "_wp1"),
        validate="one_to_one",
    )
    for identity in ("ladcd", "ladnm"):
        left = joined[f"{identity}_wp4"].astype("string")
        right = joined[f"{identity}_wp1"].astype("string")
        if not left.equals(right):
            raise ValueError(f"WP1/WP4 LSOA {identity} differs")
    households = pd.to_numeric(joined["fuel_poverty_households"], errors="coerce")
    poor = pd.to_numeric(
        joined["fuel_poverty_households_in_fuel_poverty"], errors="coerce"
    )
    rate = pd.to_numeric(joined["official_fuel_poverty_rate"], errors="coerce")
    if households.isna().any() or poor.isna().any() or rate.isna().any():
        raise ValueError("official fuel-poverty counts and rate must be finite")
    if (~np.isfinite(households)).any() or (~np.isfinite(poor)).any() or (
        ~np.isfinite(rate)
    ).any():
        raise ValueError("official fuel-poverty counts and rate must be finite")
    if (households <= 0).any() or (poor < 0).any() or (poor > households).any():
        raise ValueError("official fuel-poverty counts are invalid")
    if not np.allclose(households, np.round(households), rtol=0.0, atol=1e-9):
        raise ValueError("official household counts must be integral-equivalent")
    if not np.allclose(poor, np.round(poor), rtol=0.0, atol=1e-9):
        raise ValueError("official fuel-poor counts must be integral-equivalent")
    if not np.allclose(rate, poor / households, rtol=0.0, atol=1e-10):
        raise ValueError("official fuel-poverty rate does not reconstruct from counts")
    return joined


def _assert_schema(path: Path, required: tuple[str, ...], source_id: str) -> None:
    observed = set(pq.ParquetFile(path).schema_arrow.names)
    missing = sorted(set(required) - observed)
    if missing:
        raise ValueError(f"{source_id} is missing required columns: {missing}")


def _receipt(
    root: Path,
    path: Path,
    source_id: str,
    expected_hash: str,
    source_run_id: str,
) -> InputReceipt:
    observed = verify_file_hash(path, expected_hash)
    return InputReceipt(
        source_id=source_id,
        relative_path=path.relative_to(root).as_posix(),
        byte_size=path.stat().st_size,
        sha256=observed,
        source_run_id=source_run_id,
    )


def load_geometry_input_receipt(
    trusted_repo_root: Path,
    geometry_file: Path,
    geometry_receipt: Path | None = None,
) -> InputReceipt:
    """Validate the approved boundary bytes and their curated provenance receipt."""
    root = _trusted_root(trusted_repo_root)
    source = _trusted_file(root, geometry_file)
    receipt_path = (
        Path(geometry_receipt)
        if geometry_receipt is not None
        else root / DEFAULT_GEOMETRY_RECEIPT.relative_to(REPO_ROOT)
    )
    receipt_path = _trusted_file(root, receipt_path)
    verify_file_hash(receipt_path, GEOMETRY_RECEIPT_SHA256)
    payload = _read_json(receipt_path)
    relative_path = source.relative_to(root).as_posix()
    expected = {
        "file_sha256": GEOMETRY_SHA256,
        "file_bytes": int(source.stat().st_size),
        "layer_name": GEOMETRY_LAYER,
        "source_crs": GEOMETRY_CRS,
        "local_relative_path": relative_path,
    }
    mismatches = {
        key: (payload.get(key), value)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise ValueError(f"geometry source receipt differs from contract: {mismatches}")
    observed_hash = verify_file_hash(source, GEOMETRY_SHA256)
    return InputReceipt(
        source_id=GEOMETRY_SOURCE_ID,
        relative_path=relative_path,
        byte_size=int(source.stat().st_size),
        sha256=observed_hash,
        source_run_id="2021_BGC_V5",
    )


def load_accepted_inputs(inputs: HiddenExposureInputs) -> AcceptedHiddenExposureInputs:
    root = _trusted_root(inputs.trusted_repo_root)
    configured_wp4 = Path(inputs.wp4_run_dir).resolve(strict=True)
    if not configured_wp4.is_dir() or configured_wp4.is_symlink():
        raise ValueError("configured WP4 run must be a regular directory")
    configured_wp4.relative_to(root)
    reject_legacy_path(root, configured_wp4)
    if inputs.canonical:
        pointer = _trusted_file(root, inputs.wp4_pointer)
        resolved_wp4 = resolve_canonical_wp4_run(
            pointer,
            PINNED_WP4_RUN_NAME,
            inputs.expected_hashes["wp4_run_manifest"],
        )
        if configured_wp4 != resolved_wp4:
            raise ValueError("configured WP4 run differs from canonical pointer")
    else:
        if configured_wp4.name != PINNED_WP4_RUN_NAME:
            raise ValueError("configured noncanonical WP4 run differs from the pinned run")
        verify_file_hash(
            configured_wp4 / "qa" / "run_manifest.json",
            inputs.expected_hashes["wp4_run_manifest"],
        )
        resolved_wp4 = configured_wp4
    wp1 = Path(inputs.wp1_run_dir).resolve(strict=True)
    epc = Path(inputs.epc_run_dir).resolve(strict=True)
    for run in (wp1, epc):
        if not run.is_dir() or run.is_symlink():
            raise ValueError("accepted input run must be a regular directory")
        run.relative_to(root)
        reject_legacy_path(root, run)

    paths = {
        "wp4_run_manifest": resolved_wp4 / "qa" / "run_manifest.json",
        "wp4_lsoa_handoff": resolved_wp4 / "analytical" / "lsoa_core_risk_handoff.parquet",
        "wp4_eligibility": resolved_wp4 / "analytical" / "property_risk_eligibility.parquet",
        "wp4_core_risk": resolved_wp4 / "analytical" / "property_core_risk_metrics.parquet",
        "wp4_scenario_burdens": resolved_wp4 / "analytical" / "property_core_scenario_burdens.parquet",
        "wp4_income_sensitivity": resolved_wp4 / "analytical" / "property_income_sensitivity_metrics.parquet",
        "wp4_payment_sensitivity": resolved_wp4 / "analytical" / "property_payment_path_sensitivity_metrics.parquet",
        "wp4_price_geography": resolved_wp4 / "analytical" / "property_price_geography_comparison.parquet",
        "wp4_method_diagnostics": resolved_wp4 / "analytical" / "method_risk_diagnostics.parquet",
        "wp1_run_manifest": wp1 / "manifest" / "run_manifest.json",
        "wp1_lsoa_context": wp1 / "analytical" / "lsoa_income_context.parquet",
        "official_fuel_poverty_workbook": Path(inputs.official_workbook),
        "epc_run_manifest": epc / "manifest" / "run_manifest.json",
        "epc_property_master": epc / "analytical" / "epc_property_master.parquet",
    }
    paths = {key: _trusted_file(root, value) for key, value in paths.items()}
    wp4_run_id = resolved_wp4.name.removeprefix("run_")
    wp1_run_id = wp1.name.removeprefix("run_")
    epc_run_id = epc.name.removeprefix("run_")
    receipts = tuple(
        _receipt(
            root,
            path,
            key,
            inputs.expected_hashes[key],
            (
                wp4_run_id
                if key.startswith("wp4")
                else wp1_run_id
                if key.startswith("wp1") or key == "official_fuel_poverty_workbook"
                else epc_run_id
            ),
        )
        for key, path in paths.items()
    )

    _assert_schema(paths["wp4_lsoa_handoff"], WP4_HANDOFF_COLUMNS, "WP4 handoff")
    _assert_schema(paths["wp1_lsoa_context"], WP1_LSOA_COLUMNS, "WP1 LSOA context")
    _assert_schema(paths["wp4_eligibility"], ELIGIBILITY_COLUMNS, "WP4 eligibility")
    _assert_schema(paths["wp4_core_risk"], CORE_RISK_COLUMNS, "WP4 core risk")
    _assert_schema(
        paths["wp4_scenario_burdens"], SCENARIO_BURDEN_COLUMNS, "WP4 scenario burdens"
    )
    _assert_schema(
        paths["wp4_income_sensitivity"],
        INCOME_SENSITIVITY_COLUMNS,
        "WP4 income sensitivity",
    )
    _assert_schema(
        paths["wp4_payment_sensitivity"],
        PAYMENT_SENSITIVITY_COLUMNS,
        "WP4 payment sensitivity",
    )
    _assert_schema(
        paths["wp4_price_geography"],
        PRICE_GEOGRAPHY_COLUMNS,
        "WP4 price-geography comparison",
    )
    _assert_schema(
        paths["wp4_method_diagnostics"],
        METHOD_DIAGNOSTIC_COLUMNS,
        "WP4 method diagnostics",
    )
    _assert_schema(paths["epc_property_master"], EPC_PROJECTION_COLUMNS, "EPC master")

    handoff = pd.read_parquet(paths["wp4_lsoa_handoff"], columns=list(WP4_HANDOFF_COLUMNS))
    context = pd.read_parquet(paths["wp1_lsoa_context"], columns=list(WP1_LSOA_COLUMNS))
    validate_lsoa_interface(handoff, context, expected_lsoas=inputs.expectations.lsoas)
    if handoff["ladcd"].nunique() != int(inputs.expectations.lads):
        raise ValueError("LAD count differs from contract")
    if context["msoa21cd"].nunique() != int(inputs.expectations.msoas):
        raise ValueError("MSOA count differs from contract")

    metadata_expectations = {
        "wp4_eligibility": int(inputs.expectations.coverage_properties),
        "wp4_core_risk": int(inputs.expectations.core_properties) * 2,
        "wp4_scenario_burdens": int(inputs.expectations.core_properties) * 8,
        "wp4_income_sensitivity": int(inputs.expectations.core_properties) * 2,
        "wp4_payment_sensitivity": int(inputs.expectations.core_properties) * 2,
        "wp4_price_geography": int(inputs.expectations.core_properties),
        "epc_property_master": int(inputs.expectations.coverage_properties),
    }
    for source_id, expected_rows in metadata_expectations.items():
        observed_rows = pq.ParquetFile(paths[source_id]).metadata.num_rows
        if observed_rows != expected_rows:
            raise ValueError(
                f"{source_id} row count differs: {observed_rows} != {expected_rows}"
            )

    return AcceptedHiddenExposureInputs(
        handoff=handoff,
        lsoa_context=context,
        eligibility_path=paths["wp4_eligibility"],
        core_risk_path=paths["wp4_core_risk"],
        scenario_burdens_path=paths["wp4_scenario_burdens"],
        income_sensitivity_path=paths["wp4_income_sensitivity"],
        payment_sensitivity_path=paths["wp4_payment_sensitivity"],
        price_geography_path=paths["wp4_price_geography"],
        method_diagnostics_path=paths["wp4_method_diagnostics"],
        epc_master_path=paths["epc_property_master"],
        official_workbook_path=paths["official_fuel_poverty_workbook"],
        receipts=receipts,
    )
