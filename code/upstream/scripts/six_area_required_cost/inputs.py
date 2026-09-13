"""Fail-closed loading of the accepted EPC and price input contracts."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .config import (
    CANONICAL_EXPECTATIONS,
    CORE_SCENARIO_IDS,
    LEGACY_PATH_TOKENS,
    OIL_SCENARIO_IDS,
    REPO_ROOT,
    SAMPLE_FLAGS,
)
from .sap import load_method_registry
from .services import load_service_fuel_crosswalk


FOUNDATION_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAGS,
    "report_type",
    "effective_lodgement_date",
    "current_energy_efficiency",
    "total_floor_area",
    "heating_cost_current",
    "hot_water_cost_current",
    "lighting_cost_current",
    "hotwater_description",
    "main_fuel",
    "mains_gas_flag",
    "energy_tariff",
    "secondheat_description",
    "mechanical_ventilation",
    "solar_water_heating_flag",
    "photo_supply",
    "wind_turbine_count",
)
MEMBERSHIP_COLUMNS = ("property_id", "source_lad_code", *SAMPLE_FLAGS)
BRIDGE_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_FLAGS,
    "main_fuel",
    "canonical_price_carrier",
    "regulated_price_supported_flag",
    "ofgem_region",
    "gsp_group",
    "assignment_method",
    "boundary_ambiguity_flag",
    "dno_gsp_disagreement_flag",
    "price_region_required_flag",
)


@dataclass(frozen=True)
class InputReceipt:
    source_id: str
    relative_path: str
    byte_size: int
    sha256: str
    source_run_id: str


@dataclass(frozen=True)
class RequiredCostInputs:
    foundation_master: Path
    sample_membership: Path
    price_run_dir: Path
    method_registry: Path
    service_crosswalk: Path
    trusted_repo_root: Path = REPO_ROOT
    canonical: bool = True
    qa_expectations: object | None = None


@dataclass(frozen=True)
class AcceptedInputs:
    foundation: pd.DataFrame
    sample_membership: pd.DataFrame
    regional_prices: pd.DataFrame
    common_prices: pd.DataFrame
    property_price_bridge: pd.DataFrame
    main_fuel_crosswalk: pd.DataFrame
    scenario_registry: pd.DataFrame
    method_registry: pd.DataFrame
    service_crosswalk: pd.DataFrame
    receipts: Tuple[InputReceipt, ...]


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_legacy_required_cost_path(trusted_repo_root: Path, path: Path) -> None:
    """Reject any attempted canonical dependency on superseded outputs."""
    trusted = Path(trusted_repo_root).resolve(strict=False)
    candidate = Path(path).resolve(strict=False)
    try:
        relative = candidate.relative_to(trusted).as_posix().casefold()
    except ValueError as exc:
        raise ValueError(f"input is outside trusted repository: {path}") from exc
    if any(token.casefold() in relative for token in LEGACY_PATH_TOKENS):
        raise ValueError(f"legacy required-cost path is prohibited: {relative}")


def _trusted_root(path: Path) -> Path:
    root = Path(path)
    if not root.exists() or not root.is_dir() or root.is_symlink():
        raise ValueError("trusted repository root must be an existing non-symlink directory")
    return root.resolve(strict=True)


def _trusted_file(root: Path, path: Path) -> Path:
    reject_legacy_required_cost_path(root, path)
    candidate = Path(path)
    if not candidate.exists() or not candidate.is_file() or candidate.is_symlink():
        raise ValueError(f"input must be a regular non-symlink file: {path}")
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"input is outside trusted repository: {path}") from exc
    return resolved


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _receipt(root: Path, path: Path, source_id: str, run_id: str) -> InputReceipt:
    return InputReceipt(
        source_id=source_id,
        relative_path=path.relative_to(root).as_posix(),
        byte_size=path.stat().st_size,
        sha256=sha256_file(path),
        source_run_id=run_id,
    )


def _assert_columns(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _assert_same_property_contract(
    foundation: pd.DataFrame,
    membership: pd.DataFrame,
    bridge: pd.DataFrame,
) -> None:
    for name, frame in (
        ("foundation", foundation),
        ("sample membership", membership),
        ("price bridge", bridge),
    ):
        if frame["property_id"].isna().any() or not frame["property_id"].is_unique:
            raise ValueError(f"{name} property IDs must be complete and unique")
    def values_equal(left: pd.Series, right: pd.Series) -> bool:
        if len(left) != len(right):
            return False
        if pd.api.types.is_bool_dtype(left) and pd.api.types.is_bool_dtype(right):
            return np.array_equal(left.to_numpy(dtype=bool), right.to_numpy(dtype=bool))
        return np.array_equal(
            left.astype("string").fillna("<NA>").to_numpy(dtype=str),
            right.astype("string").fillna("<NA>").to_numpy(dtype=str),
        )

    expected = foundation["property_id"].sort_values().reset_index(drop=True)
    for name, frame in (("sample membership", membership), ("price bridge", bridge)):
        observed = frame["property_id"].sort_values().reset_index(drop=True)
        if not values_equal(observed, expected):
            raise ValueError(f"{name} property IDs differ from foundation")
    indexed_foundation = foundation.set_index("property_id").sort_index()
    for name, frame in (("sample membership", membership), ("price bridge", bridge)):
        indexed = frame.set_index("property_id").sort_index()
        for column in SAMPLE_FLAGS:
            if not values_equal(indexed[column], indexed_foundation[column]):
                raise ValueError(f"{name} differs for {column}")
        if not values_equal(
            indexed["source_lad_code"], indexed_foundation["source_lad_code"]
        ):
            raise ValueError(f"{name} differs for source_lad_code")
    indexed_bridge = bridge.set_index("property_id").sort_index()
    for column in ("ladcd", "ladnm", "lsoa21cd", "msoa21cd"):
        if not values_equal(indexed_bridge[column], indexed_foundation[column]):
            raise ValueError(f"price bridge differs for {column}")


def _verify_price_manifest(root: Path, price_run: Path, pointer: dict) -> tuple[dict, Path]:
    manifest_path = _trusted_file(root, price_run / "qa" / "run_manifest.json")
    expected_manifest_hash = str(pointer.get("run_manifest_sha256", ""))
    if sha256_file(manifest_path) != expected_manifest_hash:
        raise ValueError("price canonical pointer does not match price run manifest")
    manifest = _read_json(manifest_path)
    artifacts = manifest.get("artifact_hashes")
    if not isinstance(artifacts, dict):
        raise ValueError("price run manifest lacks artifact hashes")
    for relative, expected in artifacts.items():
        artifact = _trusted_file(root, price_run / str(relative))
        if sha256_file(artifact) != str(expected):
            raise ValueError(f"price run manifest hash mismatch: {relative}")
    return manifest, manifest_path


def load_accepted_inputs(inputs: RequiredCostInputs) -> AcceptedInputs:
    """Verify the accepted run identities, bytes, schemas, and property joins."""
    if not isinstance(inputs, RequiredCostInputs):
        raise TypeError("inputs must be RequiredCostInputs")
    root = _trusted_root(inputs.trusted_repo_root)
    foundation_master = _trusted_file(root, inputs.foundation_master)
    membership_path = _trusted_file(root, inputs.sample_membership)
    price_run = Path(inputs.price_run_dir).resolve(strict=True)
    if not price_run.is_dir() or price_run.is_symlink():
        raise ValueError("price run must be a regular directory")
    reject_legacy_required_cost_path(root, price_run)
    method_path = _trusted_file(root, inputs.method_registry)
    crosswalk_path = _trusted_file(root, inputs.service_crosswalk)

    foundation_run = foundation_master.parents[1]
    foundation_pointer = _read_json(
        _trusted_file(root, foundation_run.parent / "canonical_run.json")
    )
    price_pointer = _read_json(_trusted_file(root, price_run.parent / "canonical_run.json"))
    if inputs.canonical:
        if foundation_pointer.get("run_id") != "20260717_03":
            raise ValueError("foundation canonical pointer targets an unaccepted run")
        if price_pointer.get("run_id") != "20260729_05":
            raise ValueError("price canonical pointer targets an unaccepted run")
        if foundation_run.name != "run_20260717_03":
            raise ValueError("foundation input path is not the accepted run")
        if price_run.name != "run_20260729_05":
            raise ValueError("price input path is not the accepted run")
    if foundation_pointer.get("relative_path") != foundation_run.name:
        raise ValueError("foundation pointer and input run disagree")
    if price_pointer.get("relative_path") != price_run.name:
        raise ValueError("price pointer and input run disagree")

    foundation_manifest_path = _trusted_file(
        root, foundation_run / "manifest" / "run_manifest.json"
    )
    foundation_manifest = _read_json(foundation_manifest_path)
    if foundation_manifest.get("run_id") != foundation_pointer.get("run_id"):
        raise ValueError("foundation run manifest and pointer disagree")
    output_counts = foundation_manifest.get("output_row_counts", {})
    expected_property_rows = (
        int(inputs.qa_expectations.property_rows)
        if inputs.qa_expectations is not None
        else CANONICAL_EXPECTATIONS.property_rows
    )
    for relative in (
        "analytical/epc_property_master.parquet",
        "analytical/sample_membership.parquet",
    ):
        if int(output_counts.get(relative, -1)) != expected_property_rows:
            raise ValueError("foundation manifest does not contain accepted row counts")

    price_manifest, price_manifest_path = _verify_price_manifest(
        root, price_run, price_pointer
    )
    price_artifacts = {
        "regional_price_spine": price_run / "analytical" / "regional_price_spine.parquet",
        "six_lad_common_price_spine": price_run
        / "analytical"
        / "six_lad_common_price_spine.parquet",
        "property_price_region_bridge": price_run
        / "analytical"
        / "property_price_region_bridge.parquet",
        "main_fuel_crosswalk": price_run / "analytical" / "fuel_carrier_crosswalk.csv",
        "scenario_registry": price_run / "qa" / "scenario_registry.csv",
    }
    for path in price_artifacts.values():
        _trusted_file(root, path)

    foundation = pd.read_parquet(foundation_master, columns=list(FOUNDATION_COLUMNS))
    membership = pd.read_parquet(membership_path, columns=list(MEMBERSHIP_COLUMNS))
    regional = pd.read_parquet(price_artifacts["regional_price_spine"])
    common = pd.read_parquet(price_artifacts["six_lad_common_price_spine"])
    bridge = pd.read_parquet(
        price_artifacts["property_price_region_bridge"], columns=list(BRIDGE_COLUMNS)
    )
    main_crosswalk = pd.read_csv(price_artifacts["main_fuel_crosswalk"])
    scenario_registry = pd.read_csv(price_artifacts["scenario_registry"])
    method_registry = load_method_registry(method_path)
    observed_hotwater = set(
        foundation["hotwater_description"].dropna().astype(str).unique()
    )
    service_crosswalk = load_service_fuel_crosswalk(
        crosswalk_path,
        observed_descriptions=observed_hotwater if inputs.canonical else None,
    )
    mapped_hotwater = set(
        service_crosswalk["raw_hotwater_description"].astype(str)
    )
    if not observed_hotwater <= mapped_hotwater:
        raise ValueError("service crosswalk misses an observed hot-water description")

    _assert_columns(foundation, FOUNDATION_COLUMNS, "foundation")
    _assert_columns(membership, MEMBERSHIP_COLUMNS, "sample membership")
    _assert_columns(bridge, BRIDGE_COLUMNS, "price bridge")
    _assert_same_property_contract(foundation, membership, bridge)
    if set(scenario_registry["scenario_id"].astype(str)) != set(
        CORE_SCENARIO_IDS + OIL_SCENARIO_IDS
    ):
        raise ValueError("scenario registry labels differ from the accepted contract")
    if regional["parser_fallback_flag"].any() or regional["proxy_flag"].any():
        raise ValueError("regional prices contain non-final proxy or fallback rows")
    common_reference = common.loc[common["row_role"].eq("common_reference")]
    if len(common_reference) != 48:
        raise ValueError("common price table lacks the exact 48 aggregate rows")
    if common_reference["parser_fallback_flag"].any() or common_reference["proxy_flag"].any():
        raise ValueError("common prices contain non-final proxy or fallback rows")

    if inputs.canonical:
        if len(foundation) != CANONICAL_EXPECTATIONS.property_rows:
            raise ValueError("foundation property count differs from accepted contract")
        if foundation["ladcd"].nunique() != CANONICAL_EXPECTATIONS.lad_count:
            raise ValueError("foundation LAD count differs from accepted contract")
        if foundation["lsoa21cd"].nunique() != CANONICAL_EXPECTATIONS.lsoa_count:
            raise ValueError("foundation LSOA count differs from accepted contract")
        if foundation["msoa21cd"].nunique() != CANONICAL_EXPECTATIONS.msoa_count:
            raise ValueError("foundation MSOA count differs from accepted contract")
        for flag, expected in CANONICAL_EXPECTATIONS.sample_counts.items():
            if int(foundation[flag].sum()) != expected:
                raise ValueError(f"foundation {flag} count differs from accepted contract")

    receipts = [
        _receipt(root, foundation_master, "epc_property_master", str(foundation_pointer["run_id"])),
        _receipt(root, membership_path, "sample_membership", str(foundation_pointer["run_id"])),
        _receipt(root, foundation_manifest_path, "epc_run_manifest", str(foundation_pointer["run_id"])),
        _receipt(root, price_manifest_path, "price_run_manifest", str(price_pointer["run_id"])),
        _receipt(root, method_path, "required_cost_method_registry", "tracked_registry"),
        _receipt(root, crosswalk_path, "epc_hot_water_service_fuel_crosswalk", "tracked_registry"),
    ]
    for source_id, path in price_artifacts.items():
        receipts.append(_receipt(root, path, source_id, str(price_pointer["run_id"])))
    return AcceptedInputs(
        foundation=foundation,
        sample_membership=membership,
        regional_prices=regional,
        common_prices=common,
        property_price_bridge=bridge,
        main_fuel_crosswalk=main_crosswalk,
        scenario_registry=scenario_registry,
        method_registry=method_registry,
        service_crosswalk=service_crosswalk,
        receipts=tuple(sorted(receipts, key=lambda receipt: receipt.source_id)),
    )
