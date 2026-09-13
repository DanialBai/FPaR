"""Deterministic aggregate-only artifact writers for WP5."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Mapping

import pandas as pd

from .config import (
    AGGREGATE_ARTIFACTS,
    DESIGN_SHA256,
    FORBIDDEN_PUBLIC_COLUMN_TOKENS,
    FORBIDDEN_RANK_FIELDS,
    PACKAGE_VERSION,
    PARQUET_ROW_GROUP_SIZE,
    PLAN_SHA256,
)


PAIR_ARTIFACTS = (
    "lsoa_hidden_exposure_core",
    "msoa_hidden_exposure_sensitivity",
    "lsoa_mechanism_profile",
    "lsoa_housing_composition",
    "lsoa_support_composition_diagnostics",
    "lad_hidden_exposure_summary",
    "archetype_hidden_exposure_summary",
)
CSV_ONLY_ARTIFACTS = (
    "mechanism_association_results",
    "classification_sensitivity_summary",
    "spatial_autocorrelation_summary",
)

OFFICIAL_DICTIONARY_CAUTION = (
    "Modelled 2024 LILEE LSOA estimates support broad-pattern comparison only; "
    "they must not be used as an exact LSOA ranking."
)
COST_DICTIONARY_INTERPRETATION = (
    "Method-specific structural required-energy cost or burden; not an observed bill."
)


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalised(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def assert_public_schema(frame: pd.DataFrame, artifact_name: str) -> None:
    violations: list[str] = []
    forbidden_ranks = {_normalised(value) for value in FORBIDDEN_RANK_FIELDS}
    for column in frame.columns:
        normalised = _normalised(column)
        if normalised == "propertyid" or normalised in forbidden_ranks:
            violations.append(str(column))
            continue
        if any(_normalised(token) in normalised for token in FORBIDDEN_PUBLIC_COLUMN_TOKENS):
            violations.append(str(column))
    if violations:
        raise ValueError(
            f"forbidden public columns in {artifact_name}: {sorted(violations)}"
        )


def build_data_dictionary(
    frames: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Create complete column-level metadata for the aggregate candidate tree."""
    if set(frames) != set(AGGREGATE_ARTIFACTS):
        raise ValueError("data dictionary requires the exact artifact mapping")
    rows: list[dict[str, object]] = []
    for artifact_name in sorted(frames):
        frame = frames[artifact_name]
        assert_public_schema(frame, artifact_name)
        for column in frame.columns:
            normalised = str(column).casefold()
            official = "official_fuel_poverty" in normalised or "official_fp" in normalised
            cost = any(
                token in normalised
                for token in ("burden", "fpar", "agar", "cost", "uplift")
            )
            rows.append(
                {
                    "artifact_name": artifact_name,
                    "column_name": str(column),
                    "pandas_dtype": str(frame[column].dtype),
                    "definition": (
                        "Published aggregate field; interpretation follows the "
                        "reviewed WP5 design and construct registries."
                    ),
                    "unit_or_encoding": (
                        "boolean"
                        if str(frame[column].dtype) in {"bool", "boolean"}
                        else "see_column_name_and_design"
                    ),
                    "population_scope": "aggregate_only_no_property_record",
                    "official_statistics_caution": (
                        OFFICIAL_DICTIONARY_CAUTION if official else pd.NA
                    ),
                    "cost_interpretation": (
                        COST_DICTIONARY_INTERPRETATION if cost else pd.NA
                    ),
                }
            )
    dictionary = pd.DataFrame(rows).sort_values(
        ["artifact_name", "column_name"], kind="mergesort"
    ).reset_index(drop=True)
    expected = {
        (artifact, str(column))
        for artifact, frame in frames.items()
        for column in frame.columns
    }
    observed = set(
        zip(
            dictionary["artifact_name"],
            dictionary["column_name"],
        )
    )
    if observed != expected or dictionary.duplicated(
        ["artifact_name", "column_name"]
    ).any():
        raise ValueError("data dictionary does not cover every public column exactly once")
    return dictionary


def build_source_manifest(receipts) -> pd.DataFrame:
    """Normalise the complete immutable-input receipt set for publication."""
    columns = ["source_id", "relative_path", "byte_size", "sha256", "source_run_id"]
    rows = [
        {
            column: getattr(receipt, column)
            for column in columns
        }
        for receipt in receipts
    ]
    manifest = pd.DataFrame(rows, columns=columns).sort_values(
        ["source_id", "relative_path"], kind="mergesort"
    ).reset_index(drop=True)
    if manifest.empty:
        return manifest
    if manifest["source_id"].isna().any() or not manifest["source_id"].is_unique:
        raise ValueError("source manifest IDs must be complete and unique")
    if manifest["relative_path"].isna().any() or not manifest["relative_path"].is_unique:
        raise ValueError("source manifest paths must be complete and unique")
    if not manifest["sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all():
        raise ValueError("source manifest hashes must be lower-case SHA-256 values")
    sizes = pd.to_numeric(manifest["byte_size"], errors="coerce")
    if sizes.isna().any() or (sizes <= 0).any():
        raise ValueError("source manifest byte sizes must be positive")
    return manifest


def assert_final_run_identity(run_dir: Path, run_id: str) -> None:
    """Reject temporary or ambiguously named trees at final validation time."""
    run = Path(run_dir)
    expected_name = f"run_{run_id}"
    if run.name != expected_name or run.name.startswith(".") or ".tmp" in run.name:
        raise ValueError(
            f"final run directory must be named exactly {expected_name}: {run.name}"
        )


def _portable(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.columns:
        series = result[column]
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            result[column] = pd.to_datetime(series).dt.strftime("%Y-%m-%d").astype("string")
        elif isinstance(series.dtype, pd.CategoricalDtype):
            result[column] = series.astype("string")
        elif pd.api.types.is_object_dtype(series.dtype):
            present = series.dropna()
            if present.empty or present.map(lambda value: isinstance(value, str)).all():
                result[column] = series.astype("string")
    return result


def _sort_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    preferred = (
        "ladcd",
        "msoa21cd",
        "lsoa21cd",
        "population",
        "dimension",
        "group_value",
        "archetype",
        "scenario_id",
        "sensitivity_family",
        "sensitivity_id",
        "model_id",
        "term",
    )
    columns = [column for column in preferred if column in result]
    if columns:
        result = result.sort_values(columns, kind="mergesort", na_position="last")
    return result.reset_index(drop=True)


def _atomic_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite artifact: {path}")
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"stale artifact temporary exists: {temporary}")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _csv_payload(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(
        index=False,
        lineterminator="\n",
        na_rep="",
        float_format="%.17g",
    ).encode("utf-8")


def write_aggregate_pair(
    run_dir: Path, name: str, frame: pd.DataFrame
) -> dict[str, str]:
    if name not in PAIR_ARTIFACTS:
        raise ValueError(f"artifact is not a registered CSV/Parquet pair: {name}")
    assert_public_schema(frame, name)
    output = _portable(_sort_frame(frame))
    analytical = Path(run_dir) / "analytical"
    csv_path = analytical / f"{name}.csv"
    parquet_path = analytical / f"{name}.parquet"
    csv_hash = _atomic_bytes(csv_path, _csv_payload(output))
    if parquet_path.exists():
        raise FileExistsError(f"refusing to overwrite artifact: {parquet_path}")
    temporary = parquet_path.with_name(f".{parquet_path.name}.tmp")
    try:
        output.to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
            compression="zstd",
            row_group_size=PARQUET_ROW_GROUP_SIZE,
        )
        os.replace(temporary, parquet_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"csv": csv_hash, "parquet": sha256_file(parquet_path)}


def read_aggregate_pair(run_dir: Path, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    analytical = Path(run_dir) / "analytical"
    csv_frame = pd.read_csv(analytical / f"{name}.csv")
    parquet_frame = pd.read_parquet(analytical / f"{name}.parquet")
    for column in csv_frame.columns:
        csv_frame[column] = csv_frame[column].astype(object).map(
            lambda value: float("nan") if pd.isna(value) else value
        )
        parquet_frame[column] = parquet_frame[column].astype(object).map(
            lambda value: float("nan") if pd.isna(value) else value
        )
    return csv_frame, parquet_frame


def write_csv(path: Path, frame: pd.DataFrame, artifact_name: str) -> str:
    assert_public_schema(frame, artifact_name)
    output = _portable(_sort_frame(frame))
    return _atomic_bytes(Path(path), _csv_payload(output))


def write_candidate_artifacts(
    run_dir: Path, frames: Mapping[str, pd.DataFrame]
) -> dict[str, str]:
    if set(frames) != set(AGGREGATE_ARTIFACTS):
        missing = sorted(set(AGGREGATE_ARTIFACTS) - set(frames))
        extra = sorted(set(frames) - set(AGGREGATE_ARTIFACTS))
        raise ValueError(f"candidate artifact mapping differs; missing={missing}, extra={extra}")
    hashes: dict[str, str] = {}
    for name in PAIR_ARTIFACTS:
        pair = write_aggregate_pair(run_dir, name, frames[name])
        hashes[f"analytical/{name}.csv"] = pair["csv"]
        hashes[f"analytical/{name}.parquet"] = pair["parquet"]
    for name in CSV_ONLY_ARTIFACTS:
        relative = f"analytical/{name}.csv"
        hashes[relative] = write_csv(Path(run_dir) / relative, frames[name], name)
    return hashes


def hash_tree(run_dir: Path, *, exclude_manifest: bool = True) -> dict[str, str]:
    run = Path(run_dir)
    hashes = {}
    for path in sorted((item for item in run.rglob("*") if item.is_file())):
        relative = path.relative_to(run).as_posix()
        if exclude_manifest and relative == "qa/run_manifest.json":
            continue
        hashes[relative] = sha256_file(path)
    return hashes


def write_run_manifest(
    run_dir: Path,
    run_id: str,
    artifact_hashes: Mapping[str, str] | None,
    *,
    qa_counts: Mapping[str, int],
    command: str = "fixture",
) -> str:
    observed = hash_tree(run_dir, exclude_manifest=True)
    if artifact_hashes:
        for relative, expected in artifact_hashes.items():
            if observed.get(relative) != expected:
                raise ValueError(f"artifact hash changed before manifest seal: {relative}")
    manifest = {
        "artifact_hashes": observed,
        "command": command,
        "design_sha256": DESIGN_SHA256,
        "package_version": PACKAGE_VERSION,
        "plan_sha256": PLAN_SHA256,
        "qa_counts": dict(qa_counts),
        "run_id": str(run_id),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    payload = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    return _atomic_bytes(Path(run_dir) / "qa" / "run_manifest.json", payload)
