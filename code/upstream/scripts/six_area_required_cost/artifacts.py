"""Deterministic, privacy-guarded writers for Work Package 3."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import (
    CORE_SCENARIO_IDS,
    FORBIDDEN_PUBLIC_COLUMN_TOKENS,
    OIL_SCENARIO_IDS,
    PARQUET_ROW_GROUP_SIZE,
    REQUIRED_COST_PACKAGE_VERSION,
    SAMPLE_FLAGS,
    SCENARIO_FACT_COLUMNS,
)
from .inputs import InputReceipt
from .sap import forward_rating_from_ecf


AGGREGATE_ARTIFACTS = (
    "lad_eligibility_summary",
    "lsoa_eligibility_summary",
    "method_version_summary",
    "service_mapping_summary",
    "component_bridge_diagnostics",
    "scenario_engine_diagnostics",
    "sample_sensitivity_summary",
)
PROPERTY_ARTIFACTS = (
    "property_required_cost_baseline.parquet",
    "property_service_fuel_weights.parquet",
    "property_core_scenario_costs.parquet",
    "property_oil_scenario_costs.parquet",
    "property_partial_supported_service_costs.parquet",
)


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalised_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def assert_public_schema(frame: pd.DataFrame, artifact_name: str) -> None:
    exceptions = {"samplestrictuprn", "samplevalid10strictuprn"}
    violations = []
    for column in frame.columns:
        normalised = _normalised_name(column)
        if normalised in exceptions:
            continue
        if any(_normalised_name(token) in normalised for token in FORBIDDEN_PUBLIC_COLUMN_TOKENS):
            violations.append(str(column))
    if violations:
        raise ValueError(
            f"forbidden public column in {artifact_name}: {sorted(violations)}"
        )


def _atomic_bytes(path: Path, payload: bytes, *, overwrite: bool = False) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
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


def write_property_parquet(path: Path, frame: pd.DataFrame, columns: tuple[str, ...]) -> str:
    if tuple(frame.columns) != tuple(columns):
        raise ValueError(f"property schema differs for {path.name}")
    assert_public_schema(frame, path.stem)
    output = _portable(frame).sort_values("property_id", kind="mergesort").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite artifact: {path}")
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        output.to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
            compression="zstd",
            row_group_size=PARQUET_ROW_GROUP_SIZE,
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


FACT_STRING_COLUMNS = frozenset(
    {
        "property_id",
        "ladcd",
        "lsoa21cd",
        "msoa21cd",
        "inferred_method_class",
        "canonical_price_carrier",
        "scenario_family",
        "scenario_id",
        "scenario_role",
        "price_geography",
        "ofgem_region",
        "payment_method",
        "analysis_status",
    }
)
FACT_BOOLEAN_COLUMNS = frozenset(
    {*SAMPLE_FLAGS, "sap_zero_cost_flag", "zero_floor_applied_flag"}
)


def _normalise_fact_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if tuple(frame.columns) != SCENARIO_FACT_COLUMNS:
        raise ValueError("fact schema differs from locked column order")
    result = frame.copy()
    for column in FACT_STRING_COLUMNS:
        result[column] = result[column].astype("string")
    for column in FACT_BOOLEAN_COLUMNS:
        result[column] = result[column].astype(bool)
    result["lower_bound_valid_flag"] = result["lower_bound_valid_flag"].astype("boolean")
    numeric = [
        column
        for column in SCENARIO_FACT_COLUMNS
        if column not in FACT_STRING_COLUMNS
        and column not in FACT_BOOLEAN_COLUMNS
        and column != "lower_bound_valid_flag"
    ]
    for column in numeric:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype(float)
    return result


class DeterministicParquetSink:
    """Write one ordered Parquet file through bounded deterministic row groups."""

    def __init__(
        self,
        path: Path,
        columns: tuple[str, ...] = SCENARIO_FACT_COLUMNS,
        row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ):
        self.path = Path(path)
        self.columns = tuple(columns)
        self.row_group_size = int(row_group_size)
        self._writer: pq.ParquetWriter | None = None
        self._schema: pa.Schema | None = None
        self._last_property_id: str | None = None
        self.row_count = 0

    def write(self, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        if tuple(frame.columns) != self.columns:
            raise ValueError("fact schema differs from locked column order")
        assert_public_schema(frame, self.path.stem)
        normalised = _normalise_fact_frame(frame)
        ids = normalised["property_id"].astype(str)
        if not ids.is_monotonic_increasing:
            raise ValueError("fact batch property IDs are not ordered")
        first = str(ids.iloc[0])
        if self._last_property_id is not None and first < self._last_property_id:
            raise ValueError("fact batches are not globally ordered")
        self._last_property_id = str(ids.iloc[-1])
        table = pa.Table.from_pandas(normalised, preserve_index=False)
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                raise FileExistsError(f"refusing to overwrite artifact: {self.path}")
            self._schema = table.schema
            self._writer = pq.ParquetWriter(
                self.path,
                self._schema,
                compression="zstd",
                use_dictionary=True,
                write_statistics=True,
            )
        elif table.schema != self._schema:
            raise ValueError("fact batch schema changed")
        self._writer.write_table(table, row_group_size=self.row_group_size)
        self.row_count += len(normalised)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def write_fact_batches(path: Path, batches: Iterable[pd.DataFrame]) -> tuple[str, int]:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with DeterministicParquetSink(path) as sink:
        for batch in batches:
            sink.write(batch)
        count = sink.row_count
    if count == 0:
        empty = _normalise_fact_frame(pd.DataFrame(columns=SCENARIO_FACT_COLUMNS))
        empty.to_parquet(path, index=False, compression="zstd")
    return sha256_file(path), count


def write_aggregate_pair(run_dir: Path, name: str, frame: pd.DataFrame) -> dict[str, str]:
    if name not in AGGREGATE_ARTIFACTS:
        raise ValueError(f"unknown aggregate artifact: {name}")
    assert_public_schema(frame, name)
    output = _portable(frame)
    sort_columns = [column for column in output.columns if column.endswith("cd") or column in {"scenario_id", "price_geography", "payment_method", "inferred_method_class", "sensitivity_id", "grouping_dimension", "group_value"}]
    if sort_columns:
        output = output.sort_values(sort_columns, kind="mergesort", na_position="last").reset_index(drop=True)
    analytical = Path(run_dir) / "analytical"
    csv_path = analytical / f"{name}.csv"
    parquet_path = analytical / f"{name}.parquet"
    if csv_path.exists() or parquet_path.exists():
        raise FileExistsError(f"refusing to overwrite aggregate pair: {name}")
    csv_payload = output.to_csv(
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        na_rep="",
        float_format="%.17g",
    ).encode("utf-8")
    csv_hash = _atomic_bytes(csv_path, csv_payload)
    output.to_parquet(
        parquet_path,
        index=False,
        engine="pyarrow",
        compression="zstd",
    )
    return {
        csv_path.relative_to(run_dir).as_posix(): csv_hash,
        parquet_path.relative_to(run_dir).as_posix(): sha256_file(parquet_path),
    }


def write_registry_copies(
    run_dir: Path,
    method_registry: Path,
    service_crosswalk: Path,
    scenario_registry: pd.DataFrame,
) -> dict[str, str]:
    qa = Path(run_dir) / "qa"
    outputs = {
        "qa/method_version_registry.csv": Path(method_registry).read_bytes(),
        "qa/service_fuel_crosswalk.csv": Path(service_crosswalk).read_bytes(),
    }
    applicability = scenario_registry.copy()
    applicability["application"] = np.where(
        applicability["scenario_id"].isin(CORE_SCENARIO_IDS),
        "core_gas_electricity",
        "oil_separate_branch",
    )
    outputs["qa/scenario_applicability_registry.csv"] = applicability.to_csv(
        index=False, lineterminator="\n", float_format="%.17g"
    ).encode("utf-8")
    receipts = {}
    for relative, payload in outputs.items():
        path = Path(run_dir) / relative
        receipts[relative] = _atomic_bytes(path, payload)
    return receipts


def build_source_manifest(receipts: Iterable[InputReceipt]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_id": receipt.source_id,
                "relative_path": receipt.relative_path,
                "byte_size": receipt.byte_size,
                "sha256": receipt.sha256,
                "source_run_id": receipt.source_run_id,
            }
            for receipt in receipts
        ]
    ).sort_values("source_id", kind="mergesort").reset_index(drop=True)


def write_csv(path: Path, frame: pd.DataFrame, *, overwrite: bool = False) -> str:
    assert_public_schema(frame, path.stem)
    payload = _portable(frame).to_csv(
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        na_rep="",
        float_format="%.17g",
    ).encode("utf-8")
    return _atomic_bytes(path, payload, overwrite=overwrite)


def build_formula_reference_cases(method_registry: pd.DataFrame) -> pd.DataFrame:
    cases = []
    methods = method_registry.set_index("method_class")
    specs = [
        ("sap_2012_rating_51_log", "sap_2012_inferred", 51),
        ("sap_2012_rating_52_linear", "sap_2012_inferred", 52),
        ("sap_10_rating_43_log", "sap_10_inferred", 43),
        ("sap_10_rating_44_linear", "sap_10_inferred", 44),
        ("rdsap_10_rating_43_log", "rdsap_10_inferred", 43),
        ("rdsap_10_rating_44_linear", "rdsap_10_inferred", 44),
        ("score_100_zero", "rdsap_2012_inferred", 100),
    ]
    for case_id, method, rating in specs:
        row = methods.loc[method]
        if rating >= float(row["linear_rating_min"]):
            ecf = (float(row["linear_intercept"]) - rating) / float(row["linear_slope"])
            branch = "linear"
        else:
            ecf = 10 ** ((float(row["log_intercept"]) - rating) / float(row["log_denominator"]))
            branch = "log"
        cases.append(
            {
                "case_id": case_id,
                "method_class": method,
                "rating": rating,
                "branch": branch,
                "energy_cost_factor": ecf,
                "deflator": float(row["energy_cost_deflator"]),
                "forward_rating": forward_rating_from_ecf(ecf, str(row["formula_family"])),
            }
        )
    cases.extend(
        [
            {
                "case_id": "rdsap_method_cutoff_2025_06_15",
                "method_class": "rdsap_10_inferred",
                "rating": np.nan,
                "branch": "date_cutoff",
                "energy_cost_factor": np.nan,
                "deflator": 0.42,
                "forward_rating": np.nan,
            },
            {
                "case_id": "sap_method_cutoff_2022_06_15",
                "method_class": "sap_10_inferred",
                "rating": np.nan,
                "branch": "date_cutoff",
                "energy_cost_factor": np.nan,
                "deflator": 0.36,
                "forward_rating": np.nan,
            },
            {
                "case_id": "sap_transition_window_start_2022_06_15",
                "method_class": "sap_10_inferred",
                "rating": np.nan,
                "branch": "transition_endpoint",
                "energy_cost_factor": np.nan,
                "deflator": 0.36,
                "forward_rating": np.nan,
            },
            {
                "case_id": "sap_transition_window_end_2023_06_15",
                "method_class": "sap_10_inferred",
                "rating": np.nan,
                "branch": "transition_endpoint",
                "energy_cost_factor": np.nan,
                "deflator": 0.36,
                "forward_rating": np.nan,
            },
        ]
    )
    return pd.DataFrame(cases)


def build_data_dictionary(run_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((Path(run_dir) / "analytical").glob("*.parquet")):
        schema = pq.ParquetFile(path).schema_arrow
        for field in schema:
            rows.append(
                {
                    "artifact": path.name,
                    "field": field.name,
                    "dtype": str(field.type),
                    "nullable": bool(field.nullable),
                    "description": "Locked Work Package 3 analytical field; see design and metric registry.",
                }
            )
    return pd.DataFrame(rows)


def write_notes(run_dir: Path, build_notes: str, validation_notes: str) -> dict[str, str]:
    outputs = {}
    for relative, value in (
        ("notes/build_notes.md", build_notes),
        ("notes/validation_notes.md", validation_notes),
    ):
        outputs[relative] = _atomic_bytes(
            Path(run_dir) / relative, value.encode("utf-8")
        )
    return outputs


def artifact_hashes(run_dir: Path) -> dict[str, str]:
    root = Path(run_dir)
    result = {}
    for path in sorted(value for value in root.rglob("*") if value.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative == "qa/run_manifest.json":
            continue
        result[relative] = sha256_file(path)
    return result


def _git_state(repo_root: Path) -> tuple[str, bool]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return head, dirty
    except (OSError, subprocess.SubprocessError):
        return "unavailable", True


def write_run_manifest(
    run_dir: Path,
    *,
    run_id: str,
    repo_root: Path,
    design_path: Path,
    plan_path: Path,
    command: str,
    timestamp_utc: str,
    qa_counts: Mapping[str, int],
) -> str:
    head, dirty = _git_state(repo_root)
    payload = {
        "artifact_hashes": artifact_hashes(run_dir),
        "command": command,
        "design_sha256": sha256_file(design_path),
        "git_dirty": dirty,
        "git_head": head,
        "hash_contract": {
            "artifact_hashes_exclude": ["canonical_run.json", "qa/run_manifest.json"],
            "run_manifest_sha256_location": "canonical pointer",
        },
        "package_version": REQUIRED_COST_PACKAGE_VERSION,
        "plan_sha256": sha256_file(plan_path),
        "qa_counts": dict(qa_counts),
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
    }
    bytes_value = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return _atomic_bytes(
        Path(run_dir) / "qa" / "run_manifest.json", bytes_value, overwrite=True
    )
