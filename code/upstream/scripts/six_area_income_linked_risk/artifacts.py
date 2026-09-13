"""Deterministic, privacy-guarded WP4 artifact writers."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from income_distribution_mqd import dagum_mean, dagum_quantile

from .config import (
    AGGREGATE_ARTIFACTS,
    CORE_SCENARIO_IDS,
    FORBIDDEN_PUBLIC_COLUMN_TOKENS,
    PARQUET_ROW_GROUP_SIZE,
    PAYMENT_METHODS,
    PRICE_GEOGRAPHIES,
    RISK_PACKAGE_VERSION,
)
from .inputs import InputReceipt
from .metrics import (
    mixture_burden_quantile,
    mixture_gap_quantile,
    mixture_signed_uplift_quantile,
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
        if any(
            _normalised_name(token) in normalised
            for token in FORBIDDEN_PUBLIC_COLUMN_TOKENS
        ):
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


def _sort_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    sort_columns = []
    temporary = []
    if "property_id" in result:
        sort_columns.append("property_id")
    elif "lsoa21cd" in result:
        sort_columns.append("lsoa21cd")
    elif "ladcd" in result:
        sort_columns.append("ladcd")
    orders = {
        "price_geography": PRICE_GEOGRAPHIES,
        "payment_method": PAYMENT_METHODS + ("not_applicable",),
        "income_anchor": ("msoa_mean", "msoa_upper", "msoa_lower"),
        "scenario_id": CORE_SCENARIO_IDS + ("S0-oil", "S5", "S3_minus_S4"),
    }
    for column, values in orders.items():
        if column in result:
            temporary_column = f"__sort_{column}"
            result[temporary_column] = result[column].map(
                {value: index for index, value in enumerate(values)}
            ).fillna(len(values))
            sort_columns.append(temporary_column)
            temporary.append(temporary_column)
    for column in (
        "sensitivity_family",
        "sensitivity_id",
        "diagnostic_scope",
        "inferred_method_class",
        "group_value",
    ):
        if column in result:
            sort_columns.append(column)
    if sort_columns:
        result = result.sort_values(
            sort_columns, kind="mergesort", na_position="last"
        ).reset_index(drop=True)
    return result.drop(columns=temporary)


def write_property_parquet(
    path: Path,
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
) -> str:
    if tuple(frame.columns) != tuple(columns):
        raise ValueError(f"property schema differs for {Path(path).name}")
    assert_public_schema(frame, Path(path).stem)
    output = _portable(_sort_frame(frame))
    path = Path(path)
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
            row_group_size=int(row_group_size),
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


class DeterministicParquetSink:
    """Write ordered batches with a stable schema and bounded row groups."""

    def __init__(
        self,
        path: Path,
        columns: tuple[str, ...],
        *,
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
            raise ValueError("streaming property schema differs from locked columns")
        assert_public_schema(frame, self.path.stem)
        output = _portable(_sort_frame(frame))
        if "property_id" not in output:
            raise ValueError("streaming property artifact lacks property_id")
        ids = output["property_id"].astype(str)
        first = str(ids.iloc[0])
        if self._last_property_id is not None and first < self._last_property_id:
            raise ValueError("streaming property batches are not globally ordered")
        self._last_property_id = str(ids.iloc[-1])
        table = pa.Table.from_pandas(output, preserve_index=False)
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                raise FileExistsError(f"refusing to overwrite artifact: {self.path}")
            self._schema = table.schema
            self._writer = pq.ParquetWriter(
                self.path,
                table.schema,
                compression="zstd",
                use_dictionary=True,
                write_statistics=True,
            )
        elif table.schema != self._schema:
            raise ValueError("streaming property batch schema changed")
        self._writer.write_table(table, row_group_size=self.row_group_size)
        self.row_count += len(output)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def write_aggregate_pair(run_dir: Path, name: str, frame: pd.DataFrame) -> dict[str, str]:
    if name not in AGGREGATE_ARTIFACTS:
        raise ValueError(f"unknown aggregate artifact: {name}")
    assert_public_schema(frame, name)
    output = _portable(_sort_frame(frame))
    analytical = Path(run_dir) / "analytical"
    csv_path = analytical / f"{name}.csv"
    parquet_path = analytical / f"{name}.parquet"
    if csv_path.exists() or parquet_path.exists():
        raise FileExistsError(f"refusing to overwrite aggregate pair: {name}")
    payload = output.to_csv(
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        na_rep="",
        float_format="%.17g",
    ).encode("utf-8")
    csv_hash = _atomic_bytes(csv_path, payload)
    output.to_parquet(parquet_path, index=False, compression="zstd")
    return {
        csv_path.relative_to(run_dir).as_posix(): csv_hash,
        parquet_path.relative_to(run_dir).as_posix(): sha256_file(parquet_path),
    }


def write_csv(path: Path, frame: pd.DataFrame, *, overwrite: bool = False) -> str:
    assert_public_schema(frame, Path(path).stem)
    payload = _portable(frame).to_csv(
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        na_rep="",
        float_format="%.17g",
    ).encode("utf-8")
    return _atomic_bytes(path, payload, overwrite=overwrite)


def write_registry_copies(run_dir: Path, registries: Mapping[str, Path]) -> dict[str, str]:
    receipts = {}
    for name, source in sorted(registries.items()):
        source = Path(source)
        target = Path(run_dir) / "qa" / name
        receipts[target.relative_to(run_dir).as_posix()] = _atomic_bytes(
            target, source.read_bytes()
        )
    return receipts


def build_source_manifest(receipts: Iterable[InputReceipt]) -> pd.DataFrame:
    return pd.DataFrame(
        [receipt.__dict__ for receipt in receipts],
        columns=("source_id", "relative_path", "byte_size", "sha256", "source_run_id"),
    ).sort_values("source_id", kind="mergesort").reset_index(drop=True)


def build_formula_reference_cases() -> pd.DataFrame:
    a, b, p = 3.0, 25_000.0, 1.0
    income = {
        "income_mean": dagum_mean(a, b, p),
        "income_q10": dagum_quantile(0.10, a, b, p),
        "income_q50": dagum_quantile(0.50, a, b, p),
        "income_component_1_weight": 1.0,
        "income_component_1_a": a,
        "income_component_1_b_gbp": b,
        "income_component_1_p": p,
        "income_component_2_weight": 0.0,
        "income_component_2_a": np.nan,
        "income_component_2_b_gbp": np.nan,
        "income_component_2_p": np.nan,
    }
    cases = [
        {
            "case_id": "identical_cost_FPaR_P90",
            "metric": "FPaR_P90",
            "input_values": "1500|1500|1500",
            "expected_value": mixture_burden_quantile([1500, 1500, 1500], income, 0.90),
        },
        {
            "case_id": "mixed_cost_AGaR_P90",
            "metric": "AGaR_P90",
            "input_values": "1000|2000|3000",
            "expected_value": mixture_gap_quantile([1000, 2000, 3000], income, 0.90),
        },
        {
            "case_id": "signed_uplift_P90",
            "metric": "BurdenUpliftAtRisk_P90",
            "input_values": "-100|0|300",
            "expected_value": mixture_signed_uplift_quantile([-100, 0, 300], income, 0.90),
        },
        {
            "case_id": "zero_mass_signed_P90",
            "metric": "BurdenUpliftAtRisk_P90",
            "input_values": "0|0|0",
            "expected_value": 0.0,
        },
    ]
    return pd.DataFrame(cases)


def build_data_dictionary(run_dir: Path) -> pd.DataFrame:
    rows = []
    run_dir = Path(run_dir)
    for path in sorted((run_dir / "analytical").glob("*")):
        if path.suffix == ".parquet":
            schema = pq.ParquetFile(path).schema_arrow
            row_count = pq.ParquetFile(path).metadata.num_rows
            for field in schema:
                rows.append(
                    {
                        "artifact": path.relative_to(run_dir).as_posix(),
                        "column": field.name,
                        "dtype": str(field.type),
                        "row_count": row_count,
                    }
                )
        elif path.suffix == ".csv" and not path.with_suffix(".parquet").exists():
            frame = pd.read_csv(path, nrows=20)
            for column, dtype in frame.dtypes.items():
                rows.append(
                    {
                        "artifact": path.relative_to(run_dir).as_posix(),
                        "column": column,
                        "dtype": str(dtype),
                        "row_count": sum(1 for _ in path.open("r", encoding="utf-8")) - 1,
                    }
                )
    return pd.DataFrame(rows)


def write_notes(
    run_dir: Path,
    *,
    build_notes: str,
    validation_notes: str,
    construct_interpretation: str,
    wp5_handoff: str,
) -> dict[str, str]:
    notes = {
        "build_notes.md": build_notes,
        "validation_notes.md": validation_notes,
        "construct_interpretation.md": construct_interpretation,
        "wp5_hidden_exposure_handoff.md": wp5_handoff,
    }
    return {
        f"notes/{name}": _atomic_bytes(
            Path(run_dir) / "notes" / name,
            text.rstrip().encode("utf-8") + b"\n",
        )
        for name, text in notes.items()
    }


def write_run_manifest(
    run_dir: Path,
    *,
    run_id: str,
    repo_root: Path,
    design_path: Path | None,
    plan_path: Path | None,
    command: str,
    timestamp_utc: str,
    qa_counts: Mapping[str, int],
) -> str:
    run_dir = Path(run_dir)
    artifact_hashes = {}
    for path in sorted(value for value in run_dir.rglob("*") if value.is_file()):
        relative = path.relative_to(run_dir).as_posix()
        if relative in {"qa/run_manifest.json", "canonical_run.json"}:
            continue
        artifact_hashes[relative] = sha256_file(path)
    manifest = {
        "artifact_hashes": artifact_hashes,
        "command": command,
        "design_sha256": sha256_file(design_path) if design_path is not None else None,
        "hash_contract": {
            "artifact_hashes_exclude": ["canonical_run.json", "qa/run_manifest.json"],
            "run_manifest_sha256_location": "canonical pointer after explicit promotion",
        },
        "package_version": RISK_PACKAGE_VERSION,
        "plan_sha256": sha256_file(plan_path) if plan_path is not None else None,
        "qa_counts": dict(qa_counts),
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
    }
    payload = json.dumps(
        manifest,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _atomic_bytes(run_dir / "qa" / "run_manifest.json", payload)
