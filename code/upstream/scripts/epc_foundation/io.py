"""Bounded-memory certificate ingestion and immutable-input manifests."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import (
    AREA_SPECS,
    CERTIFICATE_SOURCE_COLUMNS,
    EXPECTED_CERTIFICATE_COLUMN_COUNT,
    NUMERIC_FIELDS,
    AreaSpec,
)
from .normalise import (
    build_address_key,
    coalesce_certificate_datetime,
    normalize_postcode,
    normalize_uprn,
)


@dataclass(frozen=True)
class RawFileRecord:
    lad_code: str
    area_label: str
    kind: str
    relative_path: str
    size_bytes: int
    sha256: str
    row_count: int
    column_count: int
    schema_sha256: str


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    """Hash a file without loading it into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def count_csv_rows(path: Path, chunk_size: int = 250_000) -> int:
    """Count data rows using only the first source column."""

    return sum(
        len(chunk)
        for chunk in pd.read_csv(
            path,
            usecols=[0],
            chunksize=chunk_size,
            dtype="string",
            low_memory=False,
        )
    )


def _certificate_path(raw_root: Path, area: AreaSpec) -> Path:
    return raw_root / area.folder_name / "certificates.csv"


def inventory_raw_inputs(
    raw_root: Path | str,
    *,
    area_specs: Sequence[AreaSpec] = AREA_SPECS,
    chunk_size: int = 250_000,
) -> pd.DataFrame:
    """Inventory certificate files only; recommendation files are never read."""

    raw_root = Path(raw_root)
    records = []
    for area in area_specs:
        path = _certificate_path(raw_root, area)
        if not path.is_file():
            raise FileNotFoundError(f"Missing certificate source: {path}")
        columns = tuple(pd.read_csv(path, nrows=0).columns)
        if len(columns) != EXPECTED_CERTIFICATE_COLUMN_COUNT:
            raise ValueError(
                f"{area.lad_code} certificate schema has {len(columns)} columns; "
                f"expected {EXPECTED_CERTIFICATE_COLUMN_COUNT}"
            )
        if columns != CERTIFICATE_SOURCE_COLUMNS:
            raise ValueError(f"{area.lad_code} certificate schema/order differs")
        schema_digest = hashlib.sha256(
            "\x1f".join(columns).encode("utf-8")
        ).hexdigest()
        records.append(
            RawFileRecord(
                lad_code=area.lad_code,
                area_label=area.label,
                kind="certificate",
                relative_path=path.relative_to(raw_root).as_posix(),
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
                row_count=count_csv_rows(path, chunk_size=chunk_size),
                column_count=len(columns),
                schema_sha256=schema_digest,
            )
        )
    return pd.DataFrame([asdict(record) for record in records])


def _prepare_certificate_chunk(
    chunk: pd.DataFrame,
    *,
    area: AreaSpec,
    source_file: str,
    first_source_row: int,
) -> pd.DataFrame:
    chunk = chunk.copy()
    for field in NUMERIC_FIELDS:
        chunk[field] = pd.to_numeric(chunk[field], errors="coerce").astype("float64")

    chunk["certificate_number"] = chunk["certificate_number"].str.strip()
    chunk["postcode_norm"] = chunk["postcode"].map(normalize_postcode).astype("string")
    chunk["uprn_norm"] = chunk["uprn"].map(normalize_uprn).astype("string")
    chunk["address_key"] = chunk.apply(build_address_key, axis=1).astype("string")
    chunk["effective_lodgement_date"] = coalesce_certificate_datetime(chunk)
    chunk["source_lad_code"] = pd.Series(
        area.lad_code, index=chunk.index, dtype="string"
    )
    chunk["source_file"] = pd.Series(source_file, index=chunk.index, dtype="string")
    chunk["source_row_number"] = pd.Series(
        range(first_source_row, first_source_row + len(chunk)),
        index=chunk.index,
        dtype="int64",
    )
    return chunk


def stage_certificates_by_lad(
    raw_root: Path | str,
    output_dir: Path | str,
    *,
    area_specs: Sequence[AreaSpec] = AREA_SPECS,
    chunk_size: int = 100_000,
) -> list[Path]:
    """Normalise each LAD into one Zstandard-compressed Parquet file."""

    raw_root = Path(raw_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []

    for area in area_specs:
        source_path = _certificate_path(raw_root, area)
        output_path = output_dir / f"{area.lad_code}.parquet"
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite staged file: {output_path}")
        source_file = source_path.relative_to(raw_root).as_posix()
        writer: pq.ParquetWriter | None = None
        row_offset = 0
        try:
            for chunk in pd.read_csv(
                source_path,
                chunksize=chunk_size,
                dtype="string",
                low_memory=False,
            ):
                if tuple(chunk.columns) != CERTIFICATE_SOURCE_COLUMNS:
                    raise ValueError(f"{area.lad_code} certificate schema/order differs")
                prepared = _prepare_certificate_chunk(
                    chunk,
                    area=area,
                    source_file=source_file,
                    first_source_row=row_offset + 2,
                )
                table = pa.Table.from_pandas(prepared, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(
                        output_path,
                        table.schema,
                        compression="zstd",
                    )
                writer.write_table(table)
                row_offset += len(prepared)
        finally:
            if writer is not None:
                writer.close()
        if writer is None:
            raise ValueError(f"Certificate source has no rows: {source_path}")
        output_paths.append(output_path)
    return output_paths


def parquet_row_count(paths: Iterable[Path]) -> int:
    """Return the metadata-only row count for a group of Parquet files."""

    return sum(pq.ParquetFile(path).metadata.num_rows for path in paths)
