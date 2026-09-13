"""Safe source acquisition primitives for the six-area official price spine.

These functions deliberately separate source retrieval from later parsing.  They
never update the reviewed catalog: a receipt is evidence of a retrieval, not a
new source contract.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Mapping, Sequence
from urllib.parse import urljoin
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests

from .config import DEFAULT_FOUNDATION_MASTER, REPO_ROOT, SOURCE_CATALOG_COLUMNS, SourceSpec


CHUNK_BYTES = 1024 * 1024
MINIMUM_FILE_BYTES = 4
ONSPD_COLUMNS = (
    "pcds", "dointr", "doterm", "oseast1m", "osnrth1m", "lat", "long",
    "oa21", "lsoa21", "msoa21", "lad",
)
ONSPD_SOURCE_ALIASES = {
    "pcds": ("pcds",),
    "dointr": ("dointr",),
    "doterm": ("doterm",),
    "oseast1m": ("oseast1m", "east1m"),
    "osnrth1m": ("osnrth1m", "north1m"),
    "lat": ("lat",),
    "long": ("long",),
    "oa21": ("oa21", "oa21cd"),
    "lsoa21": ("lsoa21", "lsoa21cd"),
    "msoa21": ("msoa21", "msoa21cd"),
    "lad": ("lad", "lad25cd"),
}


@dataclass(frozen=True)
class SourceReceipt:
    """Evidence recorded for one successfully validated retrieval."""

    source_id: str
    source_url: str
    retrieved_at_utc: str
    byte_size: int
    sha256: str
    destination: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class _AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.anchors: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            self.anchors.append((" ".join("".join(self._text).split()), self._href))
            self._href = None
            self._text = []


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_download(path: Path, expected_file_type: str, content_type: str) -> None:
    size = path.stat().st_size
    if size < MINIMUM_FILE_BYTES:
        raise ValueError(f"download is smaller than {MINIMUM_FILE_BYTES} bytes")
    magic = path.read_bytes()[:4]
    lowered_content_type = content_type.lower().split(";", 1)[0].strip()
    allowed_types = {
        "xlsx": {"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "application/octet-stream"},
        "zip": {"application/zip", "application/x-zip-compressed", "application/octet-stream"},
        "geojson": {"application/geo+json", "application/json", "application/octet-stream"},
        "html": {"text/html", "application/xhtml+xml", "application/octet-stream"},
    }
    if lowered_content_type and lowered_content_type not in allowed_types.get(expected_file_type, set()):
        raise ValueError(f"unexpected content type for {expected_file_type}: {lowered_content_type}")
    if expected_file_type in {"xlsx", "zip"}:
        if magic != b"PK\x03\x04":
            raise ValueError(f"invalid {expected_file_type} magic bytes")
        try:
            with ZipFile(path) as archive:
                members = archive.namelist()
        except BadZipFile as exc:
            raise ValueError(f"invalid {expected_file_type} archive") from exc
        if expected_file_type == "xlsx" and "[Content_Types].xml" not in members:
            raise ValueError("invalid xlsx schema")
    elif expected_file_type == "geojson":
        if path.read_bytes()[:1] not in {b"{", b"["}:
            raise ValueError("invalid geojson magic bytes")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid geojson schema") from exc
        if payload.get("type") != "FeatureCollection" or not isinstance(payload.get("features"), list):
            raise ValueError("invalid geojson schema")
    elif expected_file_type == "html":
        if b"<" not in path.read_bytes()[:1024]:
            raise ValueError("invalid html schema")
    else:
        raise ValueError(f"unsupported expected file type: {expected_file_type}")


def _accepted_source_identity(
    spec: SourceSpec,
) -> tuple[int, str, str] | None:
    """Return one complete, canonical catalog identity or fail closed."""
    accepted_bytes = spec.accepted_bytes.strip()
    accepted_sha256 = spec.accepted_sha256.strip()
    retrieved_at_utc = spec.retrieved_at_utc.strip()
    populated = tuple(bool(value) for value in (
        accepted_bytes, accepted_sha256, retrieved_at_utc,
    ))
    if not any(populated):
        return None
    if not all(populated):
        raise ValueError("accepted source identity fields must be complete")
    if not re.fullmatch(r"[1-9][0-9]*", accepted_bytes):
        raise ValueError("accepted source identity byte size is invalid")
    if not re.fullmatch(r"[0-9a-f]{64}", accepted_sha256):
        raise ValueError("accepted source identity SHA-256 is invalid")
    timestamp_for_parse = (
        retrieved_at_utc[:-1] + "+00:00"
        if retrieved_at_utc.endswith("Z")
        else retrieved_at_utc
    )
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp_for_parse)
    except ValueError as exc:
        raise ValueError(
            "accepted source identity retrieval timestamp is invalid"
        ) from exc
    if (
        parsed_timestamp.tzinfo is None
        or parsed_timestamp.utcoffset() != timezone.utc.utcoffset(parsed_timestamp)
    ):
        raise ValueError(
            "accepted source identity retrieval timestamp must be UTC"
        )
    return int(accepted_bytes), accepted_sha256, retrieved_at_utc


def validate_source_receipt(receipt: SourceReceipt) -> None:
    """Fail closed unless a receipt has one complete canonical identity."""
    if not isinstance(receipt.source_id, str) or not receipt.source_id.strip():
        raise ValueError("receipt source ID is invalid")
    if (
        not isinstance(receipt.source_url, str)
        or not re.fullmatch(r"https://\S+", receipt.source_url)
    ):
        raise ValueError("receipt source URL is invalid")
    if (
        isinstance(receipt.byte_size, bool)
        or not isinstance(receipt.byte_size, int)
        or receipt.byte_size <= 0
    ):
        raise ValueError("receipt byte size is invalid")
    if (
        not isinstance(receipt.sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", receipt.sha256)
    ):
        raise ValueError("receipt SHA-256 is invalid")
    if not isinstance(receipt.destination, str) or not receipt.destination.strip():
        raise ValueError("receipt destination is invalid")
    if not isinstance(receipt.retrieved_at_utc, str):
        raise ValueError("receipt retrieval timestamp is invalid")
    timestamp = (
        receipt.retrieved_at_utc[:-1] + "+00:00"
        if receipt.retrieved_at_utc.endswith("Z")
        else receipt.retrieved_at_utc
    )
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError as exc:
        raise ValueError("receipt retrieval timestamp is invalid") from exc
    if (
        parsed.tzinfo is None
        or parsed.utcoffset() != timezone.utc.utcoffset(parsed)
    ):
        raise ValueError("receipt retrieval timestamp must be UTC")


def _accepted_local_receipt(
    spec: SourceSpec,
    destination: Path,
    accepted_identity: tuple[int, str, str] | None,
) -> SourceReceipt | None:
    """Return canonical receipt metadata for an exact accepted local snapshot."""
    if accepted_identity is None or not destination.exists():
        return None
    accepted_bytes, accepted_sha256, retrieved_at_utc = accepted_identity
    if (
        destination.stat().st_size != accepted_bytes
        or sha256_file(destination) != accepted_sha256
    ):
        raise ValueError(
            f"existing file does not match accepted source identity at {destination}"
        )
    return SourceReceipt(
        source_id=spec.source_id,
        source_url=spec.source_url,
        retrieved_at_utc=retrieved_at_utc,
        byte_size=accepted_bytes,
        sha256=accepted_sha256,
        destination=str(destination),
    )


def download_atomic(spec: SourceSpec, destination: Path, refresh: bool = False) -> SourceReceipt:
    """Stream, validate, and atomically promote an official source download.

    This always uses GET: some official file endpoints reject HEAD despite
    serving the requested document successfully.
    """
    if not spec.source_url:
        raise ValueError(f"source {spec.source_id} has no resolved download URL")
    accepted_identity = _accepted_source_identity(spec)
    accepted_receipt = _accepted_local_receipt(
        spec, destination, accepted_identity,
    )
    if accepted_receipt is not None:
        return accepted_receipt
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        partial.unlink()
    digest = hashlib.sha256()
    byte_size = 0
    try:
        with requests.Session().get(spec.source_url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)
                    byte_size += len(chunk)
            _validate_download(
                partial,
                spec.expected_file_type,
                response.headers.get("Content-Type", ""),
            )
        checksum = digest.hexdigest()
        if accepted_identity is not None:
            accepted_bytes, accepted_sha256, _ = accepted_identity
            if byte_size != accepted_bytes or checksum != accepted_sha256:
                raise ValueError(
                    "download does not match accepted source identity"
                )
        if destination.exists():
            existing_checksum = sha256_file(destination)
            if existing_checksum != checksum and not refresh:
                raise FileExistsError(
                    f"existing file differs at {destination}; rerun with --refresh to replace it"
                )
            if existing_checksum == checksum:
                partial.unlink()
            else:
                partial.replace(destination)
        else:
            partial.replace(destination)
        return SourceReceipt(
            source_id=spec.source_id,
            source_url=spec.source_url,
            retrieved_at_utc=(
                accepted_identity[2]
                if accepted_identity is not None
                else datetime.now(timezone.utc).isoformat()
            ),
            byte_size=byte_size,
            sha256=checksum,
            destination=str(destination),
        )
    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def discover_ofgem_attachment(spec: SourceSpec, html: str) -> str:
    """Return the one attachment whose displayed title exactly matches a contract."""
    parser = _AnchorParser()
    parser.feed(html)
    expected = " ".join(spec.attachment_title_contract.split())
    matches = [href for title, href in parser.anchors if title == expected and href]
    if len(matches) != 1:
        raise ValueError(
            f"Ofgem title contract must resolve exactly one attachment; found {len(matches)}"
        )
    return matches[0]


def _normalise_postcode(value: object) -> str:
    return re.sub(r"\s+", "", str(value)).upper()


def _resolve_onspd_columns(columns: Sequence[str]) -> dict[str, str]:
    """Map exactly one official source alias onto each locked internal column."""
    available = set(columns)
    source_to_internal = {}
    missing = []
    ambiguous = []
    for internal in ONSPD_COLUMNS:
        matches = [
            source for source in ONSPD_SOURCE_ALIASES[internal]
            if source in available
        ]
        if not matches:
            missing.append(internal)
        elif len(matches) > 1:
            ambiguous.append(internal)
        else:
            source_to_internal[matches[0]] = internal
    if missing:
        raise ValueError("ONSPD schema has missing required aliases")
    if ambiguous:
        raise ValueError("ONSPD schema has ambiguous old and current aliases")
    return source_to_internal


def _replace_validated_part(partial: Path, destination: Path, refresh: bool) -> None:
    """Promote a prepared sibling part file without overwriting different content."""
    checksum = sha256_file(partial)
    if destination.exists():
        if sha256_file(destination) != checksum and not refresh:
            raise FileExistsError(
                f"existing file differs at {destination}; rerun with --refresh to replace it"
            )
        if sha256_file(destination) == checksum:
            partial.unlink()
            return
    partial.replace(destination)


def _write_atomic_bytes(
    spec: SourceSpec,
    destination: Path,
    payload: bytes,
    expected_file_type: str,
    refresh: bool,
) -> SourceReceipt:
    """Atomically write a derived source artifact and return its receipt."""
    accepted_identity = _accepted_source_identity(spec)
    accepted_receipt = _accepted_local_receipt(
        spec, destination, accepted_identity,
    )
    if accepted_receipt is not None:
        return accepted_receipt
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        partial.unlink()
    try:
        partial.write_bytes(payload)
        _validate_download(partial, expected_file_type, "application/geo+json")
        checksum = sha256_file(partial)
        if accepted_identity is not None:
            accepted_bytes, accepted_sha256, _ = accepted_identity
            if len(payload) != accepted_bytes or checksum != accepted_sha256:
                raise ValueError("derived bytes do not match accepted source identity")
        _replace_validated_part(partial, destination, refresh)
        return SourceReceipt(
            source_id=spec.source_id,
            source_url=spec.source_url,
            retrieved_at_utc=(
                accepted_identity[2]
                if accepted_identity is not None
                else datetime.now(timezone.utc).isoformat()
            ),
            byte_size=len(payload),
            sha256=checksum,
            destination=str(destination),
        )
    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def filter_onspd_archive(
    archive: Path,
    postcodes: set[str],
    destination: Path,
    refresh: bool = False,
    prior_receipt: SourceReceipt | None = None,
) -> pd.DataFrame:
    """Filter ONSPD inside its ZIP archive; never extract a national CSV."""
    if prior_receipt is not None:
        validate_source_receipt(prior_receipt)
        if destination.resolve() != Path(prior_receipt.destination).resolve():
            raise ValueError("derived source destination differs from prior receipt")
        if destination.exists() and (
            destination.stat().st_size != prior_receipt.byte_size
            or sha256_file(destination) != prior_receipt.sha256
        ):
            raise ValueError(
                f"existing derived source does not match prior receipt identity at {destination}"
            )
    requested = {_normalise_postcode(value) for value in postcodes}
    frames: list[pd.DataFrame] = []
    with ZipFile(archive) as zip_file:
        csv_members = sorted(
            name
            for name in zip_file.namelist()
            if re.fullmatch(
                r"Data/multi_csv/ONSPD_MAY_2026_UK_[^/]+\.csv", name,
            )
        )
        if not csv_members:
            raise ValueError("ONSPD archive contains no canonical ONSPD data shard")
        for member in csv_members:
            with zip_file.open(member) as handle:
                header = pd.read_csv(handle, nrows=0).columns.tolist()
            source_to_internal = _resolve_onspd_columns(header)
            with zip_file.open(member) as handle:
                for chunk in pd.read_csv(
                    handle, usecols=list(source_to_internal), dtype=str,
                    keep_default_na=False, chunksize=100_000,
                ):
                    chunk = chunk.rename(columns=source_to_internal).loc[
                        :, list(ONSPD_COLUMNS)
                    ]
                    chunk["pcds"] = chunk["pcds"].map(_normalise_postcode)
                    selected = chunk.loc[chunk["pcds"].isin(requested)].copy()
                    if not selected.empty:
                        frames.append(selected)
    result = (
        pd.concat(frames, ignore_index=True)
        if frames else pd.DataFrame(columns=list(ONSPD_COLUMNS))
    )
    coordinate_columns = ["oseast1m", "osnrth1m", "lat", "long"]
    for postcode, group in result.groupby("pcds", dropna=False):
        if len(group) > 1 and len(group.loc[:, coordinate_columns].drop_duplicates()) > 1:
            raise ValueError("conflicting duplicate coordinates in filtered ONSPD rows")
    result = result.drop_duplicates().sort_values("pcds", kind="stable").reset_index(drop=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        partial.unlink()
    try:
        result.to_parquet(partial, index=False)
        if prior_receipt is not None and (
            partial.stat().st_size != prior_receipt.byte_size
            or sha256_file(partial) != prior_receipt.sha256
        ) and not refresh:
            raise FileExistsError(
                f"derived source differs at {destination}; rerun with --refresh to replace it"
            )
        _replace_validated_part(partial, destination, refresh)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise
    return result


def _name_field(code_field: str) -> str:
    return code_field[:-2] + "NM" if code_field.endswith("CD") else "name"


def query_arcgis_features(service_url: str, code_field: str, codes: Sequence[str]) -> dict:
    """Query an ArcGIS service in deterministic POST chunks and reconcile exactly."""
    expected = sorted(set(codes))
    if len(expected) != len(codes):
        raise ValueError("requested ArcGIS codes must be unique")
    if any("'" in code for code in expected):
        raise ValueError("ArcGIS codes may not contain quote characters")
    features: list[dict] = []
    session = requests.Session()
    for index in range(0, len(expected), 100):
        chunk = expected[index:index + 100]
        quoted_codes = ",".join(f"'{code}'" for code in chunk)
        data = {
            "where": f"{code_field} IN ({quoted_codes})",
            "outFields": f"{code_field},{_name_field(code_field)}",
            "returnGeometry": "true",
            "outSR": "27700",
            "f": "geojson",
        }
        response = session.post(service_url, data=data, timeout=60)
        response.raise_for_status()
        payload = response.json()
        if payload.get("type") != "FeatureCollection" or not isinstance(payload.get("features"), list):
            raise ValueError("ArcGIS response is not a GeoJSON FeatureCollection")
        features.extend(payload["features"])
    returned_codes = [feature.get("properties", {}).get(code_field) for feature in features]
    if len(returned_codes) != len(set(returned_codes)):
        raise ValueError("ArcGIS response contains duplicate codes")
    if set(returned_codes) != set(expected):
        raise ValueError("ArcGIS response code set does not match the requested code set")
    order = {code: index for index, code in enumerate(expected)}
    features.sort(key=lambda feature: order[feature["properties"][code_field]])
    return {
        "type": "FeatureCollection",
        "crs": {
            "type": "name",
            "properties": {"name": "EPSG:27700"},
        },
        "features": features,
    }


def _read_catalog(catalog_path: Path) -> dict[str, SourceSpec]:
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SOURCE_CATALOG_COLUMNS:
            raise ValueError("source catalog columns do not match the locked contract")
        specs = {}
        for row in reader:
            row["tracked_in_git"] = row["tracked_in_git"] == "True"
            row["restricted_source"] = row["restricted_source"] == "True"
            spec = SourceSpec(**row)
            if spec.source_id in specs:
                raise ValueError("source catalog contains duplicate source IDs")
            specs[spec.source_id] = spec
    return specs


def _download_landing_page(spec: SourceSpec) -> str:
    response = requests.Session().get(spec.landing_url, timeout=60)
    response.raise_for_status()
    return response.text


def _foundation_geography_keys(foundation_master: Path) -> dict[str, list[str]]:
    required_columns = ["postcode_norm", "lsoa21cd", "ladcd"]
    try:
        foundation = pd.read_parquet(foundation_master, columns=required_columns)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise ValueError("canonical foundation columns are required for geography acquisition") from exc

    def values(column: str, normalise: bool = False) -> list[str]:
        series = foundation[column].dropna().astype(str).str.strip()
        if normalise:
            series = series.map(_normalise_postcode)
        return sorted({value for value in series if value and value.lower() != "nan"})

    keys = {
        "postcodes": values("postcode_norm", normalise=True),
        "lsoa": values("lsoa21cd"),
        "lad": values("ladcd"),
    }
    if not all(keys.values()):
        raise ValueError("canonical foundation keys must be non-empty for geography acquisition")
    return keys


def _boundary_query_contract(spec: SourceSpec, keys: dict[str, list[str]]) -> tuple[str, list[str]]:
    if spec.source_id == "ons_lsoa_2021_bgc_v5":
        return "LSOA21CD", keys["lsoa"]
    if spec.source_id == "ons_lad_2024_bgc":
        return "LAD24CD", keys["lad"]
    raise ValueError(f"no ArcGIS query contract is defined for {spec.source_id}")


def acquire_sources(
    catalog_path: Path,
    source_ids: Sequence[str],
    refresh: bool,
    foundation_master: Path = DEFAULT_FOUNDATION_MASTER,
    prior_receipts: Mapping[str, SourceReceipt] | None = None,
) -> list[SourceReceipt]:
    """Acquire explicitly selected sources without modifying the reviewed catalog."""
    if not source_ids:
        raise ValueError("source_ids must be explicit; refusing an implicit all-source download")
    catalog = _read_catalog(catalog_path)
    unknown = sorted(set(source_ids) - set(catalog))
    if unknown:
        raise ValueError("unknown source ID requested")
    selected = [catalog[source_id] for source_id in dict.fromkeys(source_ids)]
    expected_receipt_ids = {
        receipt_id
        for spec in selected
        for receipt_id in (
            (spec.source_id, f"{spec.source_id}_filtered")
            if spec.source_family == "onspd"
            else (spec.source_id,)
        )
    }
    if prior_receipts is not None:
        if set(prior_receipts) != expected_receipt_ids:
            raise ValueError("prior receipt IDs do not match selected sources")
        for source_id, receipt in prior_receipts.items():
            if source_id != receipt.source_id:
                raise ValueError("prior receipt key differs from source ID")
            validate_source_receipt(receipt)
    geography_keys = (
        _foundation_geography_keys(foundation_master)
        if any(spec.source_family in {"onspd", "ons_boundary"} for spec in selected)
        else None
    )
    receipts = []
    for spec in selected:
        if not spec.source_url and spec.source_family == "ofgem_cap":
            attachment = discover_ofgem_attachment(spec, _download_landing_page(spec))
            spec = SourceSpec(**{**asdict(spec), "source_url": urljoin(spec.landing_url, attachment)})
        destination = REPO_ROOT / spec.local_relative_path
        if spec.source_family == "ons_boundary":
            accepted_identity = _accepted_source_identity(spec)
            accepted_receipt = _accepted_local_receipt(
                spec, destination, accepted_identity,
            )
            if accepted_receipt is not None:
                receipts.append(accepted_receipt)
                continue
            code_field, codes = _boundary_query_contract(spec, geography_keys or {})
            payload = json.dumps(
                query_arcgis_features(spec.source_url, code_field, codes),
                separators=(",", ":"),
            ).encode("utf-8")
            receipts.append(
                _write_atomic_bytes(
                    spec, destination, payload, "geojson", refresh,
                )
            )
        elif spec.source_family == "onspd":
            receipts.append(download_atomic(spec, destination, refresh))
            filtered_destination = REPO_ROOT / "data" / "external" / "six_area_price_spine" / "filtered" / "onspd_six_area_postcodes.parquet"
            filtered_id = f"{spec.source_id}_filtered"
            prior_filtered = (
                prior_receipts.get(filtered_id)
                if prior_receipts is not None
                else None
            )
            if prior_filtered is not None and prior_filtered.source_url != spec.source_url:
                raise ValueError("derived source URL differs from prior receipt")
            filter_onspd_archive(
                destination,
                set((geography_keys or {})["postcodes"]),
                filtered_destination,
                refresh,
                prior_filtered,
            )
            filtered_bytes = filtered_destination.stat().st_size
            filtered_sha256 = sha256_file(filtered_destination)
            reuse_prior = (
                prior_filtered is not None
                and filtered_bytes == prior_filtered.byte_size
                and filtered_sha256 == prior_filtered.sha256
            )
            receipts.append(
                SourceReceipt(
                    source_id=filtered_id,
                    source_url=spec.source_url,
                    retrieved_at_utc=(
                        prior_filtered.retrieved_at_utc
                        if reuse_prior
                        else datetime.now(timezone.utc).isoformat()
                    ),
                    byte_size=filtered_bytes,
                    sha256=filtered_sha256,
                    destination=str(filtered_destination),
                )
            )
        else:
            receipts.append(download_atomic(spec, destination, refresh))
    return receipts
