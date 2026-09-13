"""Deterministic, privacy-guarded publication writers for the price spine."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .carriers import BRIDGE_COLUMNS, CROSSWALK_COLUMNS
from .config import PRICE_PACKAGE_VERSION, PRICE_SCENARIOS
from .ofgem import PRICE_COLUMNS
from .prices import COMMON_EXTRA_COLUMNS, REGIONAL_COLUMNS


SOURCE_MANIFEST_COLUMNS = (
    "source_id",
    "path",
    "byte_size",
    "sha256",
    "source_url",
    "retrieved_at_utc",
)
DATA_DICTIONARY_COLUMNS = (
    "artifact",
    "field",
    "dtype",
    "nullable",
    "description",
)
LSOA_QA_COLUMNS = (
    "ladcd",
    "lsoa21cd",
    "ofgem_region",
    "property_count",
    "supported_property_count",
    "postcode_count",
    "property_share",
    "boundary_ambiguous_property_count",
    "dno_gsp_disagreement_property_count",
    "unexpected_region_flag",
)
LAD_QA_COLUMNS = tuple(
    column for column in LSOA_QA_COLUMNS if column != "lsoa21cd"
)
SCENARIO_REGISTRY_COLUMNS = (
    "scenario_id",
    "scenario_label",
    "scenario_role",
    "period_start",
    "period_end",
    "primary_stress_mixture_weight",
    "leave_s3_out_weight",
    "required_cost_share_status",
)
RESTRICTED_COLUMNS = (
    "postcode_norm",
    "ons_postcode_status",
    "easting",
    "northing",
    "latitude",
    "longitude",
    "onspd_lsoa21cd",
    "onspd_msoa21cd",
    "onspd_ladcd",
    "gsp_group",
    "ofgem_region",
    "assignment_method",
    "distance_to_region_boundary_m",
    "boundary_ambiguity_flag",
    "dno_gsp_region",
    "dno_gsp_disagreement_flag",
)
PUBLIC_SCHEMAS: Mapping[str, tuple[str, ...]] = {
    "regional_price_spine": REGIONAL_COLUMNS,
    "six_lad_common_price_spine": REGIONAL_COLUMNS + COMMON_EXTRA_COLUMNS,
    "contextual_cap_period_timeline": PRICE_COLUMNS,
    "property_price_region_bridge": BRIDGE_COLUMNS,
    "lsoa_price_region_qa": LSOA_QA_COLUMNS,
    "lad_price_region_qa": LAD_QA_COLUMNS,
    "fuel_carrier_crosswalk": CROSSWALK_COLUMNS,
    "scenario_registry": SCENARIO_REGISTRY_COLUMNS,
}
PUBLIC_BOOLEAN_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "regional_price_spine": (
        "parser_fallback_flag",
        "proxy_flag",
        "hybrid_source_flag",
    ),
    "six_lad_common_price_spine": (
        "parser_fallback_flag",
        "proxy_flag",
        "hybrid_source_flag",
    ),
    "contextual_cap_period_timeline": (
        "parser_fallback_flag",
        "proxy_flag",
        "hybrid_source_flag",
    ),
    "property_price_region_bridge": (
        "sample_coverage",
        "sample_valid10",
        "sample_strict_uprn",
        "sample_valid10_strict_uprn",
        "regulated_price_supported_flag",
        "boundary_ambiguity_flag",
        "dno_gsp_disagreement_flag",
        "price_region_required_flag",
    ),
    "lsoa_price_region_qa": ("unexpected_region_flag",),
    "lad_price_region_qa": ("unexpected_region_flag",),
    "fuel_carrier_crosswalk": ("regulated_price_supported_flag",),
}
RECONCILIATION_REQUIRED_COLUMNS = (
    "reconciliation_type",
    "actual_row_count",
    "reconciles",
    "notes",
)
RECONCILIATION_ALLOWED_COLUMNS = frozenset(
    {
        *RECONCILIATION_REQUIRED_COLUMNS,
        "scenario_id",
        "ofgem_region",
        "payment_method",
        "fuel",
        "expected_row_count",
        "official_gb_unit_rate",
        "documented_gb_unit_rate",
        "official_gb_standing_rate",
        "documented_gb_standing_rate",
        "documented_input_kind",
        "reconciliation_status",
        "unit_rate_source_file",
        "unit_rate_source_sheet",
        "unit_rate_source_url",
        "unit_rate_source_version",
        "unit_rate_source_sha256",
        "standing_charge_source_file",
        "standing_charge_source_sheet",
        "standing_charge_source_url",
        "standing_charge_source_version",
        "standing_charge_source_sha256",
        "month_count",
        "canonical_month_count",
        "raw_oil_p_per_litre_inc_vat",
        "oil_p_per_litre_inc_vat",
        "oil_peak_month",
        "oil_peak_month_p_per_litre_inc_vat",
        "unit_rate_change_q1_to_q2",
        "standing_rate_change_q1_to_q2",
        "annual_standing_change_gbp_per_year_q1_to_q2",
        "unit_rate_change_q2_to_q3",
        "standing_rate_change_q2_to_q3",
        "annual_standing_change_gbp_per_year_q2_to_q3",
        "required_cost_share_status",
        "source_versions",
        "proxy_row_count",
        "reconstructed_unit_rate",
        "reconstructed_standing_rate",
        "source_file",
        "source_sheet",
        "source_url",
        "source_version",
        "sha256",
    }
)
PUBLIC_ARTIFACT_NAMES = frozenset(
    {*PUBLIC_SCHEMAS, "price_source_reconciliation"}
)
PAIR_NAMES = frozenset(
    {
        "regional_price_spine",
        "six_lad_common_price_spine",
        "contextual_cap_period_timeline",
    }
)
PARQUET_ONLY_PUBLIC_NAMES = frozenset({"property_price_region_bridge"})
QA_DIRECTORY_NAMES = frozenset(
    {"scenario_registry", "price_source_reconciliation"}
)
FORBIDDEN_NORMALIZED_TOKENS = (
    "address",
    "postcode",
    "uprn",
    "certificate",
    "easting",
    "northing",
    "latitude",
    "longitude",
)
UPRN_COLUMN_EXCEPTIONS = frozenset(
    {"samplestrictuprn", "samplevalid10strictuprn"}
)
PUBLIC_POSTCODE_AGGREGATE_EXCEPTION = "postcode_count"
UK_POSTCODE_NORMALIZED_PATTERN = re.compile(
    r"(?:GIR0AA|"
    r"(?:[A-PR-UWYZ][0-9][0-9]?|"
    r"[A-PR-UWYZ][A-HK-Y][0-9][0-9]?|"
    r"[A-PR-UWYZ][0-9][A-HJKSTUW]|"
    r"[A-PR-UWYZ][A-HK-Y][0-9][ABEHMNPRVWXY])"
    r"[0-9][ABD-HJLNP-UW-Z]{2})",
    re.IGNORECASE,
)
UK_POSTCODE_TEXT_PATTERN = re.compile(
    r"(?<![A-Z0-9])"
    r"(?:GIR\s*0AA|"
    r"(?:[A-PR-UWYZ][0-9][0-9]?|"
    r"[A-PR-UWYZ][A-HK-Y][0-9][0-9]?|"
    r"[A-PR-UWYZ][0-9][A-HJKSTUW]|"
    r"[A-PR-UWYZ][A-HK-Y][0-9][ABEHMNPRVWXY])"
    r"[^A-Z0-9]*[0-9][ABD-HJLNP-UW-Z]{2})"
    r"(?![A-Z0-9])",
    re.IGNORECASE,
)
SCENARIO_ORDER = {
    scenario.scenario_id: index for index, scenario in enumerate(PRICE_SCENARIOS)
}
EXPECTED_TREE_WITHOUT_RUN_MANIFEST = frozenset(
    {
        "analytical/regional_price_spine.csv",
        "analytical/regional_price_spine.parquet",
        "analytical/six_lad_common_price_spine.csv",
        "analytical/six_lad_common_price_spine.parquet",
        "analytical/contextual_cap_period_timeline.csv",
        "analytical/contextual_cap_period_timeline.parquet",
        "analytical/property_price_region_bridge.parquet",
        "analytical/lsoa_price_region_qa.csv",
        "analytical/lad_price_region_qa.csv",
        "analytical/fuel_carrier_crosswalk.csv",
        "qa/qa_summary.csv",
        "qa/qa_checks.csv",
        "qa/source_manifest.csv",
        "qa/data_dictionary.csv",
        "qa/scenario_registry.csv",
        "qa/price_source_reconciliation.csv",
        "restricted/postcode_ofgem_region_crosswalk.parquet",
        "notes/build_notes.md",
        "notes/validation_notes.md",
    }
)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    """Hash the final bytes of one file."""
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalized_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _privacy_violations(columns: Sequence[object]) -> list[str]:
    violations: list[str] = []
    for column in columns:
        if str(column) == PUBLIC_POSTCODE_AGGREGATE_EXCEPTION:
            continue
        normalized = _normalized_name(column)
        if normalized in UPRN_COLUMN_EXCEPTIONS:
            continue
        if any(token in normalized for token in FORBIDDEN_NORMALIZED_TOKENS):
            violations.append(str(column))
    return sorted(violations)


def _contains_uk_postcode(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if UK_POSTCODE_TEXT_PATTERN.search(value):
        return True
    tokens = re.split(r"[^A-Za-z0-9]+", value)
    return any(
        UK_POSTCODE_NORMALIZED_PATTERN.fullmatch(token)
        for token in tokens
        if token
    )


def _assert_public_text_safe(value: object, context: str) -> None:
    if _contains_uk_postcode(value):
        raise ValueError(f"{context} contains a UK postcode value")


def _assert_public_values_safe(frame: pd.DataFrame, artifact_name: str) -> None:
    for column in frame.columns:
        series = frame[column]
        if not (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            continue
        for row_index, value in series.items():
            _assert_public_text_safe(
                value, f"{artifact_name}.{column}[{row_index}]"
            )


def assert_public_columns_safe(frame: pd.DataFrame, artifact_name: str) -> None:
    """Reject sensitive names and postcode-bearing public string values."""
    violations = _privacy_violations(list(frame.columns))
    if violations:
        raise ValueError(
            f"{artifact_name} violates the public privacy allowlist: {violations}"
        )
    if PUBLIC_POSTCODE_AGGREGATE_EXCEPTION in frame.columns:
        counts = frame[PUBLIC_POSTCODE_AGGREGATE_EXCEPTION]
        if (
            counts.isna().any()
            or not counts.map(
                lambda value: isinstance(value, (int, np.integer))
                and not isinstance(value, (bool, np.bool_))
                and int(value) >= 0
            ).all()
        ):
            raise ValueError(
                "public postcode_count must contain only non-negative "
                "aggregate integer counts"
            )
    _assert_public_values_safe(frame, artifact_name)


def _validate_public_schema(name: str, frame: pd.DataFrame) -> None:
    if name in PUBLIC_SCHEMAS:
        expected = PUBLIC_SCHEMAS[name]
        if tuple(frame.columns) != expected:
            raise ValueError(f"{name} schema does not match the explicit allowlist")
    elif name == "price_source_reconciliation":
        missing = sorted(set(RECONCILIATION_REQUIRED_COLUMNS) - set(frame.columns))
        extra = sorted(set(frame.columns) - RECONCILIATION_ALLOWED_COLUMNS)
        if missing or extra:
            raise ValueError(
                f"{name} schema does not match the explicit allowlist; "
                f"missing={missing}; extra={extra}"
            )
    else:
        raise ValueError(f"unknown public artifact: {name}")
    assert_public_columns_safe(frame, name)
    boolean_columns = PUBLIC_BOOLEAN_COLUMNS.get(name, ())
    for column in boolean_columns:
        if frame[column].isna().any() or not frame[column].map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).all():
            raise ValueError(
                f"{name}.{column} must contain strict non-null boolean values"
            )
    if name == "price_source_reconciliation":
        reconciles = frame["reconciles"].dropna()
        if not reconciles.map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).all():
            raise ValueError(
                "price_source_reconciliation.reconciles must be boolean or null"
            )


def _portable_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy(deep=True)
    for column in result.columns:
        series = result[column]
        if isinstance(series.dtype, pd.CategoricalDtype):
            result[column] = series.astype("string")
        elif pd.api.types.is_datetime64_any_dtype(series.dtype):
            values = pd.to_datetime(series, errors="raise")
            if values.dt.tz is not None:
                values = values.dt.tz_convert("UTC").dt.tz_localize(None)
            result[column] = values.dt.strftime("%Y-%m-%d").astype("string")
        elif pd.api.types.is_object_dtype(series.dtype):
            present = series.dropna()
            if present.empty:
                result[column] = series.astype("string")
            elif present.map(lambda value: isinstance(value, (bool, np.bool_))).all():
                result[column] = series.astype("boolean")
            elif present.map(lambda value: isinstance(value, str)).all():
                result[column] = series.astype("string")
    return result


def _sorted_frame(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    result = _portable_frame(frame)
    sort_columns: list[str]
    if name in {"regional_price_spine", "six_lad_common_price_spine"}:
        result["_scenario_order"] = result["scenario_id"].map(SCENARIO_ORDER)
        sort_columns = [
            "_scenario_order",
            "payment_method",
            "fuel",
            "row_role" if "row_role" in result else "ofgem_region",
            "ladcd",
            "ofgem_region",
        ]
    elif name == "contextual_cap_period_timeline":
        sort_columns = ["period_start", "fuel"]
    elif name == "property_price_region_bridge":
        sort_columns = ["property_id"]
    elif name == "lsoa_price_region_qa":
        sort_columns = ["ladcd", "lsoa21cd", "ofgem_region"]
    elif name == "lad_price_region_qa":
        sort_columns = ["ladcd", "ofgem_region"]
    elif name == "fuel_carrier_crosswalk":
        sort_columns = ["raw_main_fuel"]
    elif name == "scenario_registry":
        result["_scenario_order"] = result["scenario_id"].map(SCENARIO_ORDER)
        sort_columns = ["_scenario_order"]
    elif name == "price_source_reconciliation":
        sort_columns = [
            column
            for column in (
                "reconciliation_type",
                "scenario_id",
                "ofgem_region",
                "payment_method",
                "fuel",
            )
            if column in result
        ]
    else:
        raise ValueError(f"unknown artifact sort order: {name}")
    usable = [column for column in sort_columns if column in result]
    if usable:
        result = result.sort_values(
            usable, kind="stable", na_position="last"
        ).reset_index(drop=True)
    return result.drop(
        columns=[column for column in ("_scenario_order",) if column in result]
    )


def _atomic_bytes(path: Path, payload: bytes) -> str:
    path = Path(path)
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


def _atomic_csv(path: Path, frame: pd.DataFrame) -> str:
    payload = frame.to_csv(
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        na_rep="",
        float_format="%.17g",
    ).encode("utf-8")
    return _atomic_bytes(path, payload)


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite artifact: {path}")
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"stale artifact temporary exists: {temporary}")
    try:
        frame.to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _relative_hash(receipts: dict[str, str], run_dir: Path, path: Path, digest: str):
    receipts[path.relative_to(run_dir).as_posix()] = digest


def write_analytical_artifacts(
    run_dir: Path,
    artifacts: Mapping[str, pd.DataFrame],
    *,
    checks: Sequence[object],
    build_notes: str,
    validation_notes: str,
) -> dict[str, str]:
    """Write every public analytical/QA table and the two notes atomically."""
    if set(artifacts) != PUBLIC_ARTIFACT_NAMES:
        missing = sorted(PUBLIC_ARTIFACT_NAMES - set(artifacts))
        extra = sorted(set(artifacts) - PUBLIC_ARTIFACT_NAMES)
        raise ValueError(
            f"public artifact set is not exact; missing={missing}; extra={extra}"
        )
    run_dir = Path(run_dir)
    normalized: dict[str, pd.DataFrame] = {}
    for filename, content in (
        ("build_notes.md", build_notes),
        ("validation_notes.md", validation_notes),
    ):
        if not isinstance(content, str):
            raise TypeError(f"{filename} must be text")
        _assert_public_text_safe(content, filename)
    for name, source in artifacts.items():
        if not isinstance(source, pd.DataFrame):
            raise TypeError(f"{name} must be a DataFrame")
        _validate_public_schema(name, source)
        normalized[name] = _sorted_frame(name, source)

    from .qa import checks_frame, summarize_qa

    qa_checks = checks_frame(checks)
    qa_summary = summarize_qa(checks)
    assert_public_columns_safe(qa_checks, "qa_checks")
    assert_public_columns_safe(qa_summary, "qa_summary")
    receipts: dict[str, str] = {}
    for name, frame in normalized.items():
        directory = "qa" if name in QA_DIRECTORY_NAMES else "analytical"
        if name in PAIR_NAMES:
            for suffix in ("csv", "parquet"):
                path = run_dir / directory / f"{name}.{suffix}"
                digest = (
                    _atomic_csv(path, frame)
                    if suffix == "csv"
                    else _atomic_parquet(path, frame)
                )
                _relative_hash(receipts, run_dir, path, digest)
        elif name in PARQUET_ONLY_PUBLIC_NAMES:
            path = run_dir / directory / f"{name}.parquet"
            _relative_hash(
                receipts, run_dir, path, _atomic_parquet(path, frame)
            )
        else:
            path = run_dir / directory / f"{name}.csv"
            _relative_hash(receipts, run_dir, path, _atomic_csv(path, frame))

    for filename, frame in (
        ("qa_checks.csv", qa_checks),
        ("qa_summary.csv", qa_summary),
    ):
        path = run_dir / "qa" / filename
        _relative_hash(receipts, run_dir, path, _atomic_csv(path, frame))
    for filename, content in (
        ("build_notes.md", build_notes),
        ("validation_notes.md", validation_notes),
    ):
        path = run_dir / "notes" / filename
        _relative_hash(
            receipts, run_dir, path, _atomic_bytes(path, content.encode("utf-8"))
        )
    return dict(sorted(receipts.items()))


def write_restricted_artifacts(
    run_dir: Path, postcode_crosswalk: pd.DataFrame
) -> dict[str, str]:
    """Write the exact sensitive geography schema under restricted/ as Parquet."""
    if tuple(postcode_crosswalk.columns) != RESTRICTED_COLUMNS:
        raise ValueError("restricted postcode crosswalk schema is not exact")
    frame = _portable_frame(postcode_crosswalk)
    frame = frame.sort_values("postcode_norm", kind="stable").reset_index(drop=True)
    run_dir = Path(run_dir)
    path = (
        run_dir
        / "restricted"
        / "postcode_ofgem_region_crosswalk.parquet"
    )
    return {
        path.relative_to(run_dir).as_posix(): _atomic_parquet(path, frame)
    }


def build_source_manifest(
    run_dir: Path,
    sources: Mapping[str, Path],
    *,
    metadata: Mapping[str, Mapping[str, object]] | None = None,
) -> pd.DataFrame:
    """Rehash every source's final bytes and write a deterministic manifest."""
    if not sources:
        raise ValueError("source manifest requires at least one source")
    metadata = metadata or {}
    if set(metadata) != set(sources):
        raise ValueError(
            "source metadata must cover every source_id exactly"
        )
    records = []
    for source_id in sorted(sources):
        if not isinstance(source_id, str) or not source_id.strip():
            raise TypeError("source_id must be a non-empty string")
        path = Path(sources[source_id])
        if not path.is_file():
            raise FileNotFoundError(f"source does not exist: {path}")
        details = metadata.get(source_id, {})
        source_url = str(details.get("source_url", "")).strip()
        retrieved_at_utc = str(details.get("retrieved_at_utc", "")).strip()
        if not re.fullmatch(r"https://\S+", source_url):
            raise ValueError(
                f"{source_id} source_url must be a non-empty HTTPS URL"
            )
        if not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
            retrieved_at_utc,
        ) or pd.isna(
            pd.to_datetime(
                retrieved_at_utc,
                format="%Y-%m-%dT%H:%M:%SZ",
                errors="coerce",
                utc=True,
            )
        ):
            raise ValueError(
                f"{source_id} retrieved_at_utc must be an ISO UTC timestamp"
            )
        records.append(
            {
                "source_id": source_id,
                "path": str(path.resolve()),
                "byte_size": int(path.stat().st_size),
                "sha256": sha256_file(path),
                "source_url": source_url,
                "retrieved_at_utc": retrieved_at_utc,
            }
        )
    manifest = pd.DataFrame(records, columns=SOURCE_MANIFEST_COLUMNS)
    assert_public_columns_safe(manifest, "source_manifest")
    _atomic_csv(Path(run_dir) / "qa" / "source_manifest.csv", manifest)
    return manifest


def build_data_dictionary(
    run_dir: Path,
    artifacts: Mapping[str, pd.DataFrame],
    *,
    descriptions: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Describe only public fields; restricted field names stay restricted."""
    descriptions = descriptions or {}
    unknown = set(artifacts) - PUBLIC_ARTIFACT_NAMES
    if unknown:
        raise ValueError(f"data dictionary received unknown artifacts: {sorted(unknown)}")
    records: list[dict[str, object]] = []
    for artifact_name in sorted(artifacts):
        frame = artifacts[artifact_name]
        _validate_public_schema(artifact_name, frame)
        portable = _portable_frame(frame)
        for field in portable.columns:
            records.append(
                {
                    "artifact": artifact_name,
                    "field": field,
                    "dtype": str(portable[field].dtype),
                    "nullable": bool(portable[field].isna().any()),
                    "description": descriptions.get(
                        f"{artifact_name}.{field}",
                        "See the locked Work Package 2 schema and derivation.",
                    ),
                }
            )
    dictionary = pd.DataFrame(records, columns=DATA_DICTIONARY_COLUMNS)
    assert_public_columns_safe(dictionary, "data_dictionary")
    _atomic_csv(Path(run_dir) / "qa" / "data_dictionary.csv", dictionary)
    return dictionary


def _validate_checks_match_written(run_dir: Path, checks: Sequence[object]) -> None:
    from .qa import checks_frame, summarize_qa

    expected_checks = checks_frame(checks)
    expected_summary = summarize_qa(checks)
    actual_checks = pd.read_csv(
        run_dir / "qa" / "qa_checks.csv", dtype="string", keep_default_na=False
    )
    actual_summary = pd.read_csv(run_dir / "qa" / "qa_summary.csv")
    pd.testing.assert_frame_equal(
        actual_checks,
        expected_checks.astype("string"),
        check_dtype=False,
    )
    pd.testing.assert_frame_equal(
        actual_summary,
        expected_summary,
        check_dtype=False,
    )


def build_run_manifest(
    run_dir: Path,
    *,
    run_id: str,
    command: str,
    timestamp_utc: str,
    git_head: str,
    git_dirty: bool,
    design_path: Path,
    plan_path: Path,
    source_manifest: pd.DataFrame,
    checks: Sequence[object],
) -> tuple[dict[str, object], str]:
    """Write canonical JSON last and return its non-self-referential hash."""
    from .qa import summarize_qa

    if any(getattr(check, "status", None) == "FAIL" for check in checks):
        raise RuntimeError("a run with FAIL checks must not publish a run manifest")
    if not isinstance(run_id, str) or not run_id.strip():
        raise TypeError("run_id must be a non-empty string")
    if not isinstance(command, str) or not command.strip():
        raise TypeError("command must be a non-empty string")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", timestamp_utc):
        raise ValueError("timestamp_utc must be an ISO UTC second timestamp")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", git_head):
        raise ValueError("git_head must be a 40-character hexadecimal commit")
    if type(git_dirty) is not bool:
        raise TypeError("git_dirty must be bool")
    if tuple(source_manifest.columns) != SOURCE_MANIFEST_COLUMNS:
        raise ValueError("source manifest schema is not exact")
    assert_public_columns_safe(source_manifest, "source_manifest")
    if source_manifest["source_id"].duplicated().any():
        raise ValueError("source manifest source_id values are not unique")
    for row in source_manifest.itertuples(index=False):
        source_path = Path(row.path)
        if not source_path.is_file() or sha256_file(source_path) != row.sha256:
            raise ValueError(f"source hash no longer matches final bytes: {row.source_id}")
        if int(source_path.stat().st_size) != int(row.byte_size):
            raise ValueError(f"source size no longer matches final bytes: {row.source_id}")

    run_dir = Path(run_dir)
    written_source_manifest = pd.read_csv(
        run_dir / "qa" / "source_manifest.csv",
        dtype="string",
        keep_default_na=False,
    )
    passed_source_manifest = source_manifest.astype("string")
    if not written_source_manifest.equals(passed_source_manifest):
        raise ValueError(
            "caller source manifest differs from the written source manifest"
        )
    _validate_checks_match_written(run_dir, checks)
    present = {
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file()
    }
    if present != EXPECTED_TREE_WITHOUT_RUN_MANIFEST:
        raise ValueError(
            "published tree before run manifest is not exact; "
            f"missing={sorted(EXPECTED_TREE_WITHOUT_RUN_MANIFEST - present)}; "
            f"extra={sorted(present - EXPECTED_TREE_WITHOUT_RUN_MANIFEST)}"
        )
    design_path = Path(design_path)
    plan_path = Path(plan_path)
    if not design_path.is_file() or not plan_path.is_file():
        raise FileNotFoundError("design and plan files must exist")
    artifact_hashes = {
        relative: sha256_file(run_dir / relative)
        for relative in sorted(present)
    }
    qa_counts = {
        row["status"]: int(row["count"])
        for row in summarize_qa(checks).to_dict("records")
    }
    source_hashes = {
        str(row.source_id): str(row.sha256)
        for row in source_manifest.sort_values("source_id").itertuples(index=False)
    }
    payload: dict[str, object] = {
        "package_version": PRICE_PACKAGE_VERSION,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "design_sha256": sha256_file(design_path),
        "plan_sha256": sha256_file(plan_path),
        "source_hashes": source_hashes,
        "artifact_hashes": artifact_hashes,
        "hash_contract": {
            "artifact_hashes_exclude": [
                "canonical_run.json",
                "qa/run_manifest.json",
            ],
            "run_manifest_sha256_location": (
                "returned_to_caller_for_canonical_pointer"
            ),
        },
        "command": command,
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "qa_counts": qa_counts,
    }
    _assert_public_text_safe(
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        "run_manifest",
    )
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    path = run_dir / "qa" / "run_manifest.json"
    digest = _atomic_bytes(path, canonical)
    return payload, digest
