"""Read-only independent validation of a published six-area price-spine run.

This module intentionally does not reuse the production parsers, assemblers,
geography assignment, or hard-QA function.  It rebuilds the decisive evidence
directly from trusted source bytes.
"""

from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping, Sequence
from zipfile import BadZipFile, ZipFile

import geopandas as gpd
import numpy as np
from openpyxl import load_workbook
import pandas as pd

from .config import (
    BOUNDARY_AMBIGUITY_METRES,
    CAP_PERIODS,
    COMMON_REFERENCE_REGIONS,
    NUMERIC_ABS_TOLERANCE,
    NUMERIC_REL_TOLERANCE,
    OFGEM_REGIONS,
    PAYMENT_METHODS,
    PRICE_SCENARIOS,
    REPO_ROOT,
    SOURCE_CATALOG_COLUMNS,
)
from .qa import QACheck


DESIGN_RELATIVE = Path(
    "docs/superpowers/specs/"
    "2026-07-26-six-area-price-scenario-and-regional-spine-design.md"
)
PLAN_RELATIVE = Path(
    "docs/superpowers/plans/2026-07-26-six-area-price-spine.md"
)
CATALOG_RELATIVE = Path(
    "materials/fuel_price_work/data/processed/"
    "six_area_price_source_catalog.csv"
)
FOUNDATION_RELATIVE = Path(
    "outputs/epc_data_foundation_v1/run_20260717_03/analytical/"
    "epc_property_master.parquet"
)
CARRIER_RELATIVE = Path(
    "materials/fuel_price_work/data/processed/"
    "epc_main_fuel_price_carrier_crosswalk.csv"
)
GSP_CROSSWALK_RELATIVE = Path(
    "materials/fuel_price_work/data/processed/"
    "gsp_ofgem_region_crosswalk.csv"
)
INDEPENDENT_DNO_NAME_TO_REGION = MappingProxyType(
    {
        "_A": "Eastern",
        "_B": "East Midlands",
        "_C": "London",
        "_D": "N Wales and Mersey",
        "_E": "Midlands",
        "_F": "Northern",
        "_G": "North West",
        "_H": "Southern",
        "_J": "South East",
        "_K": "South Wales",
        "_L": "Southern Western",
        "_M": "Yorkshire",
        "_N": "Southern Scotland",
        "_P": "Northern Scotland",
    }
)
INDEPENDENT_DNO_COMPANY_CODES = frozenset(
    {"UKPN", "NGED", "SPEN", "NPG", "ENWL", "SSEN"}
)
INDEPENDENT_GSP_BNG_MEMBER = (
    "Proj_27700/GSP_regions_27700_20251204.geojson"
)
INDEPENDENT_GSP_FEATURE_COUNT = 353
INDEPENDENT_GSP_OFFNET_LABEL = "Off_NETS(unassigned)"
INDEPENDENT_EPG_PAYMENT_CAPTIONS = MappingProxyType(
    {
        "direct debit (and other payment types)": "Direct Debit",
        "standard credit (paying after usage)": "Standard Credit",
        "prepayment meters": "Prepayment",
    }
)
INDEPENDENT_EPG_RATE_HEADER = (
    "region",
    "electricity: single-rate metering arrangement (p/kwh ex vat)",
    "gas (p/kwh ex vat)",
)
INDEPENDENT_EPG_VAT_MULTIPLIER = 1.05
INDEPENDENT_ANNEX_LEGACY_EXPLICIT = "legacy_explicit"
INDEPENDENT_ANNEX_REVISED_GENERIC = "revised_generic"
INDEPENDENT_ANNEX_REVISED_JULY2026 = "revised_july2026"
INDEPENDENT_ANNEX_BLOCKS = (
    (9, 11, 12, 13, 14, "Other", "Direct Debit"),
    (31, 32, 33, 34, 35, "SC", "Standard Credit"),
    (52, 53, 54, 55, 56, "PPM", "Prepayment"),
)
EXPECTED_FILES = frozenset(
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
        "qa/run_manifest.json",
        "restricted/postcode_ofgem_region_crosswalk.parquet",
        "notes/build_notes.md",
        "notes/validation_notes.md",
    }
)
HASHED_FILES = EXPECTED_FILES - {"qa/run_manifest.json"}
PAIR_NAMES = (
    "regional_price_spine",
    "six_lad_common_price_spine",
    "contextual_cap_period_timeline",
)
REGULATED_SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c")
OFGEM_SCENARIOS = ("S0", "S1", "S2", "S3", "S6a", "S6b", "S6c")
FORBIDDEN_NAME_TOKENS = (
    "address",
    "postcode",
    "uprn",
    "certificate",
    "easting",
    "northing",
    "latitude",
    "longitude",
)
NAME_EXCEPTIONS = {
    "postcode_count",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
}
UK_POSTCODE = re.compile(
    r"(?<![A-Z0-9])(?:GIR[^A-Z0-9]*0AA|"
    r"(?:[A-PR-UWYZ][0-9][0-9]?|"
    r"[A-PR-UWYZ][A-HK-Y][0-9][0-9]?|"
    r"[A-PR-UWYZ][0-9][A-HJKSTUW]|"
    r"[A-PR-UWYZ][A-HK-Y][0-9][ABEHMNPRVWXY])"
    r"[^A-Z0-9]*[0-9][ABD-HJLNP-UW-Z]{2})(?![A-Z0-9])",
    re.IGNORECASE,
)
SOURCE_MANIFEST_COLUMNS = (
    "source_id",
    "path",
    "byte_size",
    "sha256",
    "source_url",
    "retrieved_at_utc",
)
PERSISTED_QA_CHECK_COLUMNS = (
    "check_id",
    "status",
    "scope",
    "actual",
    "expected",
    "tolerance",
    "message",
)
PERSISTED_QA_SUMMARY_COLUMNS = ("status", "count")
PERSISTED_QA_STATUSES = ("PASS", "WARN", "FAIL")
PERSISTED_QA_GLOBAL_TUPLES = frozenset(
    {
        ("boundary_ambiguity_within_100m", "global"),
        ("boundary_flag_distance_contract", "global"),
        ("canonical_source_catalog_acceptance", "global"),
        ("cap_period_contiguity", "global"),
        ("carrier_one_to_one", "global"),
        ("carrier_row_count", "global"),
        ("common_row_count", "global"),
        ("context_row_count", "global"),
        ("dno_gsp_disagreement_beyond_100m", "global"),
        ("dno_gsp_disagreement_flag_contract", "global"),
        ("dno_gsp_disagreement_within_100m", "global"),
        ("geography_counts", "global"),
        ("join_denominator", "global"),
        ("lad_region_qa_property_count", "global"),
        ("lsoa_region_qa_property_count", "global"),
        ("postcode_crosswalk_row_count", "global"),
        ("prices_finite_plausible", "global"),
        ("property_row_count", "global"),
        ("proxy_fallback_rows", "global"),
        ("public_boolean_types", "global"),
        ("public_privacy", "global"),
        ("region_qa_boolean_types", "global"),
        ("regional_keys_complete_unique", "global"),
        ("regional_row_count", "global"),
        ("regulated_property_assignment", "global"),
        ("s4_reconstruction", "global"),
        ("sample_denominators", "global"),
        ("scenario_label_semantics", "global"),
        ("six_lad_weights_and_arithmetic", "global"),
        ("source_presence_and_hash", "global"),
        ("source_schema_period_version_units_vat", "global"),
        ("statistical_boundary_audit_contract", "global"),
        ("unexpected_geometry_supported_lad_region", "global"),
        ("unsupported_no_fallback", "global"),
        ("unsupported_unmatched_region", "global"),
    }
)
PERSISTED_QA_LSOA_MISMATCH_COLUMNS = (
    "onspd_lsoa_overlay_mismatch_flag",
    "foundation_lsoa_onspd_mismatch_flag",
    "foundation_lsoa_overlay_mismatch_flag",
)
PERSISTED_QA_LAD_MISMATCH_COLUMNS = (
    "onspd_lad_overlay_mismatch_flag",
    "foundation_lad_onspd_mismatch_flag",
    "foundation_lad_overlay_mismatch_flag",
)
WEIGHT_SUM_ABS_TOLERANCE = 1e-12
FOUNDATION_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    "postcode_norm",
    "main_fuel",
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
)
REGIONAL_PRICE_COLUMNS = (
    "scenario_family",
    "scenario_id",
    "scenario_label",
    "scenario_role",
    "period_start",
    "period_end",
    "reference_period",
    "ofgem_region",
    "gsp_group",
    "ladcd",
    "lad_weight",
    "price_geography",
    "payment_method",
    "meter_type",
    "fuel",
    "unit_rate_p_per_kwh_inc_vat",
    "standing_p_per_day_inc_vat",
    "oil_p_per_litre_inc_vat",
    "oil_peak_month",
    "oil_peak_month_p_per_litre_inc_vat",
    "benchmark_kwh",
    "raw_vat_status",
    "vat_multiplier",
    "canonical_vat_status",
    "price_currency",
    "unit_rate_unit",
    "standing_charge_unit",
    "oil_price_unit",
    "price_basis",
    "source_file",
    "source_sheet",
    "source_url",
    "source_version",
    "download_date",
    "sha256",
    "parser_fallback_flag",
    "proxy_flag",
    "hybrid_source_flag",
    "notes",
)
CONTEXT_COLUMNS = (
    "period_start",
    "period_end",
    "ofgem_region",
    "price_geography",
    "payment_method",
    "meter_type",
    "fuel",
    "unit_rate_p_per_kwh_inc_vat",
    "standing_p_per_day_inc_vat",
    "benchmark_kwh",
    "raw_vat_status",
    "vat_multiplier",
    "canonical_vat_status",
    "price_currency",
    "unit_rate_unit",
    "standing_charge_unit",
    "price_basis",
    "source_file",
    "source_sheet",
    "source_url",
    "source_version",
    "download_date",
    "sha256",
    "parser_fallback_flag",
    "proxy_flag",
    "hybrid_source_flag",
    "notes",
)
PROPERTY_BRIDGE_COLUMNS = (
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
PROPERTY_BRIDGE_BOOLEAN_COLUMNS = (
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
    "regulated_price_supported_flag",
    "boundary_ambiguity_flag",
    "dno_gsp_disagreement_flag",
    "price_region_required_flag",
)
LEGACY_DIRECTORY_RELATIVES = (
    "outputs/price_spine",
    "outputs/fuel_price_shock_scenarios_v1",
    "outputs/fuel_price_shock_scenarios_v2",
)
LEGACY_FILE_RELATIVES = ("data/all_splits_income_scenarios.xlsx",)
LEGACY_PATH_RELATIVES = (
    *LEGACY_DIRECTORY_RELATIVES,
    *LEGACY_FILE_RELATIVES,
)


def _lexical_repo_relative(trusted_root: Path, candidate: Path) -> str | None:
    """Return a normalized case-folded repository-relative path without I/O."""
    root = Path(os.path.abspath(os.fspath(trusted_root)))
    supplied = Path(candidate)
    absolute = (
        supplied
        if supplied.is_absolute()
        else root / supplied
    )
    absolute = Path(os.path.abspath(os.fspath(absolute)))
    try:
        relative = os.path.relpath(absolute, root)
    except ValueError:
        return None
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return None
    return relative.replace("\\", "/").casefold()


def reject_legacy_price_path(trusted_root: Path, candidate: Path) -> None:
    """Fail closed for every locked legacy path before bytes are inspected."""
    relative = _lexical_repo_relative(trusted_root, candidate)
    if relative is None:
        return
    if any(
        relative == locked or relative.startswith(locked + "/")
        for locked in LEGACY_PATH_RELATIVES
    ):
        raise ValueError(
            f"legacy Westminster price path is forbidden: {relative}"
        )


def _digest(path: Path) -> str:
    value = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _check(
    check_id: str,
    ok: bool,
    *,
    actual: object,
    expected: object,
    message: str,
    tolerance: str = "exact",
) -> QACheck:
    return QACheck(
        check_id=check_id,
        status="PASS" if ok else "FAIL",
        scope="published_run",
        actual=str(actual),
        expected=str(expected),
        tolerance=tolerance,
        message=message,
    )


def _safe_resolve(root: Path, relative: Path) -> Path:
    root = Path(root).resolve()
    candidate = root / relative
    reject_legacy_price_path(root, candidate)
    if candidate.is_symlink():
        raise ValueError("trusted input path must not be a symbolic link")
    resolved = candidate.resolve(strict=True)
    resolved.relative_to(root)
    reject_legacy_price_path(root, resolved)
    if not resolved.is_file():
        raise ValueError("trusted input must be a regular file")
    return resolved


def _normalise_postcode(value: object) -> str:
    return re.sub(r"\s+", "", str(value)).upper()


def _read_catalog(trusted_root: Path) -> pd.DataFrame:
    path = _safe_resolve(trusted_root, CATALOG_RELATIVE)
    catalog = pd.read_csv(path, dtype="string", keep_default_na=False)
    if tuple(catalog.columns) != SOURCE_CATALOG_COLUMNS:
        raise ValueError("trusted source catalog schema differs")
    if catalog.empty or catalog["source_id"].duplicated().any():
        raise ValueError("trusted source catalog IDs are empty or duplicated")
    return catalog


def _trusted_sources(
    trusted_root: Path,
    catalog: pd.DataFrame,
    source_manifest: pd.DataFrame,
) -> tuple[bool, dict[str, Path]]:
    if (
        tuple(source_manifest.columns) != SOURCE_MANIFEST_COLUMNS
        or source_manifest["source_id"].duplicated().any()
        or set(source_manifest["source_id"]) != set(catalog["source_id"])
    ):
        return False, {}
    manifest = source_manifest.set_index("source_id")
    paths: dict[str, Path] = {}
    ok = True
    for row in catalog.itertuples(index=False):
        try:
            relative = Path(str(row.local_relative_path))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("catalog path is not repository relative")
            reject_legacy_price_path(trusted_root, relative)
            path = _safe_resolve(trusted_root, relative)
            accepted_size = int(row.accepted_bytes)
            accepted_hash = str(row.accepted_sha256)
            if accepted_size <= 0 or not re.fullmatch(r"[0-9a-f]{64}", accepted_hash):
                raise ValueError("catalog acceptance is incomplete")
            manifest_row = manifest.loc[row.source_id]
            manifest_path = Path(str(manifest_row["path"]))
            reject_legacy_price_path(trusted_root, manifest_path)
            if manifest_path.is_symlink():
                raise ValueError(
                    "source manifest paths must not be symbolic links"
                )
            manifest_path = manifest_path.resolve(strict=True)
            manifest_path.relative_to(trusted_root)
            reject_legacy_price_path(trusted_root, manifest_path)
            if manifest_path != path:
                raise ValueError(
                    "source manifest path differs from the accepted source"
                )
            observed = _digest(path)
            ok &= (
                int(path.stat().st_size) == accepted_size
                and observed == accepted_hash
                and int(manifest_row["byte_size"]) == accepted_size
                and str(manifest_row["sha256"]) == observed
                and str(manifest_row["source_url"]) == str(row.source_url)
                and str(manifest_row["retrieved_at_utc"])
                == str(row.retrieved_at_utc)
                and bool(re.fullmatch(r"https://\S+", str(row.source_url)))
                and bool(
                    re.fullmatch(
                        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                        str(row.retrieved_at_utc),
                    )
                )
            )
            paths[str(row.source_id)] = path
        except (OSError, TypeError, ValueError, KeyError):
            ok = False
    return bool(ok and len(paths) == len(catalog)), paths


def _published_geography_codes(
    path: Path, code_column: str
) -> frozenset[str]:
    frame = pd.read_csv(
        path,
        usecols=[code_column],
        dtype="string",
        keep_default_na=False,
    )
    codes = frame[code_column].str.strip()
    if frame.empty or codes.eq("").any():
        raise ValueError("published geography codes are incomplete")
    return frozenset(codes)


def _expected_persisted_qa_tuples(
    run_dir: Path, trusted_root: Path
) -> frozenset[tuple[str, str]]:
    """Derive the complete successful-run QA identity contract independently."""
    foundation = pd.read_parquet(
        _safe_resolve(trusted_root, FOUNDATION_RELATIVE),
        columns=["lsoa21cd", "ladcd"],
    )
    lsoa_codes = foundation["lsoa21cd"].astype("string").str.strip()
    lad_codes = foundation["ladcd"].astype("string").str.strip()
    if (
        foundation.empty
        or lsoa_codes.isna().any()
        or lad_codes.isna().any()
        or lsoa_codes.eq("").any()
        or lad_codes.eq("").any()
    ):
        raise ValueError("trusted foundation geography codes are incomplete")
    trusted_lsoas = frozenset(lsoa_codes)
    trusted_lads = frozenset(lad_codes)
    published_lsoas = _published_geography_codes(
        run_dir / "analytical" / "lsoa_price_region_qa.csv",
        "lsoa21cd",
    )
    published_lads = _published_geography_codes(
        run_dir / "analytical" / "lad_price_region_qa.csv",
        "ladcd",
    )
    if (
        published_lsoas != trusted_lsoas
        or published_lads != trusted_lads
    ):
        raise ValueError(
            "published and trusted geography code sets differ"
        )
    dynamic = {
        (
            "statistical_boundary_mismatch",
            f"LSOA:{code}:{column}",
        )
        for code in trusted_lsoas
        for column in PERSISTED_QA_LSOA_MISMATCH_COLUMNS
    }
    dynamic.update(
        {
            (
                "statistical_boundary_mismatch",
                f"LAD:{code}:{column}",
            )
            for code in trusted_lads
            for column in PERSISTED_QA_LAD_MISMATCH_COLUMNS
        }
    )
    return frozenset(PERSISTED_QA_GLOBAL_TUPLES | dynamic)


def _persisted_qa_ok(
    run_dir: Path,
    trusted_root: Path,
    manifest_counts: object,
) -> bool:
    checks = pd.read_csv(
        run_dir / "qa" / "qa_checks.csv",
        dtype="string",
        keep_default_na=False,
    )
    summary = pd.read_csv(
        run_dir / "qa" / "qa_summary.csv",
        dtype="string",
        keep_default_na=False,
    )
    if (
        tuple(checks.columns) != PERSISTED_QA_CHECK_COLUMNS
        or checks.empty
        or checks.duplicated(["check_id", "scope"]).any()
        or checks["check_id"].str.strip().eq("").any()
        or checks["scope"].str.strip().eq("").any()
        or not checks["status"].isin(PERSISTED_QA_STATUSES).all()
        or tuple(summary.columns) != PERSISTED_QA_SUMMARY_COLUMNS
        or summary["status"].tolist() != list(PERSISTED_QA_STATUSES)
        or summary["status"].duplicated().any()
    ):
        return False
    observed_tuples = frozenset(
        zip(
            checks["check_id"].astype(str),
            checks["scope"].astype(str),
        )
    )
    if observed_tuples != _expected_persisted_qa_tuples(
        run_dir, trusted_root
    ):
        return False
    count_text = summary["count"].astype(str)
    if not count_text.str.fullmatch(r"0|[1-9]\d*").all():
        return False
    summary_counts = dict(
        zip(summary["status"], count_text.map(int))
    )
    recomputed = {
        status: int(checks["status"].eq(status).sum())
        for status in PERSISTED_QA_STATUSES
    }
    if (
        not isinstance(manifest_counts, dict)
        or set(manifest_counts) != set(PERSISTED_QA_STATUSES)
        or any(
            type(manifest_counts[status]) is not int
            or manifest_counts[status] < 0
            for status in PERSISTED_QA_STATUSES
        )
    ):
        return False
    return bool(
        recomputed == summary_counts == manifest_counts
        and sum(recomputed.values()) == len(checks)
        and recomputed["FAIL"] == 0
    )


def _tree_and_manifest(
    run_dir: Path,
    trusted_root: Path,
    source_manifest: pd.DataFrame,
) -> tuple[bool, Mapping[str, object] | None]:
    entries = list(run_dir.rglob("*"))
    if any(path.is_symlink() for path in entries):
        return False, None
    present = {
        path.relative_to(run_dir).as_posix()
        for path in entries
        if path.is_file()
    }
    if present != EXPECTED_FILES:
        return False, None
    try:
        manifest_path = run_dir / "qa" / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return False, None
        artifact_hashes = manifest.get("artifact_hashes")
        source_hashes = manifest.get("source_hashes")
        if not isinstance(artifact_hashes, dict) or set(artifact_hashes) != HASHED_FILES:
            return False, manifest
        if "qa/run_manifest.json" in artifact_hashes:
            return False, manifest
        artifacts_ok = all(
            isinstance(expected, str)
            and re.fullmatch(r"[0-9a-f]{64}", expected)
            and _digest(run_dir / relative) == expected
            for relative, expected in artifact_hashes.items()
        )
        expected_sources = {
            str(row.source_id): str(row.sha256)
            for row in source_manifest.itertuples(index=False)
        }
        if run_dir.name.startswith(".tmp_run_"):
            run_id = run_dir.name.removeprefix(".tmp_run_")
        else:
            run_id = run_dir.name.removeprefix("run_")
        identity_ok = (
            (
                run_dir.name.startswith("run_")
                or run_dir.name.startswith(".tmp_run_")
            )
            and bool(run_id)
            and manifest.get("run_id") == run_id
            and source_hashes == expected_sources
        )
        design_ok = (
            manifest.get("design_sha256")
            == _digest(_safe_resolve(trusted_root, DESIGN_RELATIVE))
        )
        plan_ok = (
            manifest.get("plan_sha256")
            == _digest(_safe_resolve(trusted_root, PLAN_RELATIVE))
        )
        qa_ok = _persisted_qa_ok(
            run_dir,
            trusted_root,
            manifest.get("qa_counts"),
        )
        return bool(artifacts_ok and identity_ok and design_ok and plan_ok and qa_ok), manifest
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False, None


def _cell_text(value: object) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _canonical_region(value: object) -> str:
    text = _cell_text(value)
    if text.casefold() == "north wales and mersey":
        return "N Wales and Mersey"
    matches = [region for region in OFGEM_REGIONS if region.casefold() == text.casefold()]
    if len(matches) != 1:
        raise ValueError("unknown official region")
    return matches[0]


def _independent_dno_regions(
    dno: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Canonicalize DNO regions without calling the production adapter."""
    official_fields = ("ID", "Name", "DNO", "Area", "DNO_Full")
    canonical_fields = (
        "ofgem_region",
        "DNO_Region",
        "DNORegion",
        "dno_region",
    )
    official_present = [field for field in official_fields if field in dno.columns]
    canonical_present = [
        field for field in canonical_fields if field in dno.columns
    ]
    if official_present and canonical_present:
        raise ValueError("mixed official and canonical independent DNO schemas")
    if official_present:
        if len(official_present) != len(official_fields):
            raise ValueError("partial official independent DNO schema")
        native_fields = set(dno.columns) - {dno.geometry.name}
        if native_fields != set(official_fields):
            raise ValueError(
                "official independent DNO schema contains unsupported fields"
            )
        groups = dno["Name"].astype("string")
        if groups.duplicated().any():
            raise ValueError("duplicate official independent DNO Name group")
        expected_groups = set(INDEPENDENT_DNO_NAME_TO_REGION)
        if (
            groups.isna().any()
            or groups.eq("").any()
            or not set(groups).issubset(expected_groups)
        ):
            raise ValueError("unknown official independent DNO Name group")
        if set(groups) != expected_groups:
            raise ValueError("missing official independent DNO Name group")
        canonical = groups.map(INDEPENDENT_DNO_NAME_TO_REGION)
    else:
        if len(canonical_present) != 1:
            raise ValueError(
                "DNO must expose exactly one canonical independent DNO field"
            )
        raw = dno[canonical_present[0]].astype("string")
        if raw.isna().any() or raw.str.strip().eq("").any():
            raise ValueError("independent DNO region is null or empty")
        if raw.str.strip().str.upper().isin(
            INDEPENDENT_DNO_COMPANY_CODES
        ).any():
            raise ValueError("independent DNO company codes are not regions")
        canonical = raw.map(_canonical_region)

    if set(canonical) != set(OFGEM_REGIONS):
        raise ValueError(
            "independent DNO does not cover the canonical 14 regions"
        )
    standardized = dno.loc[:, [dno.geometry.name]].copy()
    standardized["ofgem_region"] = canonical
    standardized = standardized.loc[:, ["ofgem_region", dno.geometry.name]]
    if standardized.geometry.name != "geometry":
        standardized = standardized.rename_geometry("geometry")
    dissolved = standardized.dissolve(by="ofgem_region", as_index=False)
    if len(dissolved) != 14:
        raise ValueError("independent DNO must dissolve to exactly 14 regions")
    return dissolved.sort_values("ofgem_region", kind="stable").reset_index(
        drop=True
    )


def _independent_gsp_regions(path: Path) -> gpd.GeoDataFrame:
    """Read and validate the accepted GSP archive without production helpers."""
    try:
        with ZipFile(path, "r") as archive:
            matches = [
                member
                for member in archive.infolist()
                if member.filename == INDEPENDENT_GSP_BNG_MEMBER
                and not member.is_dir()
            ]
            if len(matches) != 1:
                raise ValueError(
                    "independent GSP archive must contain one exact BNG member"
                )
            payload = archive.read(matches[0])
    except ValueError:
        raise
    except (BadZipFile, FileNotFoundError, OSError, RuntimeError) as exc:
        raise ValueError("unable to read independent official GSP archive") from exc
    try:
        regions = gpd.read_file(BytesIO(payload))
    except Exception as exc:
        raise ValueError(
            "unable to read independent official GSP BNG member"
        ) from exc
    if regions.crs is None or regions.crs.to_epsg() != 27700:
        raise ValueError("independent official GSP BNG CRS must be EPSG:27700")
    native_fields = set(regions.columns) - {regions.geometry.name}
    if native_fields != {"GSPs", "GSPGroup"}:
        raise ValueError(
            "independent official GSP schema must contain exactly "
            "GSPs and GSPGroup"
        )
    if len(regions) != INDEPENDENT_GSP_FEATURE_COUNT:
        raise ValueError(
            "independent official GSP archive must contain exactly 353 features"
        )
    geometry = regions.geometry
    if (
        geometry.isna().any()
        or geometry.is_empty.any()
        or (~geometry.is_valid).any()
        or not geometry.geom_type.isin({"Polygon", "MultiPolygon"}).all()
    ):
        raise ValueError("independent official GSP geometry is invalid")
    names = regions["GSPs"].astype("string")
    raw_groups = regions["GSPGroup"].astype("string")
    if names.isna().any() or names.str.strip().eq("").any():
        raise ValueError("independent official GSP name is null or empty")
    offnet_label = names.eq(INDEPENDENT_GSP_OFFNET_LABEL)
    exact_offnet = offnet_label & raw_groups.isna()
    if int(exact_offnet.sum()) != 2:
        raise ValueError(
            "independent archive must contain exactly two independent "
            "official GSP off-net rows"
        )
    if (raw_groups.isna() & ~exact_offnet).any():
        raise ValueError(
            "independent official GSP group is null outside off-net rows"
        )
    regions = regions.loc[~exact_offnet].copy()
    groups = regions["GSPGroup"].astype("string")
    expected_groups = set(INDEPENDENT_DNO_NAME_TO_REGION)
    if (
        not groups.eq(groups.str.strip().str.upper()).all()
        or set(groups) != expected_groups
    ):
        raise ValueError(
            "independent native GSP groups do not match the accepted 14 groups"
        )
    return regions.reset_index(drop=True)


def _canonical_payment(value: object) -> str:
    aliases = {
        "direct debit": "Direct Debit",
        "other": "Direct Debit",
        "other payment method": "Direct Debit",
        "standard credit": "Standard Credit",
        "ppm": "Prepayment",
        "prepayment": "Prepayment",
        "prepayment meter": "Prepayment",
    }
    try:
        return aliases[_cell_text(value).casefold()]
    except KeyError as exc:
        raise ValueError("unknown official payment method") from exc


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("official workbook value is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("official workbook value is not finite")
    return result


def _independent_positive_number(value: object, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{description} is not numeric")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{description} must be positive")
    return number


def _independent_consumption_multiplier(header: object) -> float | None:
    match = re.search(
        r"\bconsumption\s*\((mwh|kwh)\)",
        _cell_text(header),
        flags=re.I,
    )
    if match is None:
        return None
    return 1_000.0 if match.group(1).casefold() == "mwh" else 1.0


def _independent_annex_signature_family(parser_family: str) -> str:
    match = re.fullmatch(
        r"final annex 9 v1\.(\d+)",
        _cell_text(parser_family),
        flags=re.I,
    )
    if match is None:
        raise ValueError("trusted Annex version signature is not exact")
    minor_version = int(match.group(1))
    if 1 <= minor_version <= 7:
        return INDEPENDENT_ANNEX_LEGACY_EXPLICIT
    if 8 <= minor_version <= 9:
        return INDEPENDENT_ANNEX_REVISED_GENERIC
    if minor_version == 10:
        return INDEPENDENT_ANNEX_REVISED_JULY2026
    raise ValueError("trusted Annex version has no accepted signature family")


def _independent_explicit_annex_benchmarks(output) -> dict[str, float]:
    found: dict[str, list[float]] = {"electricity": [], "gas": []}
    for _, key_row, _, benchmark_row, _, suffix, _ in INDEPENDENT_ANNEX_BLOCKS:
        for fuel, column, prefix in (
            ("electricity", 4, "ElecSingle"),
            ("gas", 8, "Gas"),
        ):
            key = _cell_text(output.cell(key_row, column).value)
            key_match = re.fullmatch(
                rf"{prefix}_{suffix}_(\d+)kWh",
                key,
                flags=re.I,
            )
            label = _cell_text(output.cell(benchmark_row, column).value)
            label_match = re.fullmatch(
                r"m \((\d[\d,]*(?:\.\d+)?) kWh\)",
                label,
                flags=re.I,
            )
            if key_match is None or label_match is None:
                raise ValueError(
                    "trusted legacy Annex explicit-kWh benchmark signature "
                    "is incomplete"
                )
            key_value = float(key_match.group(1))
            label_value = float(label_match.group(1).replace(",", ""))
            if (
                not math.isfinite(key_value)
                or not math.isfinite(label_value)
                or key_value <= 0
                or label_value <= 0
                or key_value != label_value
            ):
                raise ValueError(
                    "trusted legacy Annex benchmark key and label disagree"
                )
            found[fuel].append(key_value)

    benchmarks: dict[str, float] = {}
    for fuel, values in found.items():
        if len(values) != len(INDEPENDENT_ANNEX_BLOCKS) or len(set(values)) != 1:
            raise ValueError(
                f"trusted legacy Annex {fuel} benchmark differs across blocks"
            )
        benchmarks[fuel] = values[0]
    return benchmarks


def _independent_annex_benchmarks(
    workbook,
    output,
    parser_family: str,
) -> dict[str, float]:
    signature_family = _independent_annex_signature_family(parser_family)
    required = {
        "Front sheet",
        "1c Consumption adjusted levels",
    }
    if not required.issubset(set(workbook.sheetnames)):
        raise ValueError("trusted Annex workbook signature is incomplete")
    front = workbook["Front sheet"]
    if (
        _cell_text(front["B3"].value).casefold()
        != "annex 9 - levelisation allowance methodology and levelised cap levels"
    ):
        raise ValueError("trusted Annex front-sheet signature is unknown")
    if (
        _cell_text(output["B2"].value).casefold() != "default tariff cap"
        or _cell_text(output["B6"].value) != "28AD Charge Restriction Period:"
        or not _cell_text(output["C6"].value)
    ):
        raise ValueError("trusted Annex output signature is incomplete")

    for (
        heading_row,
        key_row,
        header_row,
        benchmark_row,
        _,
        suffix,
        expected_payment,
    ) in INDEPENDENT_ANNEX_BLOCKS:
        if _canonical_payment(output.cell(heading_row, 2).value) != expected_payment:
            raise ValueError("trusted Annex payment signature is inconsistent")
        if _cell_text(output.cell(key_row, 2).value):
            raise ValueError("trusted Annex key-axis signature is inconsistent")
        for column, expected in (
            (3, f"ElecSingle_{suffix}_Nil"),
            (7, f"Gas_{suffix}_Nil"),
        ):
            if (
                _cell_text(output.cell(key_row, column).value).casefold()
                != expected.casefold()
            ):
                raise ValueError("trusted Annex nil-key signature is inconsistent")
        for column, expected in (
            (2, "Charge Restriction Region"),
            (3, "Electricity: Single-Rate Metering Arrangement"),
            (7, "Gas"),
        ):
            if (
                _cell_text(output.cell(header_row, column).value).casefold()
                != expected.casefold()
            ):
                raise ValueError("trusted Annex header signature is inconsistent")
        for column in (3, 7):
            if (
                _cell_text(output.cell(benchmark_row, column).value).casefold()
                != "nil kwh"
            ):
                raise ValueError("trusted Annex nil-label signature is inconsistent")

        if signature_family in {INDEPENDENT_ANNEX_REVISED_GENERIC, INDEPENDENT_ANNEX_REVISED_JULY2026}:
            for column, expected in (
                (4, f"ElecSingle_{suffix}_Benchmark"),
                (8, f"Gas_{suffix}_Benchmark"),
            ):
                if (
                    _cell_text(output.cell(key_row, column).value).casefold()
                    != expected.casefold()
                ):
                    raise ValueError(
                        "trusted revised Annex benchmark-key signature "
                        "is inconsistent"
                    )
            for column in (4, 8):
                if (
                    _cell_text(
                        output.cell(benchmark_row, column).value
                    ).casefold()
                    != "m (benchmark, kwh)"
                ):
                    raise ValueError(
                        "trusted revised Annex benchmark-label signature "
                        "is inconsistent"
                    )

    consumption = workbook["1c Consumption adjusted levels"]
    if (
        _cell_text(consumption["B6"].value).casefold()
        != "fuel/metering arrangement"
        or _cell_text(consumption["B7"].value).casefold()
        != "electricity: single-rate"
        or _cell_text(consumption["B9"].value).casefold() != "gas"
    ):
        raise ValueError("trusted Annex consumption-axis signature is inconsistent")

    c_header = _cell_text(consumption["C6"].value)
    if signature_family == INDEPENDENT_ANNEX_LEGACY_EXPLICIT:
        if c_header.casefold() != "consumption (mwh)":
            raise ValueError("trusted legacy Annex C-axis signature is inconsistent")
    elif _independent_consumption_multiplier(c_header) is None:
        raise ValueError("trusted revised Annex C-axis benchmark unit is invalid")
    for coordinate in ("C7", "C9"):
        _independent_positive_number(
            consumption[coordinate].value,
            f"trusted Annex {coordinate} consumption benchmark",
        )

    if signature_family == INDEPENDENT_ANNEX_LEGACY_EXPLICIT:
        for coordinate in ("D6", "D7", "D9"):
            if consumption[coordinate].value is not None:
                raise ValueError(
                    "trusted legacy Annex revised-D signature must be absent"
                )
        return _independent_explicit_annex_benchmarks(output)

    effective_column = "E" if signature_family == INDEPENDENT_ANNEX_REVISED_JULY2026 else "D"
    revised_header = _cell_text(consumption[f"{effective_column}6"].value)
    if effective_column == "E" and "july 2026" not in revised_header.casefold():
        raise ValueError("trusted July 2026 benchmark effective date is missing")
    revised_lower = revised_header.casefold()
    revised_multiplier = _independent_consumption_multiplier(revised_header)
    if (
        "revised" not in revised_lower
        or "benchmark" not in revised_lower
        or revised_multiplier is None
    ):
        raise ValueError(
            "trusted revised Annex D-axis benchmark signature is invalid"
        )
    return {
        "electricity": _independent_positive_number(
            consumption[f"{effective_column}7"].value,
            "trusted revised Annex electricity benchmark",
        )
        * revised_multiplier,
        "gas": _independent_positive_number(
            consumption[f"{effective_column}9"].value,
            "trusted revised Annex gas benchmark",
        )
        * revised_multiplier,
    }


def _benchmarks(
    workbook,
    family: str,
    output,
    parser_family: str,
) -> dict[str, float]:
    if family == "dtc":
        electricity = _cell_text(output.cell(13, 4).value)
        gas = _cell_text(output.cell(13, 8).value)
        e_match = re.search(r"([\d,]+)\s*kWh", electricity, flags=re.I)
        g_match = re.search(r"([\d,]+)\s*kWh", gas, flags=re.I)
        if e_match is None or g_match is None:
            raise ValueError("DTC benchmark evidence is absent")
        return {
            "electricity": float(e_match.group(1).replace(",", "")),
            "gas": float(g_match.group(1).replace(",", "")),
        }
    if family == "annex9":
        return _independent_annex_benchmarks(workbook, output, parser_family)
    raise ValueError("trusted workbook benchmark family is unknown")


def _independent_publication_date(value: object, coordinate: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        raw = value.strip()
        formats = (
            (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d"),
            (r"\d{2}/\d{2}/\d{4}", "%d/%m/%Y"),
        )
        for pattern, date_format in formats:
            if re.fullmatch(pattern, raw):
                try:
                    return datetime.strptime(raw, date_format).date()
                except ValueError:
                    break
    raise ValueError(
        f"trusted workbook has an invalid publication date at "
        f"Front sheet!{coordinate}"
    )


def _independent_workbook_version(workbook, parser_family: str) -> str:
    front = workbook["Front sheet"]
    headers = [
        row
        for row in range(1, min(front.max_row, 200) + 1)
        if (
            _cell_text(front.cell(row, 2).value).casefold()
            == "version control"
            or _cell_text(front.cell(row, 3).value).casefold()
            == "date published"
        )
    ]
    if (
        len(headers) != 1
        or _cell_text(front.cell(headers[0], 2).value).casefold()
        != "version control"
        or _cell_text(front.cell(headers[0], 3).value).casefold()
        != "date published"
    ):
        raise ValueError(
            "trusted workbook must contain exactly one paired "
            "Version Control / Date Published header"
        )
    versions: list[tuple[str, date]] = []
    seen_records: set[tuple[str, date]] = set()
    for row in range(headers[0] + 1, min(front.max_row, 200) + 1):
        value = _cell_text(front.cell(row, 2).value)
        published_value = front.cell(row, 3).value
        published_present = bool(_cell_text(published_value))
        if not value and not published_present:
            if versions:
                break
            continue
        if not value:
            raise ValueError(
                "trusted workbook has a publication date without a version "
                f"marker at Front sheet!C{row}"
            )
        if not re.fullmatch(r"v\d+(?:\.\d+)*", value, flags=re.I):
            if value.casefold().startswith("v") or published_present:
                raise ValueError(
                    "trusted workbook has an invalid version marker"
                )
            if versions:
                break
            continue
        if not published_present:
            raise ValueError(
                "trusted workbook version marker has no publication date"
            )
        published = _independent_publication_date(
            published_value,
            f"C{row}",
        )
        record = (value.casefold(), published)
        if record in seen_records:
            raise ValueError(
                "trusted workbook has a duplicate version/publication-date record"
            )
        seen_records.add(record)
        versions.append((value, published))
    if not versions:
        raise ValueError("trusted workbook version history is missing")
    latest_date = max(published for _, published in versions)
    latest = [
        version for version, published in versions if published == latest_date
    ]
    if len(latest) != 1:
        raise ValueError(
            "trusted workbook latest publication date is ambiguous"
        )
    current = latest[0]
    expected = re.search(r"\b(v\d+(?:\.\d+)*)$", parser_family, flags=re.I)
    if expected is None or current.casefold() != expected.group(1).casefold():
        raise ValueError("trusted workbook version differs from accepted catalog")
    return current


def _independent_output_sheet(workbook, family: str) -> str:
    if family == "annex9":
        accepted = ("1a Levelised DTC", "1a levelised DTC")
    elif family == "dtc":
        accepted = ("1a Default tariff cap",)
    else:
        raise ValueError("trusted workbook family is unknown")
    present = tuple(sheet for sheet in accepted if sheet in workbook)
    if len(present) != 1:
        raise ValueError(
            "trusted workbook must contain exactly one accepted output sheet"
        )
    return present[0]


def _complete_context_rows(
    frame: pd.DataFrame,
    *,
    path: Path,
    source_record: object,
    workbook_version: str,
    output_name: str,
    benchmark: Mapping[str, float],
    raw_vat_status: str,
    vat_multiplier: float,
) -> pd.DataFrame:
    completed = frame.copy()
    completed["price_geography"] = completed["ofgem_region"].map(
        lambda value: "GB average" if value == "GB average" else "Ofgem region"
    )
    completed["meter_type"] = completed["fuel"].map(
        {"electricity": "electricity_single_rate", "gas": "gas"}
    )
    completed["benchmark_kwh"] = completed["fuel"].map(benchmark)
    completed["raw_vat_status"] = raw_vat_status
    completed["vat_multiplier"] = vat_multiplier
    completed["canonical_vat_status"] = "inc_vat"
    completed["price_currency"] = "GBP"
    completed["unit_rate_unit"] = "p_per_kwh_inc_vat"
    completed["standing_charge_unit"] = "p_per_day_inc_vat"
    completed["price_basis"] = "official_ofgem_cap"
    completed["source_file"] = path.name
    completed["source_sheet"] = output_name
    completed["source_url"] = str(getattr(source_record, "source_url"))
    completed["source_version"] = workbook_version
    completed["download_date"] = str(
        getattr(source_record, "retrieved_at_utc")
    ).split("T", 1)[0]
    completed["sha256"] = str(getattr(source_record, "accepted_sha256"))
    completed["parser_fallback_flag"] = False
    completed["proxy_flag"] = False
    completed["hybrid_source_flag"] = False
    completed["notes"] = ""
    return completed.loc[:, list(CONTEXT_COLUMNS)]


def _workbook_rows(
    path: Path,
    *,
    period_start: str,
    period_end: str,
    parser_family: str,
    source_record: object | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    family = "annex9" if "annex 9" in parser_family.casefold() else "dtc"
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        output_name = _independent_output_sheet(workbook, family)
        output = workbook[output_name]
        evidence = _cell_text(output["B3"].value).casefold()
        if "excluding vat" in evidence:
            multiplier = 1.05
        elif "including vat" in evidence:
            multiplier = 1.0
        else:
            raise ValueError("official VAT evidence is ambiguous")
        workbook_version = (
            _independent_workbook_version(workbook, parser_family)
            if source_record is not None
            else ""
        )
        benchmark = _benchmarks(
            workbook,
            family,
            output,
            parser_family,
        )
        regional_records: list[dict[str, object]] = []
        gb_records: list[dict[str, object]] = []
        raw_blocks: list[
            tuple[str, dict[str, list[tuple[str, float, float]]]]
        ] = []
        published_gb_blocks: list[bool] = []
        for heading, first in ((9, 14), (31, 35), (52, 56)):
            payment = _canonical_payment(output.cell(heading, 2).value)
            raw_by_fuel: dict[str, list[tuple[str, float, float]]] = {
                "electricity": [],
                "gas": [],
            }
            for offset in range(14):
                row_number = first + offset
                region = _canonical_region(output.cell(row_number, 2).value)
                for fuel, nil_column, benchmark_column in (
                    ("electricity", 3, 4),
                    ("gas", 7, 8),
                ):
                    nil_value = _number(output.cell(row_number, nil_column).value)
                    cap_value = _number(
                        output.cell(row_number, benchmark_column).value
                    )
                    raw_by_fuel[fuel].append((region, nil_value, cap_value))
                    regional_records.append(
                        {
                            "period_start": period_start,
                            "period_end": period_end,
                            "ofgem_region": region,
                            "payment_method": payment,
                            "fuel": fuel,
                            "unit_rate_p_per_kwh_inc_vat": (
                                (cap_value - nil_value)
                                * 100.0
                                / benchmark[fuel]
                                * multiplier
                            ),
                            "standing_p_per_day_inc_vat": (
                                nil_value * 100.0 / 365.0 * multiplier
                            ),
                        }
                    )
            raw_blocks.append((payment, raw_by_fuel))
            gb_row = first + 14
            label = _cell_text(output.cell(gb_row, 2).value).casefold()
            published = label.startswith("gb average")
            published_gb_blocks.append(published)
            if published:
                for fuel, nil_column, benchmark_column in (
                    ("electricity", 3, 4),
                    ("gas", 7, 8),
                ):
                    nil_value = _number(output.cell(gb_row, nil_column).value)
                    cap_value = _number(
                        output.cell(gb_row, benchmark_column).value
                    )
                    gb_records.append(
                        {
                            "period_start": period_start,
                            "period_end": period_end,
                            "ofgem_region": "GB average",
                            "payment_method": payment,
                            "fuel": fuel,
                            "unit_rate_p_per_kwh_inc_vat": (
                                (cap_value - nil_value)
                                * 100.0
                                / benchmark[fuel]
                                * multiplier
                            ),
                            "standing_p_per_day_inc_vat": (
                                nil_value * 100.0 / 365.0 * multiplier
                            ),
                        }
                    )
        if any(published_gb_blocks) and not all(published_gb_blocks):
            raise ValueError(
                "partial published GB-average coverage is not an accepted mode"
            )
        if not any(published_gb_blocks):
            formula_workbook = load_workbook(
                path, read_only=True, data_only=False
            )
            try:
                weights = _official_aggregation_weights(
                    formula_workbook, workbook
                )
            finally:
                formula_workbook.close()
            for payment, raw_by_fuel in raw_blocks:
                for fuel, raw_values in raw_by_fuel.items():
                    nil_value = math.fsum(
                        weights[region] * nil_cap
                        for region, nil_cap, _ in raw_values
                    )
                    cap_value = math.fsum(
                        weights[region] * benchmark_cap
                        for region, _, benchmark_cap in raw_values
                    )
                    gb_records.append(
                        {
                            "period_start": period_start,
                            "period_end": period_end,
                            "ofgem_region": "GB average",
                            "payment_method": payment,
                            "fuel": fuel,
                            "unit_rate_p_per_kwh_inc_vat": (
                                (cap_value - nil_value)
                                * 100.0
                                / benchmark[fuel]
                                * multiplier
                            ),
                            "standing_p_per_day_inc_vat": (
                                nil_value * 100.0 / 365.0 * multiplier
                            ),
                        }
                    )
        regional = pd.DataFrame(regional_records)
        gb = pd.DataFrame(gb_records)
        regional_key = ("ofgem_region", "payment_method", "fuel")
        expected_regional_keys = {
            (region, payment, fuel)
            for region in OFGEM_REGIONS
            for payment in PAYMENT_METHODS
            for fuel in ("electricity", "gas")
        }
        expected_gb_keys = {
            ("GB average", payment, fuel)
            for payment in PAYMENT_METHODS
            for fuel in ("electricity", "gas")
        }
        if (
            len(regional) != 84
            or regional.duplicated(list(regional_key)).any()
            or set(
                regional.loc[:, regional_key].itertuples(
                    index=False, name=None
                )
            )
            != expected_regional_keys
            or len(gb) != 6
            or gb.duplicated(list(regional_key)).any()
            or set(
                gb.loc[:, regional_key].itertuples(index=False, name=None)
            )
            != expected_gb_keys
        ):
            raise ValueError(
                "official workbook regional or GB key space is incomplete"
            )
        if source_record is not None:
            regional = _complete_context_rows(
                regional,
                path=path,
                source_record=source_record,
                workbook_version=workbook_version,
                output_name=output_name,
                benchmark=benchmark,
                raw_vat_status=(
                    "ex_vat" if multiplier == 1.05 else "inc_vat"
                ),
                vat_multiplier=multiplier,
            )
            gb = _complete_context_rows(
                gb,
                path=path,
                source_record=source_record,
                workbook_version=workbook_version,
                output_name=output_name,
                benchmark=benchmark,
                raw_vat_status=(
                    "ex_vat" if multiplier == 1.05 else "inc_vat"
                ),
                vat_multiplier=multiplier,
            )
        return regional, gb
    finally:
        workbook.close()


def _parser_family_contract_ok(locked: str, accepted: str) -> bool:
    locked_has_version = re.search(
        r"\bv\d+(?:\.\d+)*$", locked, flags=re.I
    )
    if locked_has_version:
        return accepted == locked
    return bool(
        re.fullmatch(
            rf"{re.escape(locked)} v\d+(?:\.\d+)*",
            accepted,
        )
    )


def _official_aggregation_weights(
    formula_workbook, value_workbook
) -> dict[str, float]:
    """Read only Task 3's complete, signed official-weight fallback mode."""
    sheet_name = "Official GB aggregation weights"
    if sheet_name not in value_workbook or sheet_name not in formula_workbook:
        raise ValueError(
            "official aggregation weights are required when GB rows are absent"
        )
    formula = formula_workbook[sheet_name]
    values = value_workbook[sheet_name]
    signature = {
        "A1": "Official Ofgem GB aggregation weights",
        "A2": "Charge Restriction Region",
        "B2": "Aggregation weight",
    }
    for coordinate, expected in signature.items():
        if _cell_text(values[coordinate].value).casefold() != expected.casefold():
            raise ValueError(
                "official aggregation weight table has an invalid signature"
            )
    weights: dict[str, float] = {}
    for row in range(3, max(formula.max_row, values.max_row) + 1):
        value_region = _cell_text(values.cell(row, 1).value)
        formula_region = _cell_text(formula.cell(row, 1).value)
        formula_weight = formula.cell(row, 2).value
        value_weight = values.cell(row, 2).value
        if (
            not value_region
            and not formula_region
            and formula_weight is None
            and value_weight is None
        ):
            continue
        try:
            region = _canonical_region(value_region)
        except ValueError as exc:
            raise ValueError(
                "official aggregation weights contain an unknown region"
            ) from exc
        if region in weights:
            raise ValueError(
                "official aggregation weights contain a duplicate region"
            )
        if (
            isinstance(formula_weight, str)
            and formula_weight.startswith("=")
            and value_weight is None
        ):
            raise ValueError(
                "official aggregation weight formula has no cached value"
            )
        weight = _number(value_weight)
        if weight <= 0:
            raise ValueError(
                "official aggregation weights must be positive"
            )
        weights[region] = weight
    if set(weights) != set(OFGEM_REGIONS):
        raise ValueError(
            "official aggregation weights must contain every region exactly once"
        )
    total = math.fsum(weights.values())
    if not math.isclose(
        total,
        1.0,
        rel_tol=0.0,
        abs_tol=WEIGHT_SUM_ABS_TOLERANCE,
    ):
        raise ValueError("official aggregation weights must sum to one")
    return weights


def _rebuild_ofgem(
    catalog: pd.DataFrame, paths: Mapping[str, Path]
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    scenarios_by_period = {
        (scenario.period_start, scenario.period_end): scenario.scenario_id
        for scenario in PRICE_SCENARIOS
        if scenario.scenario_id in OFGEM_SCENARIOS
    }
    by_scenario: dict[str, pd.DataFrame] = {}
    context_parts: list[pd.DataFrame] = []
    ofgem_rows = catalog.loc[catalog["source_family"].eq("ofgem_cap")]
    period_key = ("period_start", "period_end")
    observed_dates = set(
        ofgem_rows.loc[:, period_key].itertuples(index=False, name=None)
    )
    expected_by_dates = {
        (period.period_start, period.period_end): period.parser_family
        for period in CAP_PERIODS
    }
    if (
        len(ofgem_rows) != len(CAP_PERIODS)
        or ofgem_rows.duplicated(list(period_key)).any()
        or observed_dates != set(expected_by_dates)
    ):
        raise ValueError("trusted Ofgem catalog differs from the locked cap contract")
    for row in ofgem_rows.itertuples(index=False):
        locked_family = expected_by_dates[
            (str(row.period_start), str(row.period_end))
        ]
        accepted_family = str(row.parser_family)
        if not _parser_family_contract_ok(locked_family, accepted_family):
            raise ValueError(
                "trusted Ofgem parser family differs from the locked cap contract"
            )
    for row in ofgem_rows.itertuples(index=False):
        regional, gb = _workbook_rows(
            paths[str(row.source_id)],
            period_start=str(row.period_start),
            period_end=str(row.period_end),
            parser_family=str(row.parser_family),
            source_record=row,
        )
        scenario_id = scenarios_by_period.get(
            (str(row.period_start), str(row.period_end))
        )
        if scenario_id is not None:
            regional["scenario_id"] = scenario_id
            by_scenario[scenario_id] = regional
        context_parts.append(
            gb.loc[gb["payment_method"].eq("Direct Debit")].copy()
        )
    if set(by_scenario) != set(OFGEM_SCENARIOS):
        raise ValueError("trusted Ofgem scenario coverage is incomplete")
    return by_scenario, pd.concat(context_parts, ignore_index=True)


class _RatesParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.visible_text: list[str] = []
        self.heading: list[str] | None = None
        self.caption: list[str] | None = None
        self.cell: list[str] | None = None
        self.row: list[str] | None = None
        self.table: list[list[str]] | None = None
        self.tables: list[tuple[str, str, list[list[str]]]] = []
        self._last_heading_text = ""
        self._table_heading_text = ""
        self._caption_text = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        lowered = tag.casefold()
        if lowered == "table":
            self.table = []
            self._table_heading_text = self._last_heading_text
            self._caption_text = ""
        elif lowered in {"h2", "h3", "h4"} and self.table is None:
            self.heading = []
        elif lowered == "caption" and self.table is not None:
            self.caption = []
        elif lowered == "tr" and self.table is not None:
            self.row = []
        elif lowered in {"td", "th"} and self.row is not None:
            self.cell = []

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if text:
            self.visible_text.append(text)
            if self.heading is not None:
                self.heading.append(text)
            if self.caption is not None:
                self.caption.append(text)
            if self.cell is not None:
                self.cell.append(text)

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.casefold()
        if lowered in {"h2", "h3", "h4"} and self.heading is not None:
            self._last_heading_text = " ".join(self.heading)
            self.heading = None
        elif lowered == "caption" and self.caption is not None:
            self._caption_text = " ".join(self.caption)
            self.caption = None
        elif lowered in {"td", "th"} and self.cell is not None:
            if self.row is not None:
                self.row.append(" ".join(self.cell))
            self.cell = None
        elif lowered == "tr" and self.row is not None:
            if self.table is not None and self.row:
                self.table.append(self.row)
            self.row = None
        elif lowered == "table" and self.table is not None:
            self.tables.append(
                (self._table_heading_text, self._caption_text, self.table)
            )
            self.table = None


def _epg_positive_finite_rate(value: object) -> float:
    try:
        result = float(_cell_text(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "trusted EPG unit rates must be positive finite numbers"
        ) from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError("trusted EPG unit rates must be positive finite numbers")
    return result


def _epg_rows(path: Path) -> pd.DataFrame:
    parser = _RatesParser()
    try:
        parser.feed(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError("trusted EPG HTML snapshot is unreadable") from exc
    if len(parser.tables) != 3:
        raise ValueError("trusted EPG HTML must contain exactly three rate tables")

    visible = " ".join(parser.visible_text).casefold()
    ex_vat = bool(
        re.search(r"\b(?:excluding|exclude(?:s|d)?|ex)\s+vat\b", visible)
    )
    inc_vat = bool(
        re.search(r"\b(?:including|include(?:s|d)?)\s+vat\b", visible)
    )
    if not ex_vat or inc_vat:
        raise ValueError("trusted EPG VAT evidence must be uniquely ex-VAT")
    if "1 october" not in visible or "31 december 2022" not in visible:
        raise ValueError("trusted EPG locked period evidence is missing")

    source_records: list[dict[str, object]] = []
    seen_payments: set[str] = set()
    for table_number, (heading, caption, table) in enumerate(
        parser.tables, start=1
    ):
        label = caption if _cell_text(caption) else heading
        payment = INDEPENDENT_EPG_PAYMENT_CAPTIONS.get(
            _cell_text(label).casefold()
        )
        if payment is None or payment not in PAYMENT_METHODS:
            raise ValueError(
                f"trusted EPG table {table_number} has an unknown caption signature"
            )
        if payment in seen_payments:
            raise ValueError("trusted EPG HTML contains a duplicate payment table")
        seen_payments.add(payment)
        if not table:
            raise ValueError("trusted EPG rate table is empty")
        header = tuple(_cell_text(value).casefold() for value in table[0])
        if header != INDEPENDENT_EPG_RATE_HEADER:
            raise ValueError("trusted EPG table has an unknown column signature")
        rows = table[1:]
        if len(rows) != len(OFGEM_REGIONS):
            raise ValueError(
                "trusted EPG table must contain exactly 14 regional rows"
            )

        table_regions: list[str] = []
        for row in rows:
            if len(row) != 3:
                raise ValueError(
                    "trusted EPG table rows must contain exactly three cells"
                )
            region = _canonical_region(row[0])
            table_regions.append(region)
            source_records.append(
                {
                    "ofgem_region": region,
                    "payment_method": payment,
                    "electricity": _epg_positive_finite_rate(row[1]),
                    "gas": _epg_positive_finite_rate(row[2]),
                }
            )
        if (
            len(set(table_regions)) != len(table_regions)
            or set(table_regions) != set(OFGEM_REGIONS)
        ):
            raise ValueError(
                "trusted EPG table region keys are incomplete or duplicated"
            )

    if seen_payments != set(PAYMENT_METHODS):
        raise ValueError("trusted EPG payment-table keys are incomplete")
    expected_source_keys = {
        (region, payment)
        for region in OFGEM_REGIONS
        for payment in PAYMENT_METHODS
    }
    observed_source_keys = [
        (str(record["ofgem_region"]), str(record["payment_method"]))
        for record in source_records
    ]
    if (
        len(source_records) != 42
        or len(set(observed_source_keys)) != len(observed_source_keys)
        or set(observed_source_keys) != expected_source_keys
    ):
        raise ValueError(
            "trusted EPG source keys must be exactly complete and unique"
        )

    records: list[dict[str, object]] = []
    for record in source_records:
        for fuel in ("electricity", "gas"):
            inc_vat_rate = (
                float(record[fuel]) * INDEPENDENT_EPG_VAT_MULTIPLIER
            )
            if not math.isfinite(inc_vat_rate) or inc_vat_rate <= 0:
                raise ValueError(
                    "trusted EPG unit rates must be positive finite numbers"
                )
            records.append(
                {
                    "scenario_id": "S4",
                    "ofgem_region": record["ofgem_region"],
                    "payment_method": record["payment_method"],
                    "fuel": fuel,
                    "unit_rate_p_per_kwh_inc_vat": inc_vat_rate,
                }
            )
    result = pd.DataFrame(records)
    expected_fuel_keys = {
        (region, payment, fuel)
        for region in OFGEM_REGIONS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    observed_fuel_keys = list(
        zip(
            result["ofgem_region"],
            result["payment_method"],
            result["fuel"],
        )
    )
    if (
        len(result) != 84
        or len(set(observed_fuel_keys)) != len(observed_fuel_keys)
        or set(observed_fuel_keys) != expected_fuel_keys
    ):
        raise ValueError(
            "trusted EPG fuel keys must be exactly complete and unique"
        )
    return result


def _oil_values(
    path: Path,
) -> tuple[dict[str, tuple[float, object, float]], str, float]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["4.1.1"]
        evidence_sheet = workbook["4.1.3"]
        vat_evidence = " ".join(
            _cell_text(cell.value)
            for row in evidence_sheet.iter_rows()
            for cell in row
            if isinstance(cell.value, str) and "vat" in cell.value.casefold()
        ).casefold()
        ex_vat = bool(
            re.search(
                r"\b(?:excluding|exclude(?:s|d)?|ex)\s+vat\b",
                vat_evidence,
            )
        )
        inc_vat = bool(
            re.search(
                r"\b(?:including|include(?:s|d)?)\s+vat\b",
                vat_evidence,
            )
        )
        if ex_vat or not inc_vat:
            raise ValueError("trusted oil VAT evidence is not uniquely inc-VAT")
        raw_vat_status = "inc_vat"
        vat_multiplier = 1.0
        header_row = next(
            row
            for row in range(1, sheet.max_row + 1)
            if _cell_text(sheet.cell(row, 1).value).casefold() == "year"
            and _cell_text(sheet.cell(row, 2).value).casefold() == "month"
        )
        oil_columns = [
            column
            for column in range(3, sheet.max_column + 1)
            if "standard grade burning oil"
            in _cell_text(sheet.cell(header_row, column).value).casefold()
        ]
        if len(oil_columns) != 1:
            raise ValueError("trusted oil column is ambiguous")
        month_numbers = {
            name: number
            for number, name in enumerate(
                (
                    "january",
                    "february",
                    "march",
                    "april",
                    "may",
                    "june",
                    "july",
                    "august",
                    "september",
                    "october",
                    "november",
                    "december",
                ),
                start=1,
            )
        }
        monthly = {}
        for row in range(header_row + 1, sheet.max_row + 1):
            if sheet.cell(row, 1).value is None:
                continue
            year = int(_number(sheet.cell(row, 1).value))
            raw_month = sheet.cell(row, 2).value
            if isinstance(raw_month, (date, datetime)):
                if raw_month.year != year:
                    raise ValueError(
                        "trusted oil Month date year conflicts with Year column"
                    )
                month = raw_month.month
            else:
                month_label = _cell_text(raw_month).casefold()
                if month_label not in month_numbers:
                    raise ValueError("trusted oil month label is ambiguous")
                month = month_numbers[month_label]
            monthly[f"{year:04d}-{month:02d}-01"] = _number(
                sheet.cell(row, oil_columns[0]).value
            )
    finally:
        workbook.close()
    result = {}
    for scenario_id in ("S0-oil", "S5"):
        scenario = next(
            item for item in PRICE_SCENARIOS if item.scenario_id == scenario_id
        )
        months = [
            date.strftime("%Y-%m-01")
            for date in pd.date_range(
                scenario.period_start, scenario.period_end, freq="MS"
            )
        ]
        values = [monthly[month] for month in months]
        peak_value = max(values)
        peak_month = min(
            month
            for value, month in zip(values, months)
            if value == peak_value
        )
        result[scenario_id] = (
            math.fsum(values) / len(values),
            peak_month if scenario_id == "S5" else pd.NA,
            peak_value if scenario_id == "S5" else float("nan"),
        )
    return result, raw_vat_status, vat_multiplier


def _numeric_equal(left: object, right: object) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    try:
        return math.isclose(
            float(left),
            float(right),
            rel_tol=NUMERIC_REL_TOLERANCE,
            abs_tol=NUMERIC_ABS_TOLERANCE,
        )
    except (TypeError, ValueError):
        return False


def _compare_values(
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: Sequence[str],
    values: Sequence[str],
) -> bool:
    if observed.duplicated(list(keys)).any() or expected.duplicated(list(keys)).any():
        return False
    left = observed.loc[:, [*keys, *values]].copy()
    right = expected.loc[:, [*keys, *values]].copy()
    merged = left.merge(
        right,
        on=list(keys),
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_observed", "_expected"),
    )
    if len(merged) != len(left) or len(merged) != len(right):
        return False
    if not merged["_merge"].eq("both").all():
        return False
    return all(
        all(
            _numeric_equal(observed_value, expected_value)
            for observed_value, expected_value in zip(
                merged[f"{column}_observed"],
                merged[f"{column}_expected"],
            )
        )
        for column in values
    )


def _scenario_contract_ok(
    observed: pd.DataFrame,
    scenario_ids: Sequence[str],
    *,
    scenario_family: str,
) -> bool:
    required = {
        "scenario_id",
        "scenario_family",
        "scenario_label",
        "scenario_role",
        "period_start",
        "period_end",
        "reference_period",
    }
    if not required.issubset(observed.columns):
        return False
    if set(observed["scenario_id"].astype(str)) != set(scenario_ids):
        return False
    lookup = {
        scenario.scenario_id: scenario
        for scenario in PRICE_SCENARIOS
        if scenario.scenario_id in scenario_ids
    }
    if set(lookup) != set(scenario_ids):
        return False
    for scenario_id in scenario_ids:
        scenario = lookup[scenario_id]
        selected = observed.loc[observed["scenario_id"].eq(scenario_id)]
        expected = {
            "scenario_family": scenario_family,
            "scenario_label": scenario.label,
            "scenario_role": scenario.role,
            "period_start": scenario.period_start,
            "period_end": scenario.period_end,
            "reference_period": (
                f"{scenario.period_start}/{scenario.period_end}"
            ),
        }
        for column, value in expected.items():
            if not selected[column].astype("string").eq(str(value)).all():
                return False
    return True


def _oil_contract_ok(
    observed: pd.DataFrame,
    rebuilt: Mapping[str, tuple[float, object, float]],
    *,
    source_record: object,
    source_path: Path,
    raw_vat_status: str,
    vat_multiplier: float,
) -> bool:
    if (
        len(observed) != 2
        or observed["scenario_id"].duplicated().any()
        or set(observed["scenario_id"]) != {"S0-oil", "S5"}
    ):
        return False
    scenarios = {
        scenario.scenario_id: scenario
        for scenario in PRICE_SCENARIOS
        if scenario.scenario_id in {"S0-oil", "S5"}
    }
    records: list[dict[str, object]] = []
    for scenario_id in ("S0-oil", "S5"):
        scenario = scenarios[scenario_id]
        mean, peak_month, peak_value = rebuilt[scenario_id]
        record = {column: pd.NA for column in REGIONAL_PRICE_COLUMNS}
        record.update(
            {
                "scenario_family": "heating_oil",
                "scenario_id": scenario_id,
                "scenario_label": scenario.label,
                "scenario_role": scenario.role,
                "period_start": scenario.period_start,
                "period_end": scenario.period_end,
                "reference_period": (
                    f"{scenario.period_start}/{scenario.period_end}"
                ),
                "fuel": "heating_oil",
                "oil_p_per_litre_inc_vat": mean,
                "oil_peak_month": peak_month,
                "oil_peak_month_p_per_litre_inc_vat": peak_value,
                "raw_vat_status": raw_vat_status,
                "vat_multiplier": vat_multiplier,
                "canonical_vat_status": "inc_vat",
                "price_currency": "GBP",
                "oil_price_unit": "p_per_litre_inc_vat",
                "price_basis": (
                    "official_desnz_monthly_standard_grade_burning_oil"
                ),
                "source_file": source_path.name,
                "source_sheet": "4.1.1",
                "source_url": str(getattr(source_record, "source_url")),
                "source_version": "DESNZ petroleum table 4.1.1",
                "sha256": str(getattr(source_record, "accepted_sha256")),
                "parser_fallback_flag": False,
                "proxy_flag": False,
                "hybrid_source_flag": False,
                "notes": "",
            }
        )
        records.append(record)
    expected = pd.DataFrame(records, columns=REGIONAL_PRICE_COLUMNS)
    numeric = (
        "lad_weight",
        "unit_rate_p_per_kwh_inc_vat",
        "standing_p_per_day_inc_vat",
        "oil_p_per_litre_inc_vat",
        "oil_peak_month_p_per_litre_inc_vat",
        "benchmark_kwh",
        "vat_multiplier",
    )
    booleans = (
        "parser_fallback_flag",
        "proxy_flag",
        "hybrid_source_flag",
    )
    text = tuple(
        column
        for column in REGIONAL_PRICE_COLUMNS
        if column not in {"scenario_id", *numeric, *booleans}
    )
    return bool(
        _compare_values(
            observed,
            expected,
            keys=("scenario_id",),
            values=numeric,
        )
        and _compare_text(
            observed,
            expected,
            keys=("scenario_id",),
            values=text,
        )
        and _strict_boolean_columns_equal(
            observed,
            expected,
            keys=("scenario_id",),
            columns=booleans,
        )
    )


def _regional_checks(
    run_dir: Path,
    catalog: pd.DataFrame,
    paths: Mapping[str, Path],
) -> tuple[bool, bool, bool, pd.DataFrame]:
    published = pd.read_parquet(
        run_dir / "analytical" / "regional_price_spine.parquet"
    )
    schema_ok = tuple(published.columns) == REGIONAL_PRICE_COLUMNS
    by_scenario, context = _rebuild_ofgem(catalog, paths)
    expected = pd.concat(by_scenario.values(), ignore_index=True)
    regulated = published.loc[
        published["scenario_id"].isin(OFGEM_SCENARIOS)
    ]
    regional_ok = (
        schema_ok
        and
        len(regulated) == 7 * 84
        and _scenario_contract_ok(
            regulated,
            OFGEM_SCENARIOS,
            scenario_family="regulated_tariff",
        )
        and _compare_values(
            regulated,
            expected,
            keys=("scenario_id", "ofgem_region", "payment_method", "fuel"),
            values=(
                "unit_rate_p_per_kwh_inc_vat",
                "standing_p_per_day_inc_vat",
            ),
        )
    )
    s3 = by_scenario["S3"].drop(columns="scenario_id")
    epg_catalog = catalog.loc[catalog["source_family"].eq("govuk_epg")]
    if len(epg_catalog) != 1:
        raise ValueError("trusted EPG source is not unique")
    epg = _epg_rows(paths[str(epg_catalog.iloc[0]["source_id"])])
    expected_s4 = epg.merge(
        s3[
            [
                "ofgem_region",
                "payment_method",
                "fuel",
                "standing_p_per_day_inc_vat",
            ]
        ],
        on=["ofgem_region", "payment_method", "fuel"],
        validate="one_to_one",
    )
    s4 = published.loc[published["scenario_id"].eq("S4")]
    s4_ok = (
        schema_ok
        and
        len(s4) == 84
        and _scenario_contract_ok(
            s4,
            ("S4",),
            scenario_family="regulated_tariff",
        )
        and _compare_values(
            s4,
            expected_s4,
            keys=("ofgem_region", "payment_method", "fuel"),
            values=(
                "unit_rate_p_per_kwh_inc_vat",
                "standing_p_per_day_inc_vat",
            ),
        )
    )
    oil_catalog = catalog.loc[catalog["source_family"].eq("desnz_oil")]
    if len(oil_catalog) != 1:
        raise ValueError("trusted oil source is not unique")
    oil_record = next(oil_catalog.itertuples(index=False))
    oil_path = paths[str(oil_record.source_id)]
    oil_expected, raw_vat_status, vat_multiplier = _oil_values(oil_path)
    oil = published.loc[published["scenario_id"].isin(("S0-oil", "S5"))]
    oil_ok = (
        schema_ok
        and _scenario_contract_ok(
            oil,
            ("S0-oil", "S5"),
            scenario_family="heating_oil",
        )
        and _oil_contract_ok(
            oil,
            oil_expected,
            source_record=oil_record,
            source_path=oil_path,
            raw_vat_status=raw_vat_status,
            vat_multiplier=vat_multiplier,
        )
    )
    return regional_ok, s4_ok, bool(oil_ok), context


def _common_ok(run_dir: Path) -> bool:
    regional = pd.read_parquet(
        run_dir / "analytical" / "regional_price_spine.parquet"
    )
    common = pd.read_parquet(
        run_dir / "analytical" / "six_lad_common_price_spine.parquet"
    )
    if len(common) != 336:
        return False
    contributions = common.loc[common["row_role"].eq("lad_contribution")]
    aggregates = common.loc[common["row_role"].eq("common_reference")]
    if len(contributions) != 288 or len(aggregates) != 48:
        return False
    contribution_key = ("scenario_id", "payment_method", "fuel", "ladcd")
    aggregate_key = ("scenario_id", "payment_method", "fuel")
    expected_contribution_keys = {
        (scenario_id, payment, fuel, ladcd)
        for scenario_id in REGULATED_SCENARIOS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
        for ladcd in COMMON_REFERENCE_REGIONS
    }
    expected_aggregate_keys = {
        (scenario_id, payment, fuel)
        for scenario_id in REGULATED_SCENARIOS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    if (
        contributions.duplicated(list(contribution_key)).any()
        or aggregates.duplicated(list(aggregate_key)).any()
        or set(
            contributions.loc[:, contribution_key].itertuples(
                index=False, name=None
            )
        )
        != expected_contribution_keys
        or set(
            aggregates.loc[:, aggregate_key].itertuples(
                index=False, name=None
            )
        )
        != expected_aggregate_keys
    ):
        return False
    regional_lookup = regional.set_index(
        ["scenario_id", "ofgem_region", "payment_method", "fuel"],
        verify_integrity=True,
    )
    ok = True
    for row in contributions.itertuples(index=False):
        expected_region = COMMON_REFERENCE_REGIONS.get(row.ladcd)
        if expected_region != row.contribution_region or expected_region != row.ofgem_region:
            ok = False
            continue
        source = regional_lookup.loc[
            (row.scenario_id, expected_region, row.payment_method, row.fuel)
        ]
        ok &= (
            _numeric_equal(row.lad_weight, 1 / 6)
            and _numeric_equal(
                row.unit_rate_p_per_kwh_inc_vat,
                source["unit_rate_p_per_kwh_inc_vat"],
            )
            and _numeric_equal(
                row.standing_p_per_day_inc_vat,
                source["standing_p_per_day_inc_vat"],
            )
            and _numeric_equal(
                row.weighted_unit_rate,
                source["unit_rate_p_per_kwh_inc_vat"] / 6,
            )
            and _numeric_equal(
                row.weighted_standing_charge,
                source["standing_p_per_day_inc_vat"] / 6,
            )
        )
    for row in aggregates.itertuples(index=False):
        selected = contributions.loc[
            contributions["scenario_id"].eq(row.scenario_id)
            & contributions["payment_method"].eq(row.payment_method)
            & contributions["fuel"].eq(row.fuel)
        ]
        ok &= (
            len(selected) == 6
            and _numeric_equal(
                row.unit_rate_p_per_kwh_inc_vat,
                math.fsum(selected["weighted_unit_rate"]),
            )
            and _numeric_equal(
                row.standing_p_per_day_inc_vat,
                math.fsum(selected["weighted_standing_charge"]),
            )
        )
    return bool(ok)


def _timeline_ok(run_dir: Path, expected: pd.DataFrame) -> bool:
    observed = pd.read_parquet(
        run_dir / "analytical" / "contextual_cap_period_timeline.parquet"
    )
    key = ("period_start", "period_end", "fuel")
    expected_keys = {
        (period.period_start, period.period_end, fuel)
        for period in CAP_PERIODS
        for fuel in ("electricity", "gas")
    }
    numeric = (
        "unit_rate_p_per_kwh_inc_vat",
        "standing_p_per_day_inc_vat",
        "benchmark_kwh",
        "vat_multiplier",
    )
    booleans = (
        "parser_fallback_flag",
        "proxy_flag",
        "hybrid_source_flag",
    )
    text = tuple(
        column
        for column in CONTEXT_COLUMNS
        if column not in {*key, *numeric, *booleans}
    )
    return (
        tuple(observed.columns) == CONTEXT_COLUMNS
        and tuple(expected.columns) == CONTEXT_COLUMNS
        and len(observed) == 38
        and len(expected) == 38
        and expected[["period_start", "period_end"]].drop_duplicates().shape[0]
        == 19
        and not observed.duplicated(list(key)).any()
        and set(
            observed.loc[:, list(key)].itertuples(index=False, name=None)
        )
        == expected_keys
        and _compare_values(
            observed,
            expected,
            keys=key,
            values=numeric,
        )
        and _compare_text(
            observed,
            expected,
            keys=key,
            values=text,
        )
        and _strict_boolean_columns_equal(
            observed,
            expected,
            keys=key,
            columns=booleans,
        )
    )


def _read_onspd(path: Path, wanted: set[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    member_pattern = re.compile(
        r"Data/multi_csv/ONSPD_MAY_2026_UK_[^/]+\.csv",
        flags=re.IGNORECASE,
    )
    with ZipFile(path) as archive:
        members = sorted(
            name
            for name in archive.namelist()
            if member_pattern.fullmatch(name)
        )
        if not members:
            raise ValueError(
                "trusted ONSPD archive contains no canonical May 2026 data shards"
            )
        for member in members:
            with archive.open(member) as handle:
                header = pd.read_csv(
                    handle,
                    nrows=0,
                    dtype="string",
                    keep_default_na=False,
                )
            required = {"pcds", "east1m", "north1m"}
            if not required.issubset(header.columns):
                raise ValueError(
                    "trusted ONSPD data shard has an unknown column signature"
                )
            with archive.open(member) as handle:
                frame = pd.read_csv(
                    handle,
                    usecols=["pcds", "east1m", "north1m"],
                    dtype="string",
                    keep_default_na=False,
                )
            frame["postcode_norm"] = frame["pcds"].map(_normalise_postcode)
            frames.append(
                frame.loc[
                    frame["postcode_norm"].isin(wanted),
                    ["postcode_norm", "east1m", "north1m"],
                ]
            )
    result = pd.concat(frames, ignore_index=True)
    if result["postcode_norm"].duplicated().any():
        raise ValueError("trusted ONSPD postcode keys are not unique")
    result = result.rename(
        columns={"east1m": "oseast1m", "north1m": "osnrth1m"}
    )
    for column in ("oseast1m", "osnrth1m"):
        result[column] = pd.to_numeric(result[column], errors="raise")
    return result


def _source_path_by_family(
    catalog: pd.DataFrame, paths: Mapping[str, Path], family: str
) -> Path:
    selected = catalog.loc[catalog["source_family"].eq(family)]
    if len(selected) != 1:
        raise ValueError("trusted source family is not unique")
    return paths[str(selected.iloc[0]["source_id"])]


def _independent_region_assignment(
    point,
    dno: gpd.GeoDataFrame,
    gsp: gpd.GeoDataFrame,
    *,
    dno_field: str,
    gsp_field: str,
    gsp_mapping: Mapping[str, str],
    required: bool,
) -> dict[str, object]:
    dno_matches = dno.loc[dno.geometry.intersects(point)]
    gsp_matches = gsp.loc[gsp.geometry.intersects(point)]
    if len(gsp_matches) > 1:
        raise ValueError("independent GSP overlay has a multi-match")
    if dno_matches.empty:
        if required:
            raise ValueError("independent DNO overlay is unmatched")
        return {
            "ofgem_region": pd.NA,
            "gsp_group": pd.NA,
            "dno_gsp_region": pd.NA,
            "assignment_method": "unmatched_optional_carrier",
            "boundary_ambiguity_flag": False,
            "dno_gsp_disagreement_flag": False,
        }
    gsp_group: object = pd.NA
    gsp_region: object = pd.NA
    if len(gsp_matches) == 1:
        gsp_group = str(gsp_matches.iloc[0][gsp_field]).strip().upper()
        if gsp_group not in gsp_mapping:
            raise ValueError("independent GSP overlay has an unknown group")
        gsp_region = _canonical_region(gsp_mapping[gsp_group])
    if len(dno_matches) > 1:
        if pd.isna(gsp_region):
            raise ValueError(
                "independent DNO boundary multi-match lacks GSP evidence"
            )
        canonical_candidates = dno_matches[dno_field].map(_canonical_region)
        resolved = dno_matches.loc[canonical_candidates.eq(gsp_region)]
        if len(resolved) != 1:
            raise ValueError(
                "independent DNO boundary multi-match is unresolved"
            )
        dno_match = resolved.iloc[0]
        assignment_method = "postcode_point_dno_boundary_gsp_resolution"
    else:
        dno_match = dno_matches.iloc[0]
        assignment_method = "postcode_point_dno"
    dno_region = _canonical_region(dno_match[dno_field])
    distance = float(point.distance(dno_match.geometry.boundary))
    ambiguous = distance <= BOUNDARY_AMBIGUITY_METRES
    disagreement = False
    if pd.isna(gsp_region):
        if required:
            raise ValueError("independent required GSP overlay is unmatched")
    elif gsp_region != dno_region:
        disagreement = True
        if distance > BOUNDARY_AMBIGUITY_METRES:
            raise ValueError(
                "independent DNO/GSP disagreement is beyond 100 metres"
            )
    return {
        "ofgem_region": dno_region,
        "gsp_group": gsp_group,
        "dno_gsp_region": gsp_region,
        "assignment_method": assignment_method,
        "boundary_ambiguity_flag": ambiguous,
        "dno_gsp_disagreement_flag": disagreement,
    }


def _geography_and_bridge_ok(
    run_dir: Path,
    trusted_root: Path,
    catalog: pd.DataFrame,
    paths: Mapping[str, Path],
) -> tuple[bool, bool]:
    foundation = pd.read_parquet(
        _safe_resolve(trusted_root, FOUNDATION_RELATIVE),
        columns=list(FOUNDATION_COLUMNS),
    )
    carrier = pd.read_csv(_safe_resolve(trusted_root, CARRIER_RELATIVE))
    gsp_crosswalk = pd.read_csv(
        _safe_resolve(trusted_root, GSP_CROSSWALK_RELATIVE)
    )
    restricted = pd.read_parquet(
        run_dir / "restricted" / "postcode_ofgem_region_crosswalk.parquet"
    )
    wanted = set(foundation["postcode_norm"].map(_normalise_postcode))
    onspd = _read_onspd(
        _source_path_by_family(catalog, paths, "onspd"), wanted
    )
    dno = _independent_dno_regions(
        gpd.read_file(
            _source_path_by_family(catalog, paths, "neso_dno")
        ).to_crs("EPSG:27700")
    )
    gsp = _independent_gsp_regions(
        _source_path_by_family(catalog, paths, "neso_gsp")
    )
    dno_field = "ofgem_region"
    gsp_field = "GSPGroup"
    gsp_mapping = dict(
        zip(
            gsp_crosswalk["gsp_group"].astype(str).str.upper(),
            gsp_crosswalk["ofgem_region"],
        )
    )
    mapping = carrier.set_index("raw_main_fuel", verify_integrity=True)
    required_by_postcode = (
        foundation.assign(
            _required=foundation["main_fuel"]
            .map(mapping["canonical_price_carrier"])
            .isin(("mains_gas", "electricity"))
        )
        .groupby("postcode_norm")["_required"]
        .max()
        .to_dict()
    )
    expected_records = []
    for row in onspd.itertuples(index=False):
        point = gpd.points_from_xy(
            [float(row.oseast1m)], [float(row.osnrth1m)], crs="EPSG:27700"
        )[0]
        assignment = _independent_region_assignment(
            point,
            dno,
            gsp,
            dno_field=dno_field,
            gsp_field=gsp_field,
            gsp_mapping=gsp_mapping,
            required=bool(required_by_postcode[row.postcode_norm]),
        )
        expected_records.append(
            {
                "postcode_norm": row.postcode_norm,
                **assignment,
            }
        )
    expected_regions = pd.DataFrame(expected_records)
    restricted_ok = (
        set(restricted["postcode_norm"]) == wanted
        and len(restricted) == len(wanted)
        and _compare_text(
            restricted,
            expected_regions,
            keys=("postcode_norm",),
            values=(
                "ofgem_region",
                "gsp_group",
                "dno_gsp_region",
                "assignment_method",
            ),
        )
        and _strict_boolean_columns_equal(
            restricted,
            expected_regions,
            keys=("postcode_norm",),
            columns=(
                "boundary_ambiguity_flag",
                "dno_gsp_disagreement_flag",
            ),
        )
    )

    expected_bridge = foundation.merge(
        expected_regions[
            [
                "postcode_norm",
                "ofgem_region",
                "gsp_group",
                "assignment_method",
                "boundary_ambiguity_flag",
                "dno_gsp_disagreement_flag",
            ]
        ],
        on="postcode_norm",
        how="left",
        validate="many_to_one",
    )
    expected_bridge["canonical_price_carrier"] = expected_bridge["main_fuel"].map(
        mapping["canonical_price_carrier"]
    )
    expected_bridge["regulated_price_supported_flag"] = expected_bridge[
        "main_fuel"
    ].map(mapping["regulated_price_supported_flag"])
    expected_bridge["price_region_required_flag"] = expected_bridge[
        "canonical_price_carrier"
    ].isin(("mains_gas", "electricity"))
    optional = ~expected_bridge["price_region_required_flag"]
    expected_bridge.loc[
        optional,
        ["ofgem_region", "gsp_group", "assignment_method"],
    ] = pd.NA
    expected_bridge.loc[
        optional,
        ["boundary_ambiguity_flag", "dno_gsp_disagreement_flag"],
    ] = False
    bridge = pd.read_parquet(
        run_dir / "analytical" / "property_price_region_bridge.parquet"
    )
    text_columns = tuple(
        column
        for column in PROPERTY_BRIDGE_COLUMNS
        if column not in {
            "property_id",
            *PROPERTY_BRIDGE_BOOLEAN_COLUMNS,
        }
    )
    bridge_ok = (
        tuple(bridge.columns) == PROPERTY_BRIDGE_COLUMNS
        and len(bridge) == len(foundation)
        and bridge["property_id"].nunique() == len(foundation)
        and set(bridge["ladcd"]) == set(foundation["ladcd"])
        and set(bridge["lsoa21cd"]) == set(foundation["lsoa21cd"])
        and _compare_text(
            bridge,
            expected_bridge,
            keys=("property_id",),
            values=text_columns,
        )
        and _strict_boolean_columns_equal(
            bridge,
            expected_bridge,
            keys=("property_id",),
            columns=PROPERTY_BRIDGE_BOOLEAN_COLUMNS,
        )
    )
    return bool(restricted_ok), bool(bridge_ok)


def _compare_text(
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: Sequence[str],
    values: Sequence[str],
) -> bool:
    if observed.duplicated(list(keys)).any() or expected.duplicated(list(keys)).any():
        return False
    merged = observed[[*keys, *values]].merge(
        expected[[*keys, *values]],
        on=list(keys),
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_observed", "_expected"),
    )
    if not merged["_merge"].eq("both").all():
        return False
    for column in values:
        left = merged[f"{column}_observed"].astype("string").fillna("<NA>")
        right = merged[f"{column}_expected"].astype("string").fillna("<NA>")
        if not left.eq(right).all():
            return False
    return True


def _strict_boolean_columns_equal(
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: Sequence[str],
    columns: Sequence[str],
) -> bool:
    if (
        observed.duplicated(list(keys)).any()
        or expected.duplicated(list(keys)).any()
        or any(
            column not in observed or column not in expected
            for column in columns
        )
    ):
        return False
    for frame in (observed, expected):
        for column in columns:
            if frame[column].isna().any() or not frame[column].map(
                lambda value: isinstance(value, (bool, np.bool_))
            ).all():
                return False
    merged = observed[[*keys, *columns]].merge(
        expected[[*keys, *columns]],
        on=list(keys),
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_observed", "_expected"),
    )
    if not merged["_merge"].eq("both").all():
        return False
    return all(
        merged[f"{column}_observed"]
        .astype(bool)
        .eq(merged[f"{column}_expected"].astype(bool))
        .all()
        for column in columns
    )


def _frames_semantically_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return False
    for column in left:
        left_values = left[column]
        right_values = right[column]
        if pd.api.types.is_numeric_dtype(left_values) and pd.api.types.is_numeric_dtype(
            right_values
        ):
            a = pd.to_numeric(left_values, errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(right_values, errors="coerce").to_numpy(dtype=float)
            if not np.allclose(
                a,
                b,
                rtol=NUMERIC_REL_TOLERANCE,
                atol=NUMERIC_ABS_TOLERANCE,
                equal_nan=True,
            ):
                return False
        else:
            a = left_values.astype("string").replace("", pd.NA).fillna("<NA>")
            b = right_values.astype("string").replace("", pd.NA).fillna("<NA>")
            if not a.eq(b).all():
                return False
    return True


def _csv_parquet_ok(run_dir: Path) -> bool:
    for name in PAIR_NAMES:
        csv = pd.read_csv(
            run_dir / "analytical" / f"{name}.csv",
            keep_default_na=True,
        )
        parquet = pd.read_parquet(
            run_dir / "analytical" / f"{name}.parquet"
        )
        if not _frames_semantically_equal(csv, parquet):
            return False
    return True


def _contains_postcode(value: object) -> bool:
    return isinstance(value, str) and bool(UK_POSTCODE.search(value))


def _privacy_ok(run_dir: Path) -> bool:
    for path in run_dir.rglob("*"):
        if not path.is_file() or "restricted" in path.relative_to(run_dir).parts:
            continue
        suffix = path.suffix.casefold()
        if suffix == ".csv":
            frame = pd.read_csv(path, dtype="string", keep_default_na=False)
            typed_frame = pd.read_csv(path, keep_default_na=True)
        elif suffix == ".parquet":
            frame = pd.read_parquet(path)
            typed_frame = frame
        elif suffix in {".md", ".json"}:
            return_value = not _contains_postcode(path.read_text(encoding="utf-8"))
            if not return_value:
                return False
            continue
        else:
            continue
        for column in frame.columns:
            normalized = re.sub(r"[^a-z0-9]", "", str(column).casefold())
            if (
                str(column) not in NAME_EXCEPTIONS
                and any(token in normalized for token in FORBIDDEN_NAME_TOKENS)
            ):
                return False
            if str(column) == "postcode_count":
                values = typed_frame[column]
                if (
                    pd.api.types.is_bool_dtype(values.dtype)
                    or not pd.api.types.is_integer_dtype(values.dtype)
                    or values.isna().any()
                    or values.lt(0).any()
                ):
                    return False
        for column in frame.columns:
            if frame[column].map(_contains_postcode).any():
                return False
    return True


def _scenario_ok(run_dir: Path) -> bool:
    registry = pd.read_csv(run_dir / "qa" / "scenario_registry.csv")
    expected = pd.DataFrame(
        {
            "scenario_id": [scenario.scenario_id for scenario in PRICE_SCENARIOS],
            "scenario_label": [scenario.label for scenario in PRICE_SCENARIOS],
            "scenario_role": [scenario.role for scenario in PRICE_SCENARIOS],
            "period_start": [scenario.period_start for scenario in PRICE_SCENARIOS],
            "period_end": [scenario.period_end for scenario in PRICE_SCENARIOS],
        }
    )
    return _compare_text(
        registry,
        expected,
        keys=("scenario_id",),
        values=("scenario_label", "scenario_role", "period_start", "period_end"),
    )


def _legacy_run_path_failure() -> QACheck:
    return _check(
        "independent_run_path",
        False,
        actual="forbidden legacy path",
        expected="non-legacy regular run directory",
        message="The supplied run directory must not use a legacy price path.",
    )


def _trusted_root_preflight(trusted_repo_root: Path) -> Path:
    supplied = Path(trusted_repo_root)
    reject_legacy_price_path(REPO_ROOT, supplied)
    if supplied.is_symlink():
        raise ValueError("trusted repository root must not be a symbolic link")
    resolved = supplied.resolve(strict=True)
    reject_legacy_price_path(REPO_ROOT, resolved)
    if not resolved.is_dir():
        raise ValueError("trusted repository root must be a directory")
    return resolved


def _run_tree_preflight(
    run_dir: Path, trusted_root: Path
) -> tuple[Path | None, QACheck | None]:
    supplied = Path(run_dir)
    try:
        reject_legacy_price_path(trusted_root, supplied)
    except ValueError:
        return None, _legacy_run_path_failure()
    if supplied.is_symlink():
        return None, _check(
            "independent_run_path",
            False,
            actual="symbolic link",
            expected="existing regular run directory",
            message="The supplied run directory must not be a symbolic link.",
        )
    try:
        resolved = supplied.resolve(strict=True)
    except OSError:
        return None, _check(
            "independent_run_path",
            False,
            actual="missing or inaccessible",
            expected="existing regular run directory",
            message="The supplied run directory must exist and be accessible.",
        )
    try:
        reject_legacy_price_path(trusted_root, resolved)
    except ValueError:
        return None, _legacy_run_path_failure()
    if not resolved.is_dir():
        return None, _check(
            "independent_run_path",
            False,
            actual="not a directory",
            expected="existing regular run directory",
            message="The supplied run path must identify a directory.",
        )
    for path in resolved.rglob("*"):
        if not path.is_symlink():
            continue
        relative = path.relative_to(resolved).as_posix()
        check_id = (
            "independent_run_manifest"
            if relative == "qa/run_manifest.json"
            else "independent_run_tree"
        )
        return None, _check(
            check_id,
            False,
            actual=f"symbolic link: {relative}",
            expected="regular files and directories only",
            message="Published run trees must not contain symbolic links.",
        )
    return resolved, None


def validate_price_spine_contents(
    run_dir: Path, trusted_repo_root: Path
) -> list[QACheck]:
    """Validate run contents independently, without requiring a pointer."""
    try:
        trusted_root = _trusted_root_preflight(trusted_repo_root)
    except (OSError, ValueError):
        return [
            _check(
                "independent_trusted_inputs",
                False,
                actual="invalid trusted repository root",
                expected="existing non-legacy regular directory",
                message=(
                    "The trusted repository root must pass path preflight "
                    "before validation."
                ),
            )
        ]
    run_dir, path_failure = _run_tree_preflight(run_dir, trusted_root)
    if path_failure is not None:
        return [path_failure]
    assert run_dir is not None
    checks: list[QACheck] = []
    try:
        catalog = _read_catalog(trusted_root)
        source_manifest = pd.read_csv(
            run_dir / "qa" / "source_manifest.csv",
            dtype="string",
            keep_default_na=False,
        )
        trusted_ok, paths = _trusted_sources(
            trusted_root, catalog, source_manifest
        )
    except Exception:
        catalog = pd.DataFrame()
        source_manifest = pd.DataFrame()
        trusted_ok, paths = False, {}
    checks.append(
        _check(
            "independent_trusted_inputs",
            trusted_ok,
            actual="validated" if trusted_ok else "invalid",
            expected="catalog, final bytes, manifest agree",
            message="Every trusted source is independently rehashed.",
        )
    )
    try:
        manifest_ok, _ = _tree_and_manifest(
            run_dir, trusted_root, source_manifest
        )
    except Exception:
        manifest_ok = False
    checks.append(
        _check(
            "independent_run_manifest",
            manifest_ok,
            actual="validated" if manifest_ok else "invalid",
            expected="exact tree and final-byte hashes",
            message="Run, source, design, and plan hashes must agree.",
        )
    )
    try:
        regional_ok, s4_ok, oil_ok, context_expected = _regional_checks(
            run_dir, catalog, paths
        )
    except Exception:
        regional_ok = s4_ok = oil_ok = False
        context_expected = pd.DataFrame()
    checks.extend(
        (
            _check(
                "independent_regional_prices",
                regional_ok,
                actual="validated" if regional_ok else "invalid",
                expected="588 exact workbook-derived tariff rows",
                message="Regional unit and standing rates are independently rebuilt.",
                tolerance=(
                    f"abs={NUMERIC_ABS_TOLERANCE};"
                    f"rel={NUMERIC_REL_TOLERANCE}"
                ),
            ),
            _check(
                "independent_s4_hybrid",
                s4_ok,
                actual="validated" if s4_ok else "invalid",
                expected="84 EPG-unit plus S3-standing rows",
                message="S4 is independently reconstructed from raw HTML and S3.",
            ),
            _check(
                "independent_oil_windows",
                oil_ok,
                actual="validated" if oil_ok else "invalid",
                expected="S0-oil and S5 exact monthly windows",
                message="Heating-oil windows are rebuilt from raw monthly values.",
            ),
        )
    )
    try:
        common_ok = _common_ok(run_dir)
    except Exception:
        common_ok = False
    checks.append(
        _check(
            "independent_common_reference",
            common_ok,
            actual="validated" if common_ok else "invalid",
            expected="288 contributions and 48 equal-LAD aggregates",
            message="All common-reference arithmetic is independently recomputed.",
        )
    )
    try:
        timeline_ok = _timeline_ok(run_dir, context_expected)
    except Exception:
        timeline_ok = False
    checks.append(
        _check(
            "independent_cap_timeline",
            timeline_ok,
            actual="validated" if timeline_ok else "invalid",
            expected="19 periods and 38 Direct Debit fuel rows",
            message="The contextual cap timeline is rebuilt from official workbooks.",
        )
    )
    try:
        geography_ok, bridge_ok = _geography_and_bridge_ok(
            run_dir, trusted_root, catalog, paths
        )
    except Exception:
        geography_ok = bridge_ok = False
    checks.extend(
        (
            _check(
                "independent_postcode_overlay",
                geography_ok,
                actual="validated" if geography_ok else "invalid",
                expected="complete independently overlaid postcode key set",
                message="Trusted postcode points are overlaid against DNO and GSP polygons.",
            ),
            _check(
                "independent_property_bridge",
                bridge_ok,
                actual="validated" if bridge_ok else "invalid",
                expected="foundation denominator and complete geography counts",
                message="The accepted foundation is independently rejoined.",
            ),
        )
    )
    try:
        pair_ok = _csv_parquet_ok(run_dir)
    except Exception:
        pair_ok = False
    checks.append(
        _check(
            "independent_csv_parquet",
            pair_ok,
            actual="equivalent" if pair_ok else "different",
            expected="equivalent public table semantics",
            message="CSV and Parquet pairs must carry the same values.",
        )
    )
    try:
        privacy_ok = _privacy_ok(run_dir)
    except Exception:
        privacy_ok = False
    checks.append(
        _check(
            "independent_public_privacy",
            privacy_ok,
            actual="validated" if privacy_ok else "leak detected",
            expected="no sensitive names or postcode values outside restricted",
            message="Public files are independently scanned for privacy leakage.",
        )
    )
    try:
        scenario_ok = _scenario_ok(run_dir)
    except Exception:
        scenario_ok = False
    checks.append(
        _check(
            "independent_scenario_semantics",
            scenario_ok,
            actual="validated" if scenario_ok else "invalid",
            expected="locked scenario IDs, dates, labels, and roles",
            message="Published scenario semantics must equal the locked registry.",
        )
    )
    return checks


def _pointer_check(run_dir: Path, trusted_repo_root: Path) -> QACheck:
    try:
        trusted_root = _trusted_root_preflight(trusted_repo_root)
        reject_legacy_price_path(trusted_root, run_dir)
    except (OSError, ValueError):
        return _legacy_run_path_failure()
    pointer_path = run_dir.parent / "canonical_run.json"
    try:
        reject_legacy_price_path(trusted_root, pointer_path)
    except ValueError:
        return _legacy_run_path_failure()
    ok = False
    if pointer_path.is_symlink():
        return _check(
            "independent_canonical_pointer",
            False,
            actual="symbolic link",
            expected="regular canonical pointer",
            message="The canonical pointer must not be a symbolic link.",
        )
    try:
        payload = json.loads(pointer_path.read_text(encoding="utf-8"))
        expected_id = run_dir.name.removeprefix("run_")
        expected_keys = {
            "run_id",
            "relative_path",
            "qa_status",
            "run_manifest_sha256",
            "published_at_utc",
        }
        digest = str(payload.get("run_manifest_sha256", ""))
        target = run_dir.parent / str(payload.get("relative_path", ""))
        reject_legacy_price_path(trusted_root, target)
        resolved_target = target.resolve()
        reject_legacy_price_path(trusted_root, resolved_target)
        ok = (
            isinstance(payload, dict)
            and set(payload) == expected_keys
            and payload["run_id"] == expected_id
            and payload["relative_path"] == run_dir.name
            and payload["qa_status"] == "PASS"
            and bool(re.fullmatch(r"[0-9a-f]{64}", digest))
            and resolved_target == run_dir.resolve()
            and target.is_dir()
            and digest == _digest(run_dir / "qa" / "run_manifest.json")
            and bool(
                re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                    str(payload["published_at_utc"]),
                )
            )
        )
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        ok = False
    return _check(
        "independent_canonical_pointer",
        ok,
        actual="validated" if ok else "invalid",
        expected="existing PASS run with final-byte manifest hash",
        message="The canonical pointer must identify this complete passing run.",
    )


def validate_published_price_spine(
    run_dir: Path, trusted_repo_root: Path
) -> list[QACheck]:
    """Return independent content checks plus canonical-pointer integrity."""
    try:
        trusted_root = _trusted_root_preflight(trusted_repo_root)
        reject_legacy_price_path(trusted_root, run_dir)
    except (OSError, ValueError):
        return [_legacy_run_path_failure()]
    pointer_path = Path(run_dir).parent / "canonical_run.json"
    try:
        reject_legacy_price_path(trusted_root, pointer_path)
    except ValueError:
        return [_legacy_run_path_failure()]
    if pointer_path.is_symlink():
        return [
            _check(
                "independent_canonical_pointer",
                False,
                actual="symbolic link",
                expected="regular canonical pointer",
                message="The canonical pointer must not be a symbolic link.",
            )
        ]
    checks = validate_price_spine_contents(run_dir, trusted_repo_root)
    if any(check.status == "FAIL" for check in checks):
        return checks
    checks.append(
        _pointer_check(Path(run_dir).resolve(), trusted_root)
    )
    return checks
