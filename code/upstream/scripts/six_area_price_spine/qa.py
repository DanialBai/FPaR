"""Machine-readable hard QA and bounded warning contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
import json
import math
from pathlib import Path
import re
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .artifacts import (
    PUBLIC_BOOLEAN_COLUMNS,
    RESTRICTED_COLUMNS,
    SOURCE_MANIFEST_COLUMNS,
    assert_public_columns_safe,
    sha256_file,
)
from .carriers import (
    BRANCH_BY_CARRIER,
    DEFAULT_CARRIER_CROSSWALK_PATH,
    REGION_REQUIRED_CARRIERS,
    SUPPORTED_CARRIERS,
    load_carrier_crosswalk,
)
from .config import (
    BOUNDARY_AMBIGUITY_METRES,
    CANONICAL_EXPECTATIONS,
    CAP_PERIODS,
    COMMON_REFERENCE_REGIONS,
    DEFAULT_FOUNDATION_MASTER,
    EXPECTED_COMMON_PRICE_ROWS,
    EXPECTED_CONTEXT_ROWS,
    EXPECTED_REGIONAL_PRICE_ROWS,
    NUMERIC_ABS_TOLERANCE,
    NUMERIC_REL_TOLERANCE,
    PAYMENT_METHODS,
    PRICE_PLAUSIBILITY_BOUNDS,
    PRICE_SCENARIOS,
    REPO_ROOT,
    SOURCE_CATALOG_PATH,
)
from .policy_oil import load_epg_regional_rates
from .sources import _read_catalog


VALID_QA_STATUSES = frozenset({"PASS", "WARN", "FAIL"})
QA_COLUMNS = (
    "check_id",
    "status",
    "scope",
    "actual",
    "expected",
    "tolerance",
    "message",
)
REGULATED_SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c")
OIL_SCENARIOS = ("S0-oil", "S5")
SAMPLE_COLUMNS = (
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
)
MISMATCH_COLUMNS = (
    "onspd_lsoa_overlay_mismatch_flag",
    "foundation_lsoa_onspd_mismatch_flag",
    "foundation_lsoa_overlay_mismatch_flag",
    "onspd_lad_overlay_mismatch_flag",
    "foundation_lad_onspd_mismatch_flag",
    "foundation_lad_overlay_mismatch_flag",
)


@dataclass(frozen=True)
class QACheck:
    """Exactly one typed, machine-readable QA result."""

    check_id: str
    status: str
    scope: str
    actual: str
    expected: str
    tolerance: str
    message: str

    def __post_init__(self) -> None:
        for field_name in QA_COLUMNS:
            value = getattr(self, field_name)
            if type(value) is not str:
                raise TypeError(f"{field_name} must be str")
        if not self.check_id.strip():
            raise ValueError("check_id must not be blank")
        if self.status not in VALID_QA_STATUSES:
            raise ValueError(
                f"invalid QA status {self.status!r}; "
                f"expected {sorted(VALID_QA_STATUSES)}"
            )
        if not self.scope.strip():
            raise ValueError("scope must not be blank")


@dataclass(frozen=True)
class QAExpectations:
    """Expected denominators; canonical values cannot be overridden."""

    regional_rows: int
    common_rows: int
    context_rows: int
    property_rows: int
    sample_coverage_rows: int
    sample_valid10_rows: int
    sample_strict_uprn_rows: int
    sample_valid10_strict_uprn_rows: int
    lsoa_count: int
    msoa_count: int
    lad_count: int
    unique_postcodes: int
    carrier_rows: int
    cap_periods: int
    source_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for field_name, value in asdict(self).items():
            if field_name == "source_ids":
                continue
            if type(value) is not int or value <= 0:
                raise TypeError(f"{field_name} must be a positive int")
        if (
            type(self.source_ids) is not tuple
            or not self.source_ids
            or len(set(self.source_ids)) != len(self.source_ids)
            or not all(
                type(source_id) is str and source_id.strip()
                for source_id in self.source_ids
            )
        ):
            raise TypeError("source_ids must be a non-empty unique tuple of strings")

    @classmethod
    def fixture(
        cls,
        *,
        property_rows: int,
        sample_coverage_rows: int,
        sample_valid10_rows: int,
        sample_strict_uprn_rows: int,
        sample_valid10_strict_uprn_rows: int,
        lsoa_count: int,
        msoa_count: int,
        lad_count: int,
        unique_postcodes: int,
        carrier_rows: int,
        source_ids: tuple[str, ...],
    ) -> "QAExpectations":
        """Create an explicitly noncanonical small-fixture contract."""
        return cls(
            regional_rows=EXPECTED_REGIONAL_PRICE_ROWS,
            common_rows=EXPECTED_COMMON_PRICE_ROWS,
            context_rows=EXPECTED_CONTEXT_ROWS,
            property_rows=property_rows,
            sample_coverage_rows=sample_coverage_rows,
            sample_valid10_rows=sample_valid10_rows,
            sample_strict_uprn_rows=sample_strict_uprn_rows,
            sample_valid10_strict_uprn_rows=sample_valid10_strict_uprn_rows,
            lsoa_count=lsoa_count,
            msoa_count=msoa_count,
            lad_count=lad_count,
            unique_postcodes=unique_postcodes,
            carrier_rows=carrier_rows,
            cap_periods=len(CAP_PERIODS),
            source_ids=source_ids,
        )


CANONICAL_QA_EXPECTATIONS = QAExpectations(
    regional_rows=EXPECTED_REGIONAL_PRICE_ROWS,
    common_rows=EXPECTED_COMMON_PRICE_ROWS,
    context_rows=EXPECTED_CONTEXT_ROWS,
    property_rows=CANONICAL_EXPECTATIONS.property_rows,
    sample_coverage_rows=1_033_255,
    sample_valid10_rows=795_327,
    sample_strict_uprn_rows=1_014_995,
    sample_valid10_strict_uprn_rows=780_029,
    lsoa_count=CANONICAL_EXPECTATIONS.lsoa_count,
    msoa_count=CANONICAL_EXPECTATIONS.msoa_count,
    lad_count=CANONICAL_EXPECTATIONS.lad_count,
    unique_postcodes=CANONICAL_EXPECTATIONS.unique_postcodes,
    carrier_rows=37,
    cap_periods=len(CAP_PERIODS),
    source_ids=tuple(_read_catalog(SOURCE_CATALOG_PATH)),
)


def _format(value: object) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, Mapping):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    if isinstance(value, (list, tuple, set, frozenset)):
        return json.dumps(sorted(value), separators=(",", ":"))
    return str(value)


def _hard(
    check_id: str,
    passed: bool,
    actual: object,
    expected: object,
    message: str,
    *,
    scope: str = "global",
    tolerance: str = "exact",
) -> QACheck:
    return QACheck(
        check_id=check_id,
        status="PASS" if bool(passed) else "FAIL",
        scope=scope,
        actual=_format(actual),
        expected=_format(expected),
        tolerance=tolerance,
        message=message,
    )


def _warn(
    check_id: str,
    count: int,
    message: str,
    *,
    scope: str = "global",
) -> QACheck:
    return QACheck(
        check_id=check_id,
        status="WARN" if int(count) else "PASS",
        scope=scope,
        actual=str(int(count)),
        expected="0",
        tolerance="exact",
        message=message,
    )


def checks_frame(checks: Sequence[object]) -> pd.DataFrame:
    """Serialize only exact QACheck objects, preserving seven columns."""
    checked: list[QACheck] = []
    for check in checks:
        if type(check) is not QACheck:
            raise TypeError("checks must contain exact QACheck objects")
        checked.append(check)
    return pd.DataFrame(
        [asdict(check) for check in checked],
        columns=QA_COLUMNS,
    )


def summarize_qa(checks: Sequence[QACheck]) -> pd.DataFrame:
    """Return exactly PASS/WARN/FAIL rows, including zero counts."""
    counts = {status: 0 for status in ("PASS", "WARN", "FAIL")}
    for check in checks:
        if type(check) is not QACheck:
            raise TypeError("checks must contain exact QACheck objects")
        counts[check.status] += 1
    return pd.DataFrame(
        [{"status": status, "count": counts[status]} for status in counts]
    ).astype({"count": "int64"})


def _is_strict_bool(series: pd.Series) -> bool:
    return bool(
        not series.isna().any()
        and series.map(lambda value: isinstance(value, (bool, np.bool_))).all()
    )


def _not_blank(series: pd.Series) -> bool:
    return bool(
        not series.isna().any()
        and not series.astype("string").str.strip().eq("").any()
    )


def _source_presence_hash(
    source_manifest: pd.DataFrame, expected_source_ids: tuple[str, ...]
) -> tuple[bool, int]:
    if tuple(source_manifest.columns) != SOURCE_MANIFEST_COLUMNS:
        return False, len(source_manifest)
    if (
        source_manifest.empty
        or source_manifest["source_id"].duplicated().any()
        or set(source_manifest["source_id"]) != set(expected_source_ids)
    ):
        return False, len(source_manifest)
    valid = 0
    for row in source_manifest.itertuples(index=False):
        path = Path(str(row.path))
        if (
            path.is_file()
            and int(path.stat().st_size) == int(row.byte_size)
            and sha256_file(path) == str(row.sha256)
        ):
            valid += 1
    return valid == len(source_manifest), valid


def _valid_manifest_metadata(source_manifest: pd.DataFrame) -> bool:
    if tuple(source_manifest.columns) != SOURCE_MANIFEST_COLUMNS:
        return False
    sha = source_manifest["sha256"].astype("string").str.casefold()
    retrieved = pd.to_datetime(
        source_manifest["retrieved_at_utc"],
        format="%Y-%m-%dT%H:%M:%SZ",
        errors="coerce",
        utc=True,
    )
    return bool(
        _not_blank(source_manifest["source_id"])
        and _not_blank(source_manifest["path"])
        and _not_blank(source_manifest["source_url"])
        and source_manifest["source_url"]
        .astype("string")
        .str.match(r"^https://\S+$")
        .all()
        and _not_blank(source_manifest["retrieved_at_utc"])
        and source_manifest["retrieved_at_utc"]
        .astype("string")
        .str.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        .all()
        and retrieved.notna().all()
        and sha.str.fullmatch(r"[0-9a-f]{64}").all()
        and not sha.eq("0" * 64).any()
    )


def _decoded_components(value: object) -> dict[str, object] | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if not text.startswith("{"):
        return {"source": text}
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(decoded, dict)
        or not decoded
        or not all(isinstance(key, str) and key for key in decoded)
    ):
        return None
    return decoded


def _row_provenance_matches_manifest(
    row: object, source_manifest: pd.DataFrame
) -> bool:
    fields = {
        name: _decoded_components(getattr(row, name, None))
        for name in ("source_file", "source_url", "sha256")
    }
    if any(value is None for value in fields.values()):
        return False
    key_sets = {frozenset(value) for value in fields.values() if value is not None}
    if len(key_sets) != 1:
        return False
    for key in next(iter(key_sets)):
        source_file = fields["source_file"][key]
        source_url = fields["source_url"][key]
        source_sha = fields["sha256"][key]
        if not all(
            isinstance(value, str) and value.strip()
            for value in (source_file, source_url, source_sha)
        ):
            return False
        matches = source_manifest[
            source_manifest["path"].map(
                lambda value: Path(str(value)).name == Path(source_file).name
            )
            & source_manifest["source_url"].eq(source_url)
            & source_manifest["sha256"].astype("string").str.casefold().eq(
                source_sha.casefold()
            )
        ]
        if len(matches) != 1:
            return False
    return True


def _row_component_matches_source(
    row: object,
    source: pd.Series,
    component: str = "source",
) -> bool:
    decoded = {
        name: _decoded_components(getattr(row, name, None))
        for name in ("source_file", "source_url", "sha256")
    }
    if any(value is None or component not in value for value in decoded.values()):
        return False
    return bool(
        Path(str(decoded["source_file"][component])).name
        == Path(str(source["path"])).name
        and str(decoded["source_url"][component]) == str(source["source_url"])
        and str(decoded["sha256"][component]).casefold()
        == str(source["sha256"]).casefold()
    )


def _canonical_catalog_contract(
    source_manifest: pd.DataFrame,
    expected_source_ids: tuple[str, ...],
) -> tuple[bool, dict[str, object]]:
    try:
        catalog = _read_catalog(SOURCE_CATALOG_PATH)
    except (OSError, TypeError, ValueError):
        return False, {}
    if (
        tuple(source_manifest.columns) != SOURCE_MANIFEST_COLUMNS
        or source_manifest["source_id"].duplicated().any()
        or set(catalog) != set(expected_source_ids)
        or set(source_manifest["source_id"]) != set(expected_source_ids)
    ):
        return False, {}
    manifest = source_manifest.set_index("source_id", verify_integrity=True)
    root = Path(REPO_ROOT).resolve()
    for source_id, spec in catalog.items():
        accepted_bytes = str(spec.accepted_bytes).strip()
        accepted_sha = str(spec.accepted_sha256).strip()
        accepted_url = str(spec.source_url).strip()
        accepted_retrieved = str(spec.retrieved_at_utc).strip()
        if (
            not re.fullmatch(r"[1-9]\d*", accepted_bytes)
            or not re.fullmatch(r"[0-9a-f]{64}", accepted_sha)
            or accepted_sha == "0" * 64
            or not re.fullmatch(r"https://\S+", accepted_url)
            or not re.fullmatch(
                r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                accepted_retrieved,
            )
            or pd.isna(
                pd.to_datetime(
                    accepted_retrieved,
                    format="%Y-%m-%dT%H:%M:%SZ",
                    errors="coerce",
                    utc=True,
                )
            )
        ):
            return False, {}
        relative = Path(spec.local_relative_path)
        if relative.is_absolute():
            return False, {}
        accepted_path = (root / relative).resolve()
        try:
            accepted_path.relative_to(root)
        except ValueError:
            return False, {}
        if (
            not accepted_path.is_file()
            or accepted_path.stat().st_size != int(accepted_bytes)
            or sha256_file(accepted_path) != accepted_sha
        ):
            return False, {}
        row = manifest.loc[source_id]
        if (
            Path(str(row["path"])).resolve() != accepted_path
            or int(row["byte_size"]) != int(accepted_bytes)
            or str(row["sha256"]).casefold() != accepted_sha
            or str(row["source_url"]) != accepted_url
            or str(row["retrieved_at_utc"]) != accepted_retrieved
        ):
            return False, {}
    return True, catalog


def _one_catalog_source(
    catalog: Mapping[str, object],
    *,
    source_family: str,
    period_start: str | None = None,
) -> tuple[str, object] | None:
    matches = [
        (source_id, spec)
        for source_id, spec in catalog.items()
        if getattr(spec, "source_family", None) == source_family
        and (
            period_start is None
            or getattr(spec, "period_start", None) == period_start
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _canonical_price_source_field_contract(
    regional: pd.DataFrame,
    timeline: pd.DataFrame,
    catalog: Mapping[str, object],
) -> bool:
    records: list[dict[str, object]] = []
    regional_records: list[dict[str, object]] = []
    for frame_name, frame in (("regional", regional), ("timeline", timeline)):
        selected = (
            frame.loc[~frame["scenario_id"].eq("S4")]
            if frame_name == "regional"
            else frame
        )
        for row in selected.itertuples(index=False):
            matched = (
                _one_catalog_source(catalog, source_family="desnz_oil")
                if getattr(row, "fuel") == "heating_oil"
                else _one_catalog_source(
                    catalog,
                    source_family="ofgem_cap",
                    period_start=getattr(row, "period_start"),
                )
            )
            if matched is None:
                return False
            source_id, spec = matched
            source_version = str(getattr(row, "source_version")).strip()
            source_sheet = str(getattr(row, "source_sheet")).strip()
            parser_versions = re.findall(
                r"\bv\d+(?:\.\d+)*\b",
                str(getattr(spec, "parser_family", "")),
            )
            if (
                not source_version
                or not source_sheet
                or (
                    parser_versions
                    and source_version != parser_versions[-1]
                )
            ):
                return False
            raw_vat_status = str(getattr(row, "raw_vat_status")).strip()
            vat_multiplier = float(getattr(row, "vat_multiplier"))
            catalog_vat = str(getattr(spec, "raw_vat_status", "")).strip()
            if (
                catalog_vat in {"ex_vat", "inc_vat"}
                and raw_vat_status != catalog_vat
            ):
                return False
            record = {
                "source_id": source_id,
                "source_version": source_version,
                "source_sheet": source_sheet,
                "raw_vat_status": raw_vat_status,
                "vat_multiplier": vat_multiplier,
            }
            records.append(record)
            if frame_name == "regional":
                regional_records.append(
                    {
                        **record,
                        "payment_method": getattr(row, "payment_method"),
                        "meter_type": getattr(row, "meter_type"),
                        "fuel": getattr(row, "fuel"),
                        "source_sheet": source_sheet,
                    }
                )
    evidence = pd.DataFrame(records)
    if evidence.empty:
        return False
    for _, group in evidence.groupby("source_id", sort=False):
        if (
            group["source_version"].nunique(dropna=False) != 1
            or group["source_sheet"].nunique(dropna=False) != 1
            or group["raw_vat_status"].nunique(dropna=False) != 1
            or group["vat_multiplier"].nunique(dropna=False) != 1
        ):
            return False
    regional_evidence = pd.DataFrame(regional_records)
    if (
        not regional_evidence.empty
        and regional_evidence.groupby(
            ["source_id", "payment_method", "meter_type", "fuel"],
            dropna=False,
        )["source_sheet"]
        .nunique(dropna=False)
        .gt(1)
        .any()
    ):
        return False

    keys = ["ofgem_region", "payment_method", "fuel"]
    s3 = regional.loc[regional["scenario_id"].eq("S3")]
    s4 = regional.loc[regional["scenario_id"].eq("S4")]
    if len(s3) != 84 or len(s4) != 84:
        return False
    s3_lookup = s3.set_index(keys, verify_integrity=True)
    for row in s4.itertuples(index=False):
        key = (row.ofgem_region, row.payment_method, row.fuel)
        source_row = s3_lookup.loc[key]
        sheets = _decoded_components(row.source_sheet)
        versions = _decoded_components(row.source_version)
        if (
            sheets is None
            or versions is None
            or set(sheets) != {"standing", "unit"}
            or set(versions) != {"standing", "unit"}
            or sheets["standing"] != source_row["source_sheet"]
            or sheets["unit"] != row.payment_method
            or versions["standing"] != source_row["source_version"]
            or versions["unit"] is not None
            or row.raw_vat_status != "ex_vat"
            or not math.isclose(
                float(row.vat_multiplier),
                1.05,
                rel_tol=0.0,
                abs_tol=NUMERIC_ABS_TOLERANCE,
            )
        ):
            return False
    return True


def _source_semantics(
    source_manifest: pd.DataFrame,
    regional: pd.DataFrame,
    timeline: pd.DataFrame,
    *,
    canonical: bool,
    accepted_catalog: Mapping[str, object] | None,
) -> bool:
    if not _valid_manifest_metadata(source_manifest):
        return False
    if canonical:
        if not accepted_catalog:
            return False
        manifest_by_id = source_manifest.set_index(
            "source_id", verify_integrity=True
        )
        epg_source = _one_catalog_source(
            accepted_catalog, source_family="govuk_epg"
        )
        s3_source = _one_catalog_source(
            accepted_catalog,
            source_family="ofgem_cap",
            period_start="2022-10-01",
        )
        oil_source = _one_catalog_source(
            accepted_catalog, source_family="desnz_oil"
        )
        if epg_source is None or s3_source is None or oil_source is None:
            return False
        for row in regional.itertuples(index=False):
            if row.scenario_id == "S4":
                component_keys = {
                    frozenset(
                        _decoded_components(getattr(row, field_name)) or {}
                    )
                    for field_name in ("source_file", "source_url", "sha256")
                }
                if component_keys != {frozenset({"standing", "unit"})}:
                    return False
                if not _row_component_matches_source(
                    row,
                    manifest_by_id.loc[epg_source[0]],
                    "unit",
                ) or not _row_component_matches_source(
                    row,
                    manifest_by_id.loc[s3_source[0]],
                    "standing",
                ):
                    return False
            else:
                matched = (
                    oil_source
                    if row.fuel == "heating_oil"
                    else _one_catalog_source(
                        accepted_catalog,
                        source_family="ofgem_cap",
                        period_start=row.period_start,
                    )
                )
                if matched is None:
                    return False
                if not _row_component_matches_source(
                    row, manifest_by_id.loc[matched[0]]
                ):
                    return False
        for row in timeline.itertuples(index=False):
            matched = _one_catalog_source(
                accepted_catalog,
                source_family="ofgem_cap",
                period_start=row.period_start,
            )
            if matched is None:
                return False
            if not _row_component_matches_source(
                row, manifest_by_id.loc[matched[0]]
            ):
                return False
    scenario_contract = {
        scenario.scenario_id: (
            scenario.period_start,
            scenario.period_end,
            scenario.label,
        )
        for scenario in PRICE_SCENARIOS
    }
    if not set(regional.get("scenario_id", ())).issubset(scenario_contract):
        return False
    for row in regional.itertuples(index=False):
        expected = scenario_contract.get(row.scenario_id)
        if expected is None or (row.period_start, row.period_end) != expected[:2]:
            return False
    common_required = (
        "source_file",
        "source_sheet",
        "source_url",
        "source_version",
        "sha256",
        "raw_vat_status",
        "vat_multiplier",
        "canonical_vat_status",
        "price_currency",
    )
    for frame in (regional, timeline):
        if not set(common_required).issubset(frame.columns):
            return False
        if not all(_not_blank(frame[column]) for column in common_required if column != "vat_multiplier"):
            return False
        if not frame["canonical_vat_status"].eq("inc_vat").all():
            return False
        if not frame["price_currency"].eq("GBP").all():
            return False
        multiplier = pd.to_numeric(frame["vat_multiplier"], errors="coerce")
        if not np.isfinite(multiplier).all() or (multiplier <= 0).any():
            return False
        if not all(
            _row_provenance_matches_manifest(row, source_manifest)
            for row in frame.itertuples(index=False)
        ):
            return False
    regulated = regional["fuel"].isin(["electricity", "gas"])
    if not regional.loc[regulated, "unit_rate_unit"].eq(
        "p_per_kwh_inc_vat"
    ).all():
        return False
    if not regional.loc[regulated, "standing_charge_unit"].eq(
        "p_per_day_inc_vat"
    ).all():
        return False
    oil = regional["fuel"].eq("heating_oil")
    if not regional.loc[oil, "oil_price_unit"].eq(
        "p_per_litre_inc_vat"
    ).all():
        return False
    if not timeline["unit_rate_unit"].eq("p_per_kwh_inc_vat").all():
        return False
    if not timeline["standing_charge_unit"].eq("p_per_day_inc_vat").all():
        return False
    if canonical and not _canonical_price_source_field_contract(
        regional, timeline, accepted_catalog or {}
    ):
        return False
    return True


def _regional_keys(regional: pd.DataFrame) -> bool:
    required = {"scenario_id", "ofgem_region", "payment_method", "fuel"}
    if not required.issubset(regional.columns):
        return False
    regulated = regional[regional["scenario_id"].isin(REGULATED_SCENARIOS)]
    key = ["scenario_id", "ofgem_region", "payment_method", "fuel"]
    if regulated.duplicated(key).any():
        return False
    # All 14 regions, three payments, and two fuels are required.
    from .config import OFGEM_REGIONS

    expected = {
        (scenario, region, payment, fuel)
        for scenario in REGULATED_SCENARIOS
        for region in OFGEM_REGIONS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    actual = set(regulated[key].itertuples(index=False, name=None))
    oil = regional[regional["scenario_id"].isin(OIL_SCENARIOS)]
    return (
        actual == expected
        and len(oil) == 2
        and oil["scenario_id"].tolist() == list(OIL_SCENARIOS)
    )


def _prices_plausible(regional: pd.DataFrame, timeline: pd.DataFrame) -> bool:
    for frame in (regional, timeline):
        regulated = frame[frame["fuel"].isin(("gas", "electricity"))]
        for fuel in ("gas", "electricity"):
            part = regulated[regulated["fuel"].eq(fuel)]
            for column, bounds in PRICE_PLAUSIBILITY_BOUNDS[fuel].items():
                if column not in part:
                    return False
                values = pd.to_numeric(part[column], errors="coerce")
                if (
                    not np.isfinite(values).all()
                    or not values.between(*bounds, inclusive="both").all()
                ):
                    return False
    oil = regional[regional["fuel"].eq("heating_oil")]
    values = pd.to_numeric(oil["oil_p_per_litre_inc_vat"], errors="coerce")
    bounds = PRICE_PLAUSIBILITY_BOUNDS["heating_oil"][
        "oil_p_per_litre_inc_vat"
    ]
    return bool(
        np.isfinite(values).all()
        and values.between(*bounds, inclusive="both").all()
    )


def _s4_reconstructs(
    regional: pd.DataFrame,
    reconciliation: pd.DataFrame,
    epg_rows: pd.DataFrame,
    source_manifest: pd.DataFrame,
    *,
    canonical: bool,
    accepted_catalog: Mapping[str, object] | None,
) -> bool:
    keys = ["ofgem_region", "payment_method", "fuel"]
    s3 = regional[regional["scenario_id"].eq("S3")]
    s4 = regional[regional["scenario_id"].eq("S4")]
    if canonical:
        if not accepted_catalog:
            return False
        epg_source = _one_catalog_source(
            accepted_catalog, source_family="govuk_epg"
        )
        if epg_source is None:
            return False
        manifest_match = source_manifest[
            source_manifest["source_id"].eq(epg_source[0])
        ]
        if len(manifest_match) != 1:
            return False
        try:
            evidence_rows = load_epg_regional_rates(
                Path(str(manifest_match.iloc[0]["path"])), s3
            )
        except (OSError, TypeError, ValueError):
            return False
    else:
        evidence_rows = epg_rows
    epg_required = {
        *keys,
        "unit_rate_p_per_kwh_inc_vat",
        "source_file",
        "source_url",
        "sha256",
    }
    if (
        len(s3) != 84
        or len(s4) != 84
        or len(evidence_rows) != 84
        or not epg_required.issubset(evidence_rows)
        or s3.duplicated(keys).any()
        or s4.duplicated(keys).any()
        or evidence_rows.duplicated(keys).any()
        or set(s3[keys].itertuples(index=False, name=None))
        != set(s4[keys].itertuples(index=False, name=None))
        or set(s4[keys].itertuples(index=False, name=None))
        != set(evidence_rows[keys].itertuples(index=False, name=None))
        or not all(
            _row_provenance_matches_manifest(row, source_manifest)
            for row in evidence_rows.itertuples(index=False)
        )
    ):
        return False
    if canonical and not all(
            _row_component_matches_source(
                row, manifest_match.iloc[0]
            )
            for row in evidence_rows.itertuples(index=False)
    ):
        return False
    merged = s4.merge(
        s3[keys + ["standing_p_per_day_inc_vat"]].merge(
            evidence_rows[keys + ["unit_rate_p_per_kwh_inc_vat"]],
            on=keys,
            validate="one_to_one",
        ),
        on=keys,
        validate="one_to_one",
        suffixes=("_s4", "_official"),
    )
    if not np.allclose(
        pd.to_numeric(
            merged["standing_p_per_day_inc_vat_s4"], errors="coerce"
        ).to_numpy(dtype=float),
        pd.to_numeric(
            merged["standing_p_per_day_inc_vat_official"], errors="coerce"
        ).to_numpy(dtype=float),
        rtol=NUMERIC_REL_TOLERANCE,
        atol=NUMERIC_ABS_TOLERANCE,
    ) or not np.allclose(
        pd.to_numeric(
            merged["unit_rate_p_per_kwh_inc_vat_s4"], errors="coerce"
        ).to_numpy(dtype=float),
        pd.to_numeric(
            merged["unit_rate_p_per_kwh_inc_vat_official"],
            errors="coerce",
        ).to_numpy(dtype=float),
        rtol=NUMERIC_REL_TOLERANCE,
        atol=NUMERIC_ABS_TOLERANCE,
    ):
        return False
    if not _is_strict_bool(s4["hybrid_source_flag"]) or not s4[
        "hybrid_source_flag"
    ].all():
        return False
    if not {"reconciliation_type", "reconciles"}.issubset(reconciliation):
        return False
    recon = reconciliation[
        reconciliation["reconciliation_type"].eq("s4_hybrid_reconstruction")
    ]
    return bool(
        len(recon) == 84
        and _is_strict_bool(recon["reconciles"])
        and recon["reconciles"].all()
    )


def _zero_proxy_fallback(
    regional: pd.DataFrame,
    timeline: pd.DataFrame,
    reconciliation: pd.DataFrame,
) -> tuple[bool, int]:
    invalid = 0
    count = 0
    for frame in (regional, timeline):
        for column in ("parser_fallback_flag", "proxy_flag"):
            if column not in frame or not _is_strict_bool(frame[column]):
                invalid += 1
            else:
                count += int(frame[column].sum())
    if "proxy_row_count" in reconciliation:
        proxy = pd.to_numeric(
            reconciliation["proxy_row_count"], errors="coerce"
        ).fillna(0)
        if not np.isfinite(proxy).all() or (proxy < 0).any():
            invalid += 1
        else:
            count += int(proxy.sum())
    return invalid == 0 and count == 0, count + invalid


def _timeline_contract(timeline: pd.DataFrame, expected_periods: int) -> bool:
    keys = ["period_start", "period_end", "fuel"]
    if not set(keys).issubset(timeline) or timeline.duplicated(keys).any():
        return False
    observed_pairs = list(
        timeline[["period_start", "period_end"]]
        .drop_duplicates()
        .sort_values("period_start", kind="stable")
        .itertuples(index=False, name=None)
    )
    expected_pairs = [
        (period.period_start, period.period_end) for period in CAP_PERIODS
    ]
    if observed_pairs != expected_pairs or len(observed_pairs) != expected_periods:
        return False
    for (_, previous_end), (next_start, _) in zip(
        observed_pairs, observed_pairs[1:]
    ):
        if date.fromisoformat(previous_end) + timedelta(days=1) != date.fromisoformat(
            next_start
        ):
            return False
    counts = timeline.groupby(["period_start", "period_end"])["fuel"].agg(
        lambda values: set(values)
    )
    return bool(
        counts.map(lambda fuels: fuels == {"electricity", "gas"}).all()
        and timeline["payment_method"].eq("Direct Debit").all()
        and timeline["price_geography"].eq("GB average").all()
    )


def _sample_contract(
    bridge: pd.DataFrame, expectations: QAExpectations
) -> tuple[bool, dict[str, int]]:
    actual = {"property_rows": len(bridge)}
    expected = {
        "property_rows": expectations.property_rows,
        "sample_coverage": expectations.sample_coverage_rows,
        "sample_valid10": expectations.sample_valid10_rows,
        "sample_strict_uprn": expectations.sample_strict_uprn_rows,
        "sample_valid10_strict_uprn": (
            expectations.sample_valid10_strict_uprn_rows
        ),
    }
    for column in SAMPLE_COLUMNS:
        if column not in bridge or not _is_strict_bool(bridge[column]):
            actual[column] = -1
        else:
            actual[column] = int(bridge[column].sum())
    return actual == expected, actual


def _geography_contract(
    bridge: pd.DataFrame,
    lsoa_qa: pd.DataFrame,
    lad_qa: pd.DataFrame,
    expectations: QAExpectations,
) -> tuple[bool, dict[str, int]]:
    required = {"ladcd", "lsoa21cd", "msoa21cd"}
    if not required.issubset(bridge):
        return False, {}
    actual = {
        "lad_count": int(bridge["ladcd"].nunique()),
        "lsoa_count": int(bridge["lsoa21cd"].nunique()),
        "msoa_count": int(bridge["msoa21cd"].nunique()),
        "lsoa_qa_count": (
            int(lsoa_qa["lsoa21cd"].nunique())
            if "lsoa21cd" in lsoa_qa
            else -1
        ),
        "lad_qa_count": (
            int(lad_qa["ladcd"].nunique()) if "ladcd" in lad_qa else -1
        ),
    }
    expected = {
        "lad_count": expectations.lad_count,
        "lsoa_count": expectations.lsoa_count,
        "msoa_count": expectations.msoa_count,
        "lsoa_qa_count": expectations.lsoa_count,
        "lad_qa_count": expectations.lad_count,
    }
    return actual == expected, actual


def _regulated_assignments(bridge: pd.DataFrame) -> tuple[bool, int]:
    required_columns = (
        "canonical_price_carrier",
        "ofgem_region",
        "gsp_group",
        "price_region_required_flag",
    )
    if not set(required_columns).issubset(bridge):
        return False, len(bridge)
    required = bridge["canonical_price_carrier"].isin(REGION_REQUIRED_CARRIERS)
    invalid = (
        bridge.loc[required, ["ofgem_region", "gsp_group"]].isna().any(axis=1)
        | bridge.loc[required, ["ofgem_region", "gsp_group"]]
        .astype("string")
        .apply(lambda series: series.str.strip().eq(""))
        .any(axis=1)
    )
    semantics = (
        _is_strict_bool(bridge["price_region_required_flag"])
        and bridge["price_region_required_flag"].eq(required).all()
    )
    return bool(not invalid.any() and semantics), int(invalid.sum())


def _six_lad_arithmetic(common: pd.DataFrame, regional: pd.DataFrame) -> bool:
    required = {
        "row_role",
        "scenario_id",
        "payment_method",
        "fuel",
        "ladcd",
        "lad_weight",
        "contribution_region",
        "unit_rate_p_per_kwh_inc_vat",
        "standing_p_per_day_inc_vat",
        "weighted_unit_rate",
        "weighted_standing_charge",
    }
    if not required.issubset(common):
        return False
    if set(common["row_role"]) != {"lad_contribution", "common_reference"}:
        return False
    contributions = common[common["row_role"].eq("lad_contribution")]
    aggregates = common[common["row_role"].eq("common_reference")]
    combo = ["scenario_id", "payment_method", "fuel"]
    expected_combos = {
        (scenario, payment, fuel)
        for scenario in REGULATED_SCENARIOS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    if (
        len(contributions) != 288
        or len(aggregates) != 48
        or set(
            contributions[combo].itertuples(index=False, name=None)
        ) != expected_combos
        or set(aggregates[combo].itertuples(index=False, name=None))
        != expected_combos
        or contributions.duplicated(combo + ["ladcd"]).any()
        or aggregates.duplicated(combo).any()
    ):
        return False
    regional_keys = [
        "scenario_id",
        "ofgem_region",
        "payment_method",
        "fuel",
    ]
    regional_lookup = regional.set_index(regional_keys, verify_integrity=False)
    aligned_columns = (
        "unit_rate_p_per_kwh_inc_vat",
        "standing_p_per_day_inc_vat",
        "source_file",
        "source_sheet",
        "source_url",
        "source_version",
        "sha256",
        "parser_fallback_flag",
        "proxy_flag",
        "hybrid_source_flag",
    )
    for key, group in contributions.groupby(combo, sort=False):
        if (
            len(group) != 6
            or set(group["ladcd"]) != set(COMMON_REFERENCE_REGIONS)
            or not np.allclose(
                pd.to_numeric(group["lad_weight"]),
                1 / 6,
                rtol=NUMERIC_REL_TOLERANCE,
                atol=NUMERIC_ABS_TOLERANCE,
            )
        ):
            return False
        for row in group.itertuples(index=False):
            if (
                row.contribution_region
                != COMMON_REFERENCE_REGIONS[row.ladcd]
                or row.ofgem_region != row.contribution_region
            ):
                return False
            regional_key = (
                row.scenario_id,
                row.contribution_region,
                row.payment_method,
                row.fuel,
            )
            if regional_key not in regional_lookup.index:
                return False
            source_row = regional_lookup.loc[regional_key]
            if isinstance(source_row, pd.DataFrame):
                return False
            for column in aligned_columns:
                contribution_value = getattr(row, column)
                source_value = source_row[column]
                if column in {
                    "unit_rate_p_per_kwh_inc_vat",
                    "standing_p_per_day_inc_vat",
                }:
                    if not math.isclose(
                        float(contribution_value),
                        float(source_value),
                        rel_tol=NUMERIC_REL_TOLERANCE,
                        abs_tol=NUMERIC_ABS_TOLERANCE,
                    ):
                        return False
                elif contribution_value != source_value:
                    return False
            if not math.isclose(
                float(row.weighted_unit_rate),
                float(row.unit_rate_p_per_kwh_inc_vat) / 6,
                rel_tol=NUMERIC_REL_TOLERANCE,
                abs_tol=NUMERIC_ABS_TOLERANCE,
            ) or not math.isclose(
                float(row.weighted_standing_charge),
                float(row.standing_p_per_day_inc_vat) / 6,
                rel_tol=NUMERIC_REL_TOLERANCE,
                abs_tol=NUMERIC_ABS_TOLERANCE,
            ):
                return False
        match = aggregates
        for column, value in zip(combo, key):
            match = match[match[column].eq(value)]
        if len(match) != 1:
            return False
        aggregate = match.iloc[0]
        if not math.isclose(
            float(aggregate["unit_rate_p_per_kwh_inc_vat"]),
            math.fsum(group["weighted_unit_rate"]),
            rel_tol=NUMERIC_REL_TOLERANCE,
            abs_tol=NUMERIC_ABS_TOLERANCE,
        ) or not math.isclose(
            float(aggregate["standing_p_per_day_inc_vat"]),
            math.fsum(group["weighted_standing_charge"]),
            rel_tol=NUMERIC_REL_TOLERANCE,
            abs_tol=NUMERIC_ABS_TOLERANCE,
        ):
            return False
    return True


def _carrier_contract(
    bridge: pd.DataFrame,
    crosswalk: pd.DataFrame,
    foundation_fuel_evidence: pd.DataFrame,
    authoritative_crosswalk: pd.DataFrame,
    expected_rows: int,
    *,
    canonical: bool,
) -> bool:
    required = {
        "raw_main_fuel",
        "canonical_price_carrier",
        "regulated_price_supported_flag",
        "price_branch",
        "review_status",
    }
    if canonical:
        try:
            trusted_crosswalk = load_carrier_crosswalk(
                DEFAULT_CARRIER_CROSSWALK_PATH
            )
            trusted_foundation = pd.read_parquet(
                DEFAULT_FOUNDATION_MASTER,
                columns=["property_id", "main_fuel"],
            )
        except (OSError, TypeError, ValueError, KeyError):
            return False
    else:
        trusted_crosswalk = authoritative_crosswalk
        trusted_foundation = foundation_fuel_evidence
    bridge_required = {
        "property_id",
        "main_fuel",
        "canonical_price_carrier",
        "regulated_price_supported_flag",
        "price_region_required_flag",
    }
    evidence_required = {"property_id", "main_fuel"}
    if (
        not required.issubset(crosswalk)
        or not bridge_required.issubset(bridge)
        or not evidence_required.issubset(trusted_foundation)
        or len(crosswalk) != expected_rows
        or tuple(trusted_crosswalk.columns) != tuple(crosswalk.columns)
        or len(trusted_crosswalk) != expected_rows
        or crosswalk["raw_main_fuel"].duplicated().any()
        or trusted_crosswalk["raw_main_fuel"].duplicated().any()
        or trusted_foundation["property_id"].duplicated().any()
        or not _is_strict_bool(crosswalk["regulated_price_supported_flag"])
        or not _is_strict_bool(bridge["regulated_price_supported_flag"])
        or not _is_strict_bool(bridge["price_region_required_flag"])
        or not crosswalk["review_status"].eq("reviewed").all()
    ):
        return False
    published = crosswalk.sort_values(
        "raw_main_fuel", kind="stable"
    ).reset_index(drop=True)
    authoritative = trusted_crosswalk.sort_values(
        "raw_main_fuel", kind="stable"
    ).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            published,
            authoritative,
            check_dtype=False,
            check_like=False,
        )
    except AssertionError:
        return False
    bridge_fuels = bridge[["property_id", "main_fuel"]].sort_values(
        "property_id", kind="stable"
    ).reset_index(drop=True)
    evidence = trusted_foundation[
        ["property_id", "main_fuel"]
    ].sort_values("property_id", kind="stable").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            bridge_fuels, evidence, check_dtype=False, check_like=False
        )
    except AssertionError:
        return False
    if set(crosswalk["raw_main_fuel"]) != set(evidence["main_fuel"]):
        return False
    expected_branch = crosswalk["canonical_price_carrier"].map(BRANCH_BY_CARRIER)
    expected_support = crosswalk["canonical_price_carrier"].isin(
        SUPPORTED_CARRIERS
    )
    if (
        not crosswalk["price_branch"].eq(expected_branch).all()
        or not crosswalk["regulated_price_supported_flag"]
        .eq(expected_support)
        .all()
    ):
        return False
    mapped = bridge.merge(
        crosswalk[
            [
                "raw_main_fuel",
                "canonical_price_carrier",
                "regulated_price_supported_flag",
            ]
        ],
        left_on="main_fuel",
        right_on="raw_main_fuel",
        how="left",
        validate="many_to_one",
        suffixes=("_bridge", "_crosswalk"),
    )
    expected_region_required = mapped[
        "canonical_price_carrier_crosswalk"
    ].isin(REGION_REQUIRED_CARRIERS)
    return bool(
        not mapped["raw_main_fuel"].isna().any()
        and mapped["canonical_price_carrier_bridge"].eq(
            mapped["canonical_price_carrier_crosswalk"]
        ).all()
        and mapped["regulated_price_supported_flag_bridge"].eq(
            mapped["regulated_price_supported_flag_crosswalk"]
        ).all()
        and mapped["price_region_required_flag"].eq(
            expected_region_required
        ).all()
    )


def _unsupported_contract(
    bridge: pd.DataFrame, crosswalk: pd.DataFrame
) -> bool:
    unsupported_raw = set(
        crosswalk.loc[
            ~crosswalk["regulated_price_supported_flag"], "raw_main_fuel"
        ]
    )
    unsupported = bridge["main_fuel"].isin(unsupported_raw)
    if not unsupported.any():
        return True
    region_fields = ["ofgem_region", "gsp_group", "assignment_method"]
    return bool(
        bridge.loc[unsupported, region_fields].isna().all().all()
        and not bridge.loc[unsupported, "price_region_required_flag"].any()
        and not bridge.loc[
            unsupported, "regulated_price_supported_flag"
        ].any()
    )


def _privacy_contract(public_frames: Sequence[pd.DataFrame]) -> bool:
    try:
        for index, frame in enumerate(public_frames):
            assert_public_columns_safe(frame, f"public_frame_{index}")
    except ValueError:
        return False
    return True


def _public_boolean_contract(
    public_frames: Mapping[str, pd.DataFrame],
) -> bool:
    for name, columns in PUBLIC_BOOLEAN_COLUMNS.items():
        frame = public_frames.get(name)
        if frame is None:
            continue
        for column in columns:
            if column not in frame or not _is_strict_bool(frame[column]):
                return False
    reconciliation = public_frames.get("price_source_reconciliation")
    if reconciliation is not None:
        if "reconciles" not in reconciliation:
            return False
        present = reconciliation["reconciles"].dropna()
        if not present.map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).all():
            return False
    return True


def _scenario_labels(registry: pd.DataFrame) -> bool:
    required = {
        "scenario_id",
        "scenario_label",
        "scenario_role",
        "period_start",
        "period_end",
    }
    if not required.issubset(registry) or registry["scenario_id"].duplicated().any():
        return False
    expected = {
        scenario.scenario_id: (
            scenario.label,
            scenario.role,
            scenario.period_start,
            scenario.period_end,
        )
        for scenario in PRICE_SCENARIOS
    }
    actual = {
        row.scenario_id: (
            row.scenario_label,
            row.scenario_role,
            row.period_start,
            row.period_end,
        )
        for row in registry.itertuples(index=False)
    }
    return actual == expected


def _boundary_checks(postcode_crosswalk: pd.DataFrame) -> list[QACheck]:
    if tuple(postcode_crosswalk.columns) != RESTRICTED_COLUMNS:
        return [
            _hard(
                "restricted_geography_schema",
                False,
                list(postcode_crosswalk.columns),
                list(RESTRICTED_COLUMNS),
                "Restricted postcode geography must use the locked schema.",
            )
        ]
    distance = pd.to_numeric(
        postcode_crosswalk["distance_to_region_boundary_m"], errors="coerce"
    )
    ambiguous = postcode_crosswalk["boundary_ambiguity_flag"]
    disagreement = postcode_crosswalk["dno_gsp_disagreement_flag"]
    booleans_valid = _is_strict_bool(ambiguous) and _is_strict_bool(disagreement)
    if not booleans_valid:
        return [
            _hard(
                "restricted_geography_boolean_types",
                False,
                "invalid",
                "strict bool",
                "Boundary and disagreement flags must be strict booleans.",
            )
        ]
    matched = ~postcode_crosswalk["ofgem_region"].isna()
    expected_ambiguous = matched & distance.notna() & distance.le(
        BOUNDARY_AMBIGUITY_METRES
    )
    flag_contract = ambiguous.eq(expected_ambiguous).all()
    compared = (
        postcode_crosswalk["ofgem_region"].notna()
        & postcode_crosswalk["dno_gsp_region"].notna()
    )
    same_region = postcode_crosswalk["ofgem_region"].astype("string").eq(
        postcode_crosswalk["dno_gsp_region"].astype("string")
    ).fillna(False)
    actual_disagreement = compared & ~same_region
    disagreement_contract = disagreement.eq(actual_disagreement).all()
    near_disagreement = actual_disagreement & distance.notna() & distance.le(
        BOUNDARY_AMBIGUITY_METRES
    )
    far_disagreement = actual_disagreement & (
        distance.isna() | distance.gt(BOUNDARY_AMBIGUITY_METRES)
    )
    return [
        _hard(
            "boundary_flag_distance_contract",
            bool(flag_contract),
            int((ambiguous != expected_ambiguous).sum()),
            0,
            "Boundary ambiguity is exactly distance <= 100 m for matched rows.",
        ),
        _warn(
            "boundary_ambiguity_within_100m",
            int(ambiguous.sum()),
            "Postcode assignments at or within the 100 m DNO boundary threshold.",
        ),
        _hard(
            "dno_gsp_disagreement_flag_contract",
            bool(disagreement_contract),
            int((disagreement != actual_disagreement).sum()),
            0,
            "The disagreement flag is recomputed from DNO and GSP regions.",
        ),
        _warn(
            "dno_gsp_disagreement_within_100m",
            int(near_disagreement.sum()),
            "DNO/GSP disagreements are visible only within the 100 m boundary band.",
        ),
        _hard(
            "dno_gsp_disagreement_beyond_100m",
            not far_disagreement.any(),
            int(far_disagreement.sum()),
            0,
            "Any DNO/GSP disagreement beyond 100 m blocks publication.",
        ),
    ]


def _statistical_boundary_checks(audit: pd.DataFrame) -> list[QACheck]:
    required = {
        "foundation_ladcd",
        "foundation_lsoa21cd",
        *MISMATCH_COLUMNS,
    }
    if not required.issubset(audit):
        return [
            _hard(
                "statistical_boundary_audit_schema",
                False,
                sorted(audit.columns),
                sorted(required),
                "Row-level Task 5 statistical-boundary flags are required.",
            )
        ]
    for column in MISMATCH_COLUMNS:
        if not _is_strict_bool(audit[column]):
            return [
                _hard(
                    "statistical_boundary_audit_boolean_types",
                    False,
                    column,
                    "strict bool",
                    "Statistical-boundary mismatch flags must be strict booleans.",
                )
            ]
    checks: list[QACheck] = []
    for column in MISMATCH_COLUMNS:
        level = "LSOA" if "lsoa" in column else "LAD"
        code_column = (
            "foundation_lsoa21cd"
            if level == "LSOA"
            else "foundation_ladcd"
        )
        counts = audit.groupby(code_column, sort=True)[column].sum()
        for code, count in counts.items():
            checks.append(
                _warn(
                    "statistical_boundary_mismatch",
                    int(count),
                    "Mismatch is reported without rewriting foundation codes.",
                    scope=f"{level}:{code}:{column}",
                )
            )
    return checks


def _statistical_boundary_contract(
    audit: pd.DataFrame,
    bridge: pd.DataFrame,
    postcode_crosswalk: pd.DataFrame,
    expectations: QAExpectations,
) -> tuple[bool, dict[str, int]]:
    required = {
        "postcode_norm",
        "foundation_ladcd",
        "foundation_lsoa21cd",
        *MISMATCH_COLUMNS,
    }
    actual = {
        "rows": len(audit),
        "unique_postcodes": (
            int(audit["postcode_norm"].nunique())
            if "postcode_norm" in audit
            else -1
        ),
        "lad_count": (
            int(audit["foundation_ladcd"].nunique())
            if "foundation_ladcd" in audit
            else -1
        ),
        "lsoa_count": (
            int(audit["foundation_lsoa21cd"].nunique())
            if "foundation_lsoa21cd" in audit
            else -1
        ),
    }
    expected = {
        "rows": expectations.unique_postcodes,
        "unique_postcodes": expectations.unique_postcodes,
        "lad_count": expectations.lad_count,
        "lsoa_count": expectations.lsoa_count,
    }
    if not required.issubset(audit):
        return False, actual
    strings_valid = all(
        _not_blank(audit[column])
        for column in (
            "postcode_norm",
            "foundation_ladcd",
            "foundation_lsoa21cd",
        )
    )
    booleans_valid = all(
        _is_strict_bool(audit[column]) for column in MISMATCH_COLUMNS
    )
    keys_valid = not audit["postcode_norm"].duplicated().any()
    code_sets_valid = bool(
        {"ladcd", "lsoa21cd"}.issubset(bridge)
        and set(audit["foundation_ladcd"].astype("string"))
        == set(bridge["ladcd"].astype("string"))
        and set(audit["foundation_lsoa21cd"].astype("string"))
        == set(bridge["lsoa21cd"].astype("string"))
    )
    postcode_sets_valid = bool(
        "postcode_norm" in postcode_crosswalk
        and set(audit["postcode_norm"].astype("string"))
        == set(postcode_crosswalk["postcode_norm"].astype("string"))
    )
    return (
        actual == expected
        and strings_valid
        and booleans_valid
        and keys_valid
        and code_sets_valid
        and postcode_sets_valid,
        actual,
    )


def run_hard_qa(
    *,
    source_manifest: pd.DataFrame,
    regional_price_spine: pd.DataFrame,
    common_price_spine: pd.DataFrame,
    contextual_timeline: pd.DataFrame,
    property_bridge: pd.DataFrame,
    postcode_crosswalk: pd.DataFrame,
    lsoa_region_qa: pd.DataFrame,
    lad_region_qa: pd.DataFrame,
    fuel_carrier_crosswalk: pd.DataFrame,
    scenario_registry: pd.DataFrame,
    price_source_reconciliation: pd.DataFrame,
    official_epg_rows: pd.DataFrame,
    foundation_fuel_evidence: pd.DataFrame,
    authoritative_carrier_crosswalk: pd.DataFrame,
    statistical_boundary_audit: pd.DataFrame,
    foundation_row_count: int,
    canonical: bool = True,
    expectations: QAExpectations | None = None,
) -> list[QACheck]:
    """Run all publication gates without allowing canonical count overrides."""
    if type(canonical) is not bool:
        raise TypeError("canonical must be bool")
    if type(foundation_row_count) is not int or foundation_row_count <= 0:
        raise TypeError("foundation_row_count must be a positive int")
    if canonical:
        if (
            expectations is not None
            and expectations != CANONICAL_QA_EXPECTATIONS
        ):
            raise ValueError("canonical expectations cannot be overridden")
        expected = CANONICAL_QA_EXPECTATIONS
    else:
        if expectations is None:
            raise ValueError("noncanonical fixture mode requires expectations")
        expected = expectations

    if canonical:
        catalog_ok, accepted_catalog = _canonical_catalog_contract(
            source_manifest, expected.source_ids
        )
    else:
        catalog_ok, accepted_catalog = True, {}
    checks: list[QACheck] = [
        _hard(
            "canonical_source_catalog_acceptance",
            catalog_ok,
            "validated" if catalog_ok else "invalid",
            (
                "accepted URL, UTC retrieval, exact repository path, "
                "byte count, and final-byte SHA-256"
                if canonical
                else "explicit noncanonical fixture"
            ),
            "Canonical sources must equal the repository-locked acceptance catalog.",
        )
    ]
    source_ok, valid_sources = _source_presence_hash(
        source_manifest, expected.source_ids
    )
    checks.append(
        _hard(
            "source_presence_and_hash",
            source_ok,
            valid_sources,
            len(source_manifest),
            "Every source must exist and match its recorded final-byte SHA-256.",
        )
    )
    checks.append(
        _hard(
            "source_schema_period_version_units_vat",
            _source_semantics(
                source_manifest,
                regional_price_spine,
                contextual_timeline,
                canonical=canonical,
                accepted_catalog=accepted_catalog,
            ),
            "validated",
            "locked schema, periods, versions, units, VAT",
            "Published price provenance must retain the official source contract.",
        )
    )
    for check_id, actual, wanted in (
        ("regional_row_count", len(regional_price_spine), expected.regional_rows),
        ("common_row_count", len(common_price_spine), expected.common_rows),
        ("context_row_count", len(contextual_timeline), expected.context_rows),
        ("property_row_count", len(property_bridge), expected.property_rows),
        (
            "lsoa_region_qa_property_count",
            int(lsoa_region_qa.get("property_count", pd.Series(dtype=int)).sum()),
            expected.property_rows,
        ),
        (
            "lad_region_qa_property_count",
            int(lad_region_qa.get("property_count", pd.Series(dtype=int)).sum()),
            expected.property_rows,
        ),
        (
            "carrier_row_count",
            len(fuel_carrier_crosswalk),
            expected.carrier_rows,
        ),
    ):
        checks.append(
            _hard(
                check_id,
                actual == wanted,
                actual,
                wanted,
                "Locked published denominator.",
            )
        )
    checks.append(
        _hard(
            "regional_keys_complete_unique",
            _regional_keys(regional_price_spine),
            len(regional_price_spine),
            expected.regional_rows,
            "Regional scenario/region/payment/fuel keys are complete and unique.",
        )
    )
    checks.append(
        _hard(
            "prices_finite_plausible",
            _prices_plausible(regional_price_spine, contextual_timeline),
            "validated",
            "finite within locked extraction bounds",
            "Official prices must be finite, positive, and plausible.",
            tolerance=(
                f"abs={NUMERIC_ABS_TOLERANCE};rel={NUMERIC_REL_TOLERANCE}"
            ),
        )
    )
    checks.append(
        _hard(
            "s4_reconstruction",
            _s4_reconstructs(
                regional_price_spine,
                price_source_reconciliation,
                official_epg_rows,
                source_manifest,
                canonical=canonical,
                accepted_catalog=accepted_catalog,
            ),
            "validated",
            "EPG unit + exact-key S3 standing for 84 rows",
            "S4 must reconstruct from its two official components.",
            tolerance=(
                f"abs={NUMERIC_ABS_TOLERANCE};rel={NUMERIC_REL_TOLERANCE}"
            ),
        )
    )
    zero_ok, fallback_count = _zero_proxy_fallback(
        regional_price_spine,
        contextual_timeline,
        price_source_reconciliation,
    )
    checks.append(
        _hard(
            "proxy_fallback_rows",
            zero_ok,
            fallback_count,
            0,
            "Canonical prices contain no parser fallback or proxy rows.",
        )
    )
    checks.append(
        _hard(
            "cap_period_contiguity",
            _timeline_contract(contextual_timeline, expected.cap_periods),
            int(
                contextual_timeline[
                    ["period_start", "period_end"]
                ].drop_duplicates().shape[0]
            ),
            expected.cap_periods,
            "Contextual timeline has 19 contiguous official cap periods.",
        )
    )
    sample_ok, sample_actual = _sample_contract(property_bridge, expected)
    checks.append(
        _hard(
            "sample_denominators",
            sample_ok,
            sample_actual,
            {
                "property_rows": expected.property_rows,
                "sample_coverage": expected.sample_coverage_rows,
                "sample_valid10": expected.sample_valid10_rows,
                "sample_strict_uprn": expected.sample_strict_uprn_rows,
                "sample_valid10_strict_uprn": (
                    expected.sample_valid10_strict_uprn_rows
                ),
            },
            "All four locked foundation sample denominators are preserved.",
        )
    )
    geography_ok, geography_actual = _geography_contract(
        property_bridge, lsoa_region_qa, lad_region_qa, expected
    )
    checks.append(
        _hard(
            "geography_counts",
            geography_ok,
            geography_actual,
            {
                "lad_count": expected.lad_count,
                "lsoa_count": expected.lsoa_count,
                "msoa_count": expected.msoa_count,
                "lsoa_qa_count": expected.lsoa_count,
                "lad_qa_count": expected.lad_count,
            },
            "The bridge and geography QA cover the locked LAD/LSOA/MSOA sets.",
        )
    )
    assignment_ok, missing_assignment = _regulated_assignments(property_bridge)
    checks.append(
        _hard(
            "regulated_property_assignment",
            assignment_ok,
            missing_assignment,
            0,
            "Every gas/electricity property has an authoritative region assignment.",
        )
    )
    join_ok = (
        len(property_bridge) == foundation_row_count
        and property_bridge["property_id"].nunique() == foundation_row_count
    )
    checks.append(
        _hard(
            "join_denominator",
            join_ok,
            len(property_bridge),
            foundation_row_count,
            "Carrier and geography joins must not change the foundation denominator.",
        )
    )
    checks.append(
        _hard(
            "six_lad_weights_and_arithmetic",
            _six_lad_arithmetic(common_price_spine, regional_price_spine),
            len(common_price_spine),
            expected.common_rows,
            "Each common row is the exact sum of six explicit 1/6 LAD contributions.",
            tolerance=(
                f"abs={NUMERIC_ABS_TOLERANCE};rel={NUMERIC_REL_TOLERANCE}"
            ),
        )
    )
    checks.append(
        _hard(
            "carrier_one_to_one",
            _carrier_contract(
                property_bridge,
                fuel_carrier_crosswalk,
                foundation_fuel_evidence,
                authoritative_carrier_crosswalk,
                expected.carrier_rows,
                canonical=canonical,
            ),
            len(fuel_carrier_crosswalk),
            expected.carrier_rows,
            "Every raw EPC fuel has one reviewed literal mapping (37 canonically).",
        )
    )
    checks.append(
        _hard(
            "unsupported_no_fallback",
            _unsupported_contract(
                property_bridge, fuel_carrier_crosswalk
            ),
            "validated",
            "unsupported rows have no region or fallback branch",
            "Unsupported carriers must never receive a substitute regulated price.",
        )
    )
    public_frame_map = {
        "regional_price_spine": regional_price_spine,
        "six_lad_common_price_spine": common_price_spine,
        "contextual_cap_period_timeline": contextual_timeline,
        "property_price_region_bridge": property_bridge,
        "lsoa_price_region_qa": lsoa_region_qa,
        "lad_price_region_qa": lad_region_qa,
        "fuel_carrier_crosswalk": fuel_carrier_crosswalk,
        "scenario_registry": scenario_registry,
        "price_source_reconciliation": price_source_reconciliation,
    }
    checks.append(
        _hard(
            "public_privacy",
            _privacy_contract(tuple(public_frame_map.values())),
            "validated",
            "explicit public allowlist; two UPRN sample exceptions only",
            "Public artifacts reject sensitive column-name variants.",
        )
    )
    checks.append(
        _hard(
            "public_boolean_types",
            _public_boolean_contract(public_frame_map),
            "validated",
            "strict non-null booleans for every public gate",
            "Published boolean gates must not accept integer surrogates.",
        )
    )
    checks.append(
        _hard(
            "scenario_label_semantics",
            _scenario_labels(scenario_registry),
            len(scenario_registry),
            len(PRICE_SCENARIOS),
            "Scenario IDs, labels, roles, and dates equal the locked registry.",
        )
    )
    postcode_keys_valid = bool(
        tuple(postcode_crosswalk.columns) == RESTRICTED_COLUMNS
        and len(postcode_crosswalk) == expected.unique_postcodes
        and not postcode_crosswalk["postcode_norm"].isna().any()
        and not postcode_crosswalk["postcode_norm"].duplicated().any()
    )
    checks.append(
        _hard(
            "postcode_crosswalk_row_count",
            postcode_keys_valid,
            len(postcode_crosswalk),
            expected.unique_postcodes,
            "Restricted geography has the locked unique postcode denominator.",
        )
    )
    checks.extend(_boundary_checks(postcode_crosswalk))
    region_qa_boolean_valid = bool(
        "unexpected_region_flag" in lsoa_region_qa
        and "unexpected_region_flag" in lad_region_qa
        and _is_strict_bool(lsoa_region_qa["unexpected_region_flag"])
        and _is_strict_bool(lad_region_qa["unexpected_region_flag"])
    )
    checks.append(
        _hard(
            "region_qa_boolean_types",
            region_qa_boolean_valid,
            "validated" if region_qa_boolean_valid else "invalid",
            "strict bool",
            "LSOA and LAD unexpected-region flags must be strict booleans.",
        )
    )
    unexpected = (
        lad_region_qa["unexpected_region_flag"]
        if "unexpected_region_flag" in lad_region_qa
        else pd.Series([True])
    )
    unexpected_valid = _is_strict_bool(unexpected)
    unexpected_count = int(unexpected.sum()) if unexpected_valid else 0
    checks.append(
        _warn(
            "unexpected_geometry_supported_lad_region",
            unexpected_count,
            "Unexpected but geometry-supported LAD-region combinations remain visible.",
        )
    )
    unmatched_count = (
        int(
            postcode_crosswalk["assignment_method"]
            .astype("string")
            .eq("unmatched_optional_carrier")
            .sum()
        )
        if "assignment_method" in postcode_crosswalk
        else 0
    )
    checks.append(
        _warn(
            "unsupported_unmatched_region",
            unmatched_count,
            "Unmatched regions are warnings only for explicitly unsupported carriers.",
        )
    )
    audit_ok, audit_actual = _statistical_boundary_contract(
        statistical_boundary_audit,
        property_bridge,
        postcode_crosswalk,
        expected,
    )
    checks.append(
        _hard(
            "statistical_boundary_audit_contract",
            audit_ok,
            audit_actual,
            {
                "rows": expected.unique_postcodes,
                "unique_postcodes": expected.unique_postcodes,
                "lad_count": expected.lad_count,
                "lsoa_count": expected.lsoa_count,
            },
            "Task 5 evidence preserves the postcode denominator and LAD/LSOA coverage.",
        )
    )
    checks.extend(_statistical_boundary_checks(statistical_boundary_audit))
    return checks
