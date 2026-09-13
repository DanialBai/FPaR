"""Strict parsers for official regional Ofgem cap workbooks.

The workbook adapters in this module are deliberately signature-gated.  They
read published annual nil- and benchmark-consumption cap levels, derive unit
and standing components without guessing benchmark consumption, and require
cached values for formula cells.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping, Sequence

from openpyxl import load_workbook
from openpyxl.worksheet.worksheet import Worksheet
import pandas as pd

from .config import OFGEM_REGIONS, PAYMENT_METHODS, VAT_MULTIPLIER, CapPeriod
from .sources import SourceReceipt


ANNUAL_DAYS = 365.0
OFFICIAL_WEIGHT_SHEET = "Official GB aggregation weights"
WEIGHT_SUM_ABS_TOLERANCE = 1e-10
REGION_ALIASES = MappingProxyType(
    {
        **{region.casefold(): region for region in OFGEM_REGIONS},
        "north wales and mersey": "N Wales and Mersey",
    }
)
PAYMENT_ALIASES = MappingProxyType(
    {
        "direct debit": "Direct Debit",
        "other": "Direct Debit",
        "other payment method": "Direct Debit",
        "standard credit": "Standard Credit",
        "ppm": "Prepayment",
        "prepayment": "Prepayment",
        "prepayment meter": "Prepayment",
    }
)
PRICE_COLUMNS = (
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


@dataclass(frozen=True)
class ParsedOfgemPeriod:
    """One cap period parsed from workbook evidence without fallbacks."""

    period: CapPeriod
    regional_rows: pd.DataFrame
    gb_average_rows: pd.DataFrame
    workbook_version: str
    benchmark_kwh: Mapping[str, float]
    source_sheets: tuple[str, ...]
    raw_vat_status: str
    parser_fallback_flag: bool

    @property
    def gb_average_reconciliation_values(self) -> pd.DataFrame:
        """Expose the official GB rows under an explicit reconciliation name."""
        return self.gb_average_rows


@dataclass(frozen=True)
class _Block:
    payment_heading_row: int
    header_row: int
    benchmark_row: int
    first_data_row: int


@dataclass(frozen=True)
class _Layout:
    family: str
    output_sheet: str
    required_sheets: tuple[str, ...]
    blocks: tuple[_Block, ...]
    source_sheets: tuple[str, ...]
    output_sheet_aliases: tuple[str, ...] = ()


_BLOCKS = (
    _Block(9, 12, 13, 14),
    _Block(31, 33, 34, 35),
    _Block(52, 54, 55, 56),
)
_DTC_LAYOUT = _Layout(
    "DTC",
    "1a Default tariff cap",
    ("Front sheet", "1a Default tariff cap"),
    _BLOCKS,
    ("Front sheet", "1a Default tariff cap"),
)
_ANNEX9_LAYOUT = _Layout(
    "Annex 9",
    "1a Levelised DTC",
    ("Front sheet", "1a Levelised DTC", "1c Consumption adjusted levels"),
    _BLOCKS,
    ("Front sheet", "1a Levelised DTC", "1c Consumption adjusted levels"),
    ("1a levelised DTC",),
)
_ANNEX9_LEGACY_EXPLICIT = "legacy_explicit"
_ANNEX9_REVISED_GENERIC = "revised_generic"
_ANNEX9_REVISED_JULY2026 = "revised_july2026"


def _normalise_text(value: object) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _annex9_signature_family(parser_family: str) -> str:
    match = re.fullmatch(
        r"final annex 9 v1\.(\d+)",
        _normalise_text(parser_family),
        flags=re.I,
    )
    if match is None:
        raise ValueError(
            f"approved Annex 9 version is not exact in {parser_family!r}"
        )
    minor_version = int(match.group(1))
    if 1 <= minor_version <= 7:
        return _ANNEX9_LEGACY_EXPLICIT
    if 8 <= minor_version <= 9:
        return _ANNEX9_REVISED_GENERIC
    if minor_version == 10:
        return _ANNEX9_REVISED_JULY2026
    raise ValueError(
        f"unsupported Annex 9 signature version in {parser_family!r}"
    )


def _signature_error(layout: _Layout, detail: str) -> ValueError:
    return ValueError(
        f"unknown {layout.family} workbook layout: sheet signature {detail}"
    )


def _resolve_output_sheet(workbook, layout: _Layout) -> _Layout:
    accepted = (layout.output_sheet,) + layout.output_sheet_aliases
    present = tuple(sheet for sheet in accepted if sheet in workbook)
    if len(present) != 1:
        raise _signature_error(
            layout,
            "must contain exactly one accepted output sheet; "
            f"found {list(present)}",
        )
    actual = present[0]
    return replace(
        layout,
        output_sheet=actual,
        required_sheets=tuple(
            actual if sheet == layout.output_sheet else sheet
            for sheet in layout.required_sheets
        ),
        source_sheets=tuple(
            actual if sheet == layout.output_sheet else sheet
            for sheet in layout.source_sheets
        ),
        output_sheet_aliases=(),
    )


def _require_base_sheets(workbook, layout: _Layout) -> None:
    missing = [sheet for sheet in layout.required_sheets if sheet not in workbook]
    if missing:
        raise _signature_error(layout, f"is missing {missing}")


def _positive_axis_number(
    sheet: Worksheet,
    coordinate: str,
    *,
    layout: _Layout,
    description: str,
) -> float:
    value = sheet[coordinate].value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _signature_error(
            layout,
            f"{sheet.title}!{coordinate} has a non-numeric {description}",
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise _signature_error(
            layout,
            f"{sheet.title}!{coordinate} has a non-positive {description}",
        )
    return number


def _consumption_multiplier(header: object) -> float | None:
    match = re.search(
        r"\bconsumption\s*\((mwh|kwh)\)",
        _normalise_text(header),
        flags=re.I,
    )
    if match is None:
        return None
    return 1_000.0 if match.group(1).casefold() == "mwh" else 1.0


def _parse_annex9_explicit_benchmarks(
    output_sheet: Worksheet,
    layout: _Layout,
) -> Mapping[str, float]:
    found: dict[str, list[float]] = {"electricity": [], "gas": []}
    expected_suffixes = ("Other", "SC", "PPM")
    for block, suffix in zip(layout.blocks, expected_suffixes):
        key_row = block.header_row - 1
        for fuel, column, key_prefix in (
            ("electricity", 4, "ElecSingle"),
            ("gas", 8, "Gas"),
        ):
            key_coordinate = output_sheet.cell(key_row, column).coordinate
            key_match = re.fullmatch(
                rf"{key_prefix}_{suffix}_(\d+)kWh",
                _normalise_text(output_sheet[key_coordinate].value),
                flags=re.I,
            )
            if key_match is None:
                raise _signature_error(
                    layout,
                    f"{output_sheet.title}!{key_coordinate} has an unexpected "
                    "explicit-kWh benchmark key",
                )
            label_coordinate = output_sheet.cell(
                block.benchmark_row, column
            ).coordinate
            label_match = re.fullmatch(
                r"m \((\d[\d,]*(?:\.\d+)?) kWh\)",
                _normalise_text(output_sheet[label_coordinate].value),
                flags=re.I,
            )
            if label_match is None:
                raise _signature_error(
                    layout,
                    f"{output_sheet.title}!{label_coordinate} has an unexpected "
                    "explicit-kWh benchmark label",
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
                raise _signature_error(
                    layout,
                    f"{output_sheet.title}!{key_coordinate} and "
                    f"{label_coordinate} contain inconsistent explicit-kWh "
                    "benchmark evidence",
                )
            found[fuel].append(key_value)

    benchmarks: dict[str, float] = {}
    for fuel, values in found.items():
        if len(values) != len(layout.blocks) or len(set(values)) != 1:
            raise _signature_error(
                layout,
                f"{fuel} explicit-kWh benchmark differs across payment blocks",
            )
        benchmarks[fuel] = values[0]
    return MappingProxyType(benchmarks)


def _require_dtc_layout(workbook, layout: _Layout) -> None:
    _require_base_sheets(workbook, layout)
    front_title = _normalise_text(workbook["Front sheet"]["B3"].value).casefold()
    if front_title != "supplementary model - default tariff cap level":
        raise _signature_error(layout, "has an unexpected Front sheet!B3 title")
    output = workbook[layout.output_sheet]
    if _normalise_text(output["B2"].value).casefold() != "default tariff cap":
        raise _signature_error(layout, f"{layout.output_sheet}!B2 is unexpected")
    if _normalise_text(output["B6"].value) != "28AD Charge Restriction Period:":
        raise _signature_error(layout, f"{layout.output_sheet}!B6 is unexpected")
    if not _normalise_text(output["C6"].value):
        raise _signature_error(layout, f"{layout.output_sheet}!C6 is empty")

    expected_payments = ("Direct Debit", "Standard Credit", "Prepayment")
    expected_suffixes = ("Other", "SC", "PPM")
    for block, expected_payment, suffix in zip(
        layout.blocks, expected_payments, expected_suffixes
    ):
        payment = _normalise_payment(
            output.cell(block.payment_heading_row, 2).value,
            f"{layout.output_sheet}!B{block.payment_heading_row}",
        )
        if payment != expected_payment:
            raise _signature_error(
                layout,
                f"has an unexpected payment axis at "
                f"{layout.output_sheet}!B{block.payment_heading_row}",
            )
        key_row = block.header_row - 1
        if _normalise_text(output.cell(key_row, 2).value):
            raise _signature_error(
                layout, f"{layout.output_sheet}!B{key_row} must be blank"
            )
        expected_keys = {
            3: rf"ElecSingle_{suffix}_Nil",
            4: rf"ElecSingle_{suffix}_\d+kWh",
            7: rf"Gas_{suffix}_Nil",
            8: rf"Gas_{suffix}_\d+kWh",
        }
        for column, pattern in expected_keys.items():
            coordinate = output.cell(key_row, column).coordinate
            if re.fullmatch(
                pattern, _normalise_text(output[coordinate].value), flags=re.I
            ) is None:
                raise _signature_error(
                    layout,
                    f"{layout.output_sheet}!{coordinate} has an unexpected "
                    f"{'benchmark key' if column in (4, 8) else 'output key'}",
                )
        expected_headers = {
            2: "Charge Restriction Region",
            3: "Electricity: Single-Rate Metering Arrangement",
            7: "Gas",
        }
        for column, expected in expected_headers.items():
            coordinate = output.cell(block.header_row, column).coordinate
            if (
                _normalise_text(output[coordinate].value).casefold()
                != expected.casefold()
            ):
                raise _signature_error(
                    layout, f"{layout.output_sheet}!{coordinate} is unexpected"
                )
        for column in (3, 7):
            coordinate = output.cell(block.benchmark_row, column).coordinate
            if _normalise_text(output[coordinate].value).casefold() != "nil kwh":
                raise _signature_error(
                    layout, f"{layout.output_sheet}!{coordinate} is unexpected"
                )
        for column in (4, 8):
            coordinate = output.cell(block.benchmark_row, column).coordinate
            if re.fullmatch(
                r"m \(\d[\d,]*(?:\.\d+)? kWh\)",
                _normalise_text(output[coordinate].value),
                flags=re.I,
            ) is None:
                raise _signature_error(
                    layout,
                    f"{layout.output_sheet}!{coordinate} has an unexpected "
                    "benchmark label",
                )


def _require_annex9_layout(
    workbook,
    layout: _Layout,
    signature_family: str,
) -> None:
    _require_base_sheets(workbook, layout)
    front_title = _normalise_text(workbook["Front sheet"]["B3"].value).casefold()
    if (
        front_title
        != "annex 9 - levelisation allowance methodology and levelised cap levels"
    ):
        raise _signature_error(layout, "has an unexpected Front sheet!B3 title")
    output = workbook[layout.output_sheet]
    if _normalise_text(output["B2"].value).casefold() != "default tariff cap":
        raise _signature_error(layout, f"{layout.output_sheet}!B2 is unexpected")
    if _normalise_text(output["B6"].value) != "28AD Charge Restriction Period:":
        raise _signature_error(layout, f"{layout.output_sheet}!B6 is unexpected")
    if not _normalise_text(output["C6"].value):
        raise _signature_error(layout, f"{layout.output_sheet}!C6 is empty")

    expected_payments = ("Direct Debit", "Standard Credit", "Prepayment")
    expected_suffixes = ("Other", "SC", "PPM")
    for block, expected_payment, suffix in zip(
        layout.blocks, expected_payments, expected_suffixes
    ):
        payment = _normalise_payment(
            output.cell(block.payment_heading_row, 2).value,
            f"{layout.output_sheet}!B{block.payment_heading_row}",
        )
        if payment != expected_payment:
            raise _signature_error(
                layout,
                f"has an unexpected payment axis at "
                f"{layout.output_sheet}!B{block.payment_heading_row}",
            )
        key_row = block.header_row - 1
        if _normalise_text(output.cell(key_row, 2).value):
            raise _signature_error(
                layout, f"{layout.output_sheet}!B{key_row} must be blank"
            )
        expected_nil_keys = {
            3: f"ElecSingle_{suffix}_Nil",
            7: f"Gas_{suffix}_Nil",
        }
        for column, expected in expected_nil_keys.items():
            coordinate = output.cell(key_row, column).coordinate
            if (
                _normalise_text(output[coordinate].value).casefold()
                != expected.casefold()
            ):
                raise _signature_error(
                    layout, f"{layout.output_sheet}!{coordinate} is unexpected"
                )
        expected_headers = {
            2: "Charge Restriction Region",
            3: "Electricity: Single-Rate Metering Arrangement",
            7: "Gas",
        }
        for column, expected in expected_headers.items():
            coordinate = output.cell(block.header_row, column).coordinate
            if (
                _normalise_text(output[coordinate].value).casefold()
                != expected.casefold()
            ):
                raise _signature_error(
                    layout, f"{layout.output_sheet}!{coordinate} is unexpected"
                )
        for column in (3, 7):
            coordinate = output.cell(block.benchmark_row, column).coordinate
            if (
                _normalise_text(output[coordinate].value).casefold()
                != "nil kwh"
            ):
                raise _signature_error(
                    layout, f"{layout.output_sheet}!{coordinate} is unexpected"
                )
        if signature_family in {_ANNEX9_REVISED_GENERIC, _ANNEX9_REVISED_JULY2026}:
            for column, expected in (
                (4, f"ElecSingle_{suffix}_Benchmark"),
                (8, f"Gas_{suffix}_Benchmark"),
            ):
                coordinate = output.cell(key_row, column).coordinate
                if (
                    _normalise_text(output[coordinate].value).casefold()
                    != expected.casefold()
                ):
                    raise _signature_error(
                        layout,
                        f"{layout.output_sheet}!{coordinate} is unexpected for "
                        "the revised generic benchmark signature",
                    )
            for column in (4, 8):
                coordinate = output.cell(block.benchmark_row, column).coordinate
                if (
                    _normalise_text(output[coordinate].value).casefold()
                    != "m (benchmark, kwh)"
                ):
                    raise _signature_error(
                        layout,
                        f"{layout.output_sheet}!{coordinate} is unexpected for "
                        "the revised generic benchmark signature",
                    )

    if signature_family == _ANNEX9_LEGACY_EXPLICIT:
        _parse_annex9_explicit_benchmarks(output, layout)
    elif signature_family not in {_ANNEX9_REVISED_GENERIC, _ANNEX9_REVISED_JULY2026}:
        raise ValueError(
            f"unsupported Annex 9 signature family: {signature_family!r}"
        )

    consumption = workbook["1c Consumption adjusted levels"]
    if (
        _normalise_text(consumption["B6"].value).casefold()
        != "fuel/metering arrangement"
    ):
        raise _signature_error(
            layout, "1c Consumption adjusted levels!B6 is unexpected"
        )
    if (
        _normalise_text(consumption["B7"].value).casefold()
        != "electricity: single-rate"
        or _normalise_text(consumption["B9"].value).casefold() != "gas"
    ):
        raise _signature_error(
            layout, "has unexpected benchmark-consumption row axes"
        )
    c_header = _normalise_text(consumption["C6"].value)
    if signature_family == _ANNEX9_LEGACY_EXPLICIT:
        if c_header.casefold() != "consumption (mwh)":
            raise _signature_error(
                layout,
                "1c Consumption adjusted levels!C6 is unexpected for the "
                "legacy explicit-kWh signature",
            )
    elif _consumption_multiplier(c_header) is None:
        raise _signature_error(
            layout,
            "1c Consumption adjusted levels!C6 has an unexpected benchmark "
            "consumption unit",
        )
    for coordinate in ("C7", "C9"):
        _positive_axis_number(
            consumption,
            coordinate,
            layout=layout,
            description="consumption-axis value",
        )

    if signature_family == _ANNEX9_LEGACY_EXPLICIT:
        for coordinate in ("D6", "D7", "D9"):
            if consumption[coordinate].value is not None:
                raise _signature_error(
                    layout,
                    f"1c Consumption adjusted levels!{coordinate} must be absent "
                    "for the legacy explicit-kWh signature",
                )
    else:
        benchmark_column = "E" if signature_family == _ANNEX9_REVISED_JULY2026 else "D"
        revised_header = _normalise_text(consumption[f"{benchmark_column}6"].value)
        if benchmark_column == "E" and "july 2026" not in revised_header.casefold():
            raise _signature_error(layout, "July 2026 benchmark effective date is absent")
        revised_lower = revised_header.casefold()
        if (
            "revised" not in revised_lower
            or "benchmark" not in revised_lower
            or _consumption_multiplier(revised_header) is None
        ):
            raise _signature_error(
                layout,
                "1c Consumption adjusted levels!D6 lacks revised benchmark "
                "consumption evidence",
            )
        for coordinate in (f"{benchmark_column}7", f"{benchmark_column}9"):
            _positive_axis_number(
                consumption,
                coordinate,
                layout=layout,
                description="revised benchmark consumption",
            )


def _require_layout(
    workbook,
    layout: _Layout,
    *,
    annex_signature_family: str | None = None,
) -> None:
    if layout.family == "DTC":
        _require_dtc_layout(workbook, layout)
    elif layout.family == "Annex 9":
        if annex_signature_family is None:
            raise ValueError("Annex 9 signature family is unresolved")
        _require_annex9_layout(workbook, layout, annex_signature_family)
    else:
        raise ValueError(f"unsupported workbook layout family: {layout.family!r}")


def _publication_date(value: object, coordinate: str) -> date:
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
        f"invalid workbook publication date at Front sheet!{coordinate}: "
        f"{value!r}"
    )


def _extract_version(
    front_sheet: Worksheet, period: CapPeriod, layout: _Layout
) -> str:
    header_rows = [
        row
        for row in range(1, min(front_sheet.max_row, 200) + 1)
        if (
            _normalise_text(front_sheet.cell(row, 2).value).casefold()
            == "version control"
            or _normalise_text(front_sheet.cell(row, 3).value).casefold()
            == "date published"
        )
    ]
    if (
        len(header_rows) != 1
        or _normalise_text(
            front_sheet.cell(header_rows[0], 2).value
        ).casefold()
        != "version control"
        or _normalise_text(
            front_sheet.cell(header_rows[0], 3).value
        ).casefold()
        != "date published"
    ):
        raise ValueError(
            "workbook version evidence is missing or ambiguous: expected exactly "
            "one paired Version Control / Date Published header"
        )
    version_pattern = re.compile(r"^v\d+(?:\.\d+)*$", re.I)
    versions: list[tuple[str, date]] = []
    seen_records: set[tuple[str, date]] = set()
    for row in range(header_rows[0] + 1, min(front_sheet.max_row, 200) + 1):
        candidate = _normalise_text(front_sheet.cell(row, 2).value)
        published_value = front_sheet.cell(row, 3).value
        published_present = bool(_normalise_text(published_value))
        if not candidate and not published_present:
            if versions:
                break
            continue
        if not candidate:
            raise ValueError(
                f"workbook publication date without a version marker at "
                f"Front sheet!C{row}"
            )
        if not version_pattern.fullmatch(candidate):
            if candidate.casefold().startswith("v") or published_present:
                raise ValueError(
                    f"unknown workbook version marker in Front sheet: {candidate!r}"
                )
            if versions:
                break
            continue
        if not published_present:
            raise ValueError(
                f"workbook version marker {candidate!r} has no publication date "
                f"at Front sheet!C{row}"
            )
        published = _publication_date(published_value, f"C{row}")
        record = (candidate.casefold(), published)
        if record in seen_records:
            raise ValueError(
                "duplicate workbook version/publication-date record in Front sheet"
            )
        seen_records.add(record)
        versions.append((candidate, published))
    if not versions:
        raise ValueError("workbook version marker is missing from Front sheet")
    latest_date = max(published for _, published in versions)
    latest = [
        version for version, published in versions if published == latest_date
    ]
    if len(latest) != 1:
        raise ValueError(
            "latest workbook publication date is ambiguous in Front sheet"
        )
    current = latest[0]

    expected_match = re.search(
        r"\b(v\d+(?:\.\d+)*)$", period.parser_family, flags=re.I
    )
    if expected_match is None:
        raise ValueError(
            f"approved version unresolved for generic {period.parser_family!r}; "
            "Task 10 must verify the source and make the locked CapPeriod version "
            "explicit before Task 11 canonical build"
        )
    expected = expected_match.group(1).casefold()
    if current.casefold() != expected:
        raise ValueError(
            f"workbook version {current!r} does not match approved "
            f"{layout.family} period version {expected_match.group(1)!r}"
        )
    return current


def _detect_units_and_vat(output_sheet: Worksheet) -> tuple[str, float]:
    evidence = _normalise_text(output_sheet["B3"].value)
    lowered = evidence.casefold()
    if "pounds per customer" not in lowered:
        raise ValueError(
            "unknown workbook units: expected published pounds per customer"
        )
    excluding_count = len(re.findall(r"\bexcluding\s+vat\b", lowered))
    including_count = len(re.findall(r"\bincluding\s+vat\b", lowered))
    if excluding_count + including_count != 1:
        raise ValueError(
            "workbook VAT evidence must be unique and mutually exclusive in "
            f"{output_sheet.title}!B3"
        )
    if excluding_count == 1:
        return "ex_vat", VAT_MULTIPLIER
    if including_count == 1:
        return "inc_vat", 1.0
    raise AssertionError("validated VAT evidence was not classified")


def _normalise_payment(value: object, coordinate: str) -> str:
    label = _normalise_text(value)
    canonical = PAYMENT_ALIASES.get(label.casefold())
    if canonical is None or canonical not in PAYMENT_METHODS:
        raise ValueError(f"unknown payment method at {coordinate}: {label!r}")
    return canonical


def _normalise_region(value: object, coordinate: str) -> str:
    label = _normalise_text(value)
    canonical = REGION_ALIASES.get(label.casefold())
    if canonical is None:
        raise ValueError(f"unknown Ofgem region at {coordinate}: {label!r}")
    return canonical


def _cached_number(
    formula_sheet: Worksheet,
    value_sheet: Worksheet,
    coordinate: str,
    *,
    description: str,
) -> float:
    formula_value = formula_sheet[coordinate].value
    cached_value = value_sheet[coordinate].value
    if (
        isinstance(formula_value, str)
        and formula_value.startswith("=")
        and cached_value is None
    ):
        raise ValueError(
            f"formula cell {formula_sheet.title}!{coordinate} has no cached value"
        )
    if isinstance(cached_value, bool) or not isinstance(cached_value, (int, float)):
        raise ValueError(
            f"{description} at {value_sheet.title}!{coordinate} is not numeric"
        )
    number = float(cached_value)
    if not math.isfinite(number):
        raise ValueError(
            f"{description} at {value_sheet.title}!{coordinate} is not finite"
        )
    return number


def _parse_dtc_benchmarks(output_sheet: Worksheet) -> Mapping[str, float]:
    found: dict[str, list[float]] = {"electricity": [], "gas": []}
    for block in _DTC_LAYOUT.blocks:
        for fuel, column in (("electricity", 4), ("gas", 8)):
            label = _normalise_text(
                output_sheet.cell(block.benchmark_row, column).value
            )
            match = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*kWh\b", label, re.I)
            if match is None:
                raise ValueError(
                    f"{fuel} benchmark kWh is absent from "
                    f"{output_sheet.title}!{output_sheet.cell(block.benchmark_row, column).coordinate}"
                )
            found[fuel].append(float(match.group(1).replace(",", "")))
    benchmarks: dict[str, float] = {}
    for fuel, values in found.items():
        if any(value <= 0 for value in values) or len(set(values)) != 1:
            raise ValueError(
                f"{fuel} benchmark kWh labels are missing, invalid, or inconsistent"
            )
        benchmarks[fuel] = values[0]
    return MappingProxyType(benchmarks)


def _parse_annex9_benchmarks(
    formula_output: Worksheet,
    value_output: Worksheet,
    formula_consumption: Worksheet,
    value_consumption: Worksheet,
    *,
    layout: _Layout,
    signature_family: str,
) -> Mapping[str, float]:
    if signature_family == _ANNEX9_LEGACY_EXPLICIT:
        formula_benchmarks = _parse_annex9_explicit_benchmarks(
            formula_output,
            layout,
        )
        value_benchmarks = _parse_annex9_explicit_benchmarks(
            value_output,
            layout,
        )
        if dict(formula_benchmarks) != dict(value_benchmarks):
            raise _signature_error(
                layout,
                "explicit-kWh benchmark evidence differs between formula and "
                "cached-value workbook views",
            )
        return value_benchmarks
    if signature_family not in {_ANNEX9_REVISED_GENERIC, _ANNEX9_REVISED_JULY2026}:
        raise ValueError(
            f"unsupported Annex 9 signature family: {signature_family!r}"
        )

    benchmark_column = "E" if signature_family == _ANNEX9_REVISED_JULY2026 else "D"
    multiplier = _consumption_multiplier(value_consumption[f"{benchmark_column}6"].value)
    if multiplier is None:
        raise ValueError("Annex 9 revised benchmark consumption unit is missing")
    benchmarks = {
        fuel: _cached_number(
            formula_consumption,
            value_consumption,
            coordinate,
            description=f"{fuel} revised benchmark consumption",
        )
        * multiplier
        for fuel, coordinate in (("electricity", f"{benchmark_column}7"), ("gas", f"{benchmark_column}9"))
    }
    if any(value <= 0 for value in benchmarks.values()):
        raise ValueError("Annex 9 benchmark consumption must be positive")
    return MappingProxyType(benchmarks)


def _derive_price_components(
    nil_annual_pounds: float,
    benchmark_annual_pounds: float,
    benchmark_kwh: float,
    vat_multiplier: float,
    *,
    coordinate: str,
) -> tuple[float, float]:
    unit_rate = (
        (benchmark_annual_pounds - nil_annual_pounds)
        * 100.0
        / benchmark_kwh
        * vat_multiplier
    )
    standing = nil_annual_pounds * 100.0 / ANNUAL_DAYS * vat_multiplier
    if not all(math.isfinite(value) and value > 0 for value in (unit_rate, standing)):
        raise ValueError(
            f"derived unit or standing charge is not positive and finite at {coordinate}"
        )
    return unit_rate, standing


def _source_metadata(
    path: Path,
    source: SourceReceipt,
    version: str,
    source_sheet: str,
) -> dict[str, object]:
    return {
        "source_file": path.name,
        "source_sheet": source_sheet,
        "source_url": source.source_url,
        "source_version": version,
        "download_date": source.retrieved_at_utc.split("T", 1)[0],
        "sha256": source.sha256,
        "parser_fallback_flag": False,
        "proxy_flag": False,
        "hybrid_source_flag": False,
        "notes": "",
    }


def _make_row(
    *,
    path: Path,
    period: CapPeriod,
    source: SourceReceipt,
    version: str,
    source_sheet: str,
    geography: str,
    payment_method: str,
    fuel: str,
    benchmark_kwh: float,
    raw_vat_status: str,
    vat_multiplier: float,
    nil_annual_pounds: float,
    benchmark_annual_pounds: float,
    coordinate: str,
) -> dict[str, object]:
    unit_rate, standing = _derive_price_components(
        nil_annual_pounds,
        benchmark_annual_pounds,
        benchmark_kwh,
        vat_multiplier,
        coordinate=coordinate,
    )
    row = {
        "period_start": period.period_start,
        "period_end": period.period_end,
        "ofgem_region": geography,
        "price_geography": (
            "GB average" if geography == "GB average" else "Ofgem region"
        ),
        "payment_method": payment_method,
        "meter_type": "electricity_single_rate" if fuel == "electricity" else "gas",
        "fuel": fuel,
        "unit_rate_p_per_kwh_inc_vat": unit_rate,
        "standing_p_per_day_inc_vat": standing,
        "benchmark_kwh": benchmark_kwh,
        "raw_vat_status": raw_vat_status,
        "vat_multiplier": vat_multiplier,
        "canonical_vat_status": "inc_vat",
        "price_currency": "GBP",
        "unit_rate_unit": "p_per_kwh_inc_vat",
        "standing_charge_unit": "p_per_day_inc_vat",
        "price_basis": "official_ofgem_cap",
    }
    row.update(_source_metadata(path, source, version, source_sheet))
    return row


def _find_gb_row(
    formula_sheet: Worksheet,
    value_sheet: Worksheet,
    *,
    first_row: int,
    raw_vat_status: str,
) -> int | None:
    candidates: list[tuple[int, str]] = []
    for row in range(first_row, first_row + 4):
        label = _normalise_text(value_sheet.cell(row, 2).value)
        if label.casefold().startswith("gb average"):
            candidates.append((row, label))
    if raw_vat_status == "ex_vat":
        raw = [row for row, label in candidates if "inc vat" not in label.casefold()]
    else:
        raw = [row for row, label in candidates if "inc vat" in label.casefold()]
    if not candidates:
        return None
    if len(raw) != 1:
        raise ValueError(
            "published GB average rows are ambiguous for the workbook VAT basis"
        )
    raw_row = raw[0]
    if raw_vat_status == "ex_vat":
        inc_rows = [row for row, label in candidates if "inc vat" in label.casefold()]
        if len(inc_rows) != 1:
            raise ValueError(
                "published GB average inc VAT reconciliation row is missing"
            )
        for column in (3, 4, 7, 8):
            raw_value = _cached_number(
                formula_sheet,
                value_sheet,
                value_sheet.cell(raw_row, column).coordinate,
                description="GB average raw cap level",
            )
            inc_value = _cached_number(
                formula_sheet,
                value_sheet,
                value_sheet.cell(inc_rows[0], column).coordinate,
                description="GB average inc VAT cap level",
            )
            if not math.isclose(
                inc_value,
                raw_value * VAT_MULTIPLIER,
                rel_tol=1e-9,
                abs_tol=1e-8,
            ):
                raise ValueError(
                    "published GB average VAT reconciliation values are inconsistent"
                )
    return raw_row


def _parse_official_aggregation_weights(
    formula_workbook, value_workbook
) -> Mapping[str, float]:
    if OFFICIAL_WEIGHT_SHEET not in value_workbook:
        raise ValueError(
            "published GB average values are absent and no official aggregation "
            "weights were supplied; refusing an unweighted regional mean"
        )
    formula_sheet = formula_workbook[OFFICIAL_WEIGHT_SHEET]
    value_sheet = value_workbook[OFFICIAL_WEIGHT_SHEET]
    expected_signature = {
        "A1": "Official Ofgem GB aggregation weights",
        "A2": "Charge Restriction Region",
        "B2": "Aggregation weight",
    }
    for coordinate, expected in expected_signature.items():
        if (
            _normalise_text(value_sheet[coordinate].value).casefold()
            != expected.casefold()
        ):
            raise ValueError(
                "official aggregation weight table has an invalid sheet signature "
                f"at {OFFICIAL_WEIGHT_SHEET}!{coordinate}"
            )

    weights: dict[str, float] = {}
    for row in range(3, max(value_sheet.max_row, formula_sheet.max_row) + 1):
        region_label = _normalise_text(value_sheet.cell(row, 1).value)
        formula_region_label = _normalise_text(formula_sheet.cell(row, 1).value)
        weight_present = (
            value_sheet.cell(row, 2).value is not None
            or formula_sheet.cell(row, 2).value is not None
        )
        if not region_label and not formula_region_label and not weight_present:
            continue
        canonical = REGION_ALIASES.get(region_label.casefold())
        if canonical is None:
            raise ValueError(
                "official aggregation weights contain an unknown or missing "
                f"Ofgem region at {OFFICIAL_WEIGHT_SHEET}!A{row}"
            )
        if canonical in weights:
            raise ValueError(
                f"official aggregation weights duplicate Ofgem region {canonical!r}"
            )
        coordinate = f"B{row}"
        weight = _cached_number(
            formula_sheet,
            value_sheet,
            coordinate,
            description="official GB aggregation weight",
        )
        if weight <= 0:
            raise ValueError(
                "official aggregation weights must be positive and finite"
            )
        weights[canonical] = weight

    if set(weights) != set(OFGEM_REGIONS):
        missing = sorted(set(OFGEM_REGIONS) - set(weights))
        extra = sorted(set(weights) - set(OFGEM_REGIONS))
        raise ValueError(
            "official aggregation weights must contain each Ofgem region exactly "
            f"once; missing={missing}, extra={extra}"
        )
    weight_sum = math.fsum(weights.values())
    if not math.isclose(
        weight_sum, 1.0, rel_tol=0.0, abs_tol=WEIGHT_SUM_ABS_TOLERANCE
    ):
        raise ValueError(
            "official aggregation weights must sum to 1 within absolute "
            f"tolerance {WEIGHT_SUM_ABS_TOLERANCE:g}; found {weight_sum:.17g}"
        )
    return MappingProxyType(weights)


def _weighted_cap_value(
    formula_sheet: Worksheet,
    value_sheet: Worksheet,
    *,
    first_row: int,
    column: int,
    weights: Mapping[str, float],
    description: str,
) -> float:
    terms: list[float] = []
    for offset in range(len(OFGEM_REGIONS)):
        row = first_row + offset
        region = _normalise_region(
            value_sheet.cell(row, 2).value,
            f"{value_sheet.title}!B{row}",
        )
        coordinate = value_sheet.cell(row, column).coordinate
        terms.append(
            weights[region]
            * _cached_number(
                formula_sheet,
                value_sheet,
                coordinate,
                description=description,
            )
        )
    return math.fsum(terms)


def _parse_layout(
    path: Path,
    period: CapPeriod,
    source: SourceReceipt,
    layout: _Layout,
) -> ParsedOfgemPeriod:
    formula_workbook = load_workbook(path, read_only=True, data_only=False)
    value_workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        formula_layout = _resolve_output_sheet(formula_workbook, layout)
        value_layout = _resolve_output_sheet(value_workbook, layout)
        if formula_layout.output_sheet != value_layout.output_sheet:
            raise _signature_error(
                layout,
                "differs between formula and cached-value workbook views",
            )
        layout = formula_layout
        annex_signature_family = (
            _annex9_signature_family(period.parser_family)
            if layout.family == "Annex 9"
            else None
        )
        _require_layout(
            formula_workbook,
            layout,
            annex_signature_family=annex_signature_family,
        )
        _require_layout(
            value_workbook,
            value_layout,
            annex_signature_family=annex_signature_family,
        )
        version = _extract_version(value_workbook["Front sheet"], period, layout)
        formula_output = formula_workbook[layout.output_sheet]
        value_output = value_workbook[layout.output_sheet]
        raw_vat_status, vat_multiplier = _detect_units_and_vat(value_output)
        if layout.family == "DTC":
            benchmarks = _parse_dtc_benchmarks(value_output)
        else:
            if annex_signature_family is None:
                raise AssertionError("Annex 9 signature family was not resolved")
            benchmarks = _parse_annex9_benchmarks(
                formula_output,
                value_output,
                formula_workbook["1c Consumption adjusted levels"],
                value_workbook["1c Consumption adjusted levels"],
                layout=layout,
                signature_family=annex_signature_family,
            )

        published_gb_rows = tuple(
            _find_gb_row(
                formula_output,
                value_output,
                first_row=block.first_data_row + len(OFGEM_REGIONS),
                raw_vat_status=raw_vat_status,
            )
            for block in layout.blocks
        )
        published_count = sum(row is not None for row in published_gb_rows)
        if published_count not in (0, len(layout.blocks)):
            raise ValueError(
                "partial published GB average coverage across payment blocks; "
                "refusing to mix published and reconstructed GB reconciliation"
            )
        official_weights = (
            _parse_official_aggregation_weights(formula_workbook, value_workbook)
            if published_count == 0
            else None
        )
        official_weights_used = published_count == 0

        regional_records: list[dict[str, object]] = []
        gb_records: list[dict[str, object]] = []
        for block, gb_row in zip(layout.blocks, published_gb_rows):
            payment_coordinate = f"B{block.payment_heading_row}"
            payment_method = _normalise_payment(
                value_output[payment_coordinate].value,
                f"{layout.output_sheet}!{payment_coordinate}",
            )
            seen_regions: set[str] = set()
            for offset in range(len(OFGEM_REGIONS)):
                row = block.first_data_row + offset
                region_coordinate = f"B{row}"
                region = _normalise_region(
                    value_output[region_coordinate].value,
                    f"{layout.output_sheet}!{region_coordinate}",
                )
                if region in seen_regions:
                    raise ValueError(
                        f"duplicate Ofgem region {region!r} in {payment_method} block"
                    )
                seen_regions.add(region)
                for fuel, nil_column, benchmark_column in (
                    ("electricity", 3, 4),
                    ("gas", 7, 8),
                ):
                    nil_coordinate = value_output.cell(row, nil_column).coordinate
                    benchmark_coordinate = value_output.cell(
                        row, benchmark_column
                    ).coordinate
                    regional_records.append(
                        _make_row(
                            path=path,
                            period=period,
                            source=source,
                            version=version,
                            source_sheet=layout.output_sheet,
                            geography=region,
                            payment_method=payment_method,
                            fuel=fuel,
                            benchmark_kwh=benchmarks[fuel],
                            raw_vat_status=raw_vat_status,
                            vat_multiplier=vat_multiplier,
                            nil_annual_pounds=_cached_number(
                                formula_output,
                                value_output,
                                nil_coordinate,
                                description=f"{fuel} nil-consumption cap level",
                            ),
                            benchmark_annual_pounds=_cached_number(
                                formula_output,
                                value_output,
                                benchmark_coordinate,
                                description=f"{fuel} benchmark cap level",
                            ),
                            coordinate=benchmark_coordinate,
                        )
                    )
            if seen_regions != set(OFGEM_REGIONS):
                missing = sorted(set(OFGEM_REGIONS) - seen_regions)
                raise ValueError(
                    f"{payment_method} block does not contain all Ofgem regions: {missing}"
                )

            for fuel, nil_column, benchmark_column in (
                ("electricity", 3, 4),
                ("gas", 7, 8),
            ):
                if gb_row is None:
                    if official_weights is None:
                        raise AssertionError("official weights were not loaded")
                    nil_coordinate = f"{layout.output_sheet}!{fuel} weighted nil"
                    benchmark_coordinate = (
                        f"{layout.output_sheet}!{fuel} weighted benchmark"
                    )
                    nil_annual_pounds = _weighted_cap_value(
                        formula_output,
                        value_output,
                        first_row=block.first_data_row,
                        column=nil_column,
                        weights=official_weights,
                        description=f"regional {fuel} nil cap level",
                    )
                    benchmark_annual_pounds = _weighted_cap_value(
                        formula_output,
                        value_output,
                        first_row=block.first_data_row,
                        column=benchmark_column,
                        weights=official_weights,
                        description=f"regional {fuel} benchmark cap level",
                    )
                else:
                    nil_coordinate = value_output.cell(
                        gb_row, nil_column
                    ).coordinate
                    benchmark_coordinate = value_output.cell(
                        gb_row, benchmark_column
                    ).coordinate
                    nil_annual_pounds = _cached_number(
                        formula_output,
                        value_output,
                        nil_coordinate,
                        description=f"GB average {fuel} nil cap level",
                    )
                    benchmark_annual_pounds = _cached_number(
                        formula_output,
                        value_output,
                        benchmark_coordinate,
                        description=f"GB average {fuel} benchmark cap level",
                    )
                gb_records.append(
                    _make_row(
                        path=path,
                        period=period,
                        source=source,
                        version=version,
                        source_sheet=layout.output_sheet,
                        geography="GB average",
                        payment_method=payment_method,
                        fuel=fuel,
                        benchmark_kwh=benchmarks[fuel],
                        raw_vat_status=raw_vat_status,
                        vat_multiplier=vat_multiplier,
                        nil_annual_pounds=nil_annual_pounds,
                        benchmark_annual_pounds=benchmark_annual_pounds,
                        coordinate=benchmark_coordinate,
                    )
                )

        regional_rows = pd.DataFrame(regional_records, columns=PRICE_COLUMNS)
        gb_average_rows = pd.DataFrame(gb_records, columns=PRICE_COLUMNS)
        expected_keys = {
            (region, payment, fuel)
            for region in OFGEM_REGIONS
            for payment in PAYMENT_METHODS
            for fuel in ("electricity", "gas")
        }
        actual_keys = set(
            regional_rows[["ofgem_region", "payment_method", "fuel"]].itertuples(
                index=False, name=None
            )
        )
        if len(regional_rows) != 84 or actual_keys != expected_keys:
            raise ValueError(
                "parsed regional Ofgem rows do not match the exact 14 x 3 x 2 contract"
            )
        if (
            len(gb_average_rows) != 6
            or gb_average_rows.duplicated(["payment_method", "fuel"]).any()
        ):
            raise ValueError(
                "parsed GB average rows do not match the exact 3 x 2 contract"
            )
        return ParsedOfgemPeriod(
            period=period,
            regional_rows=regional_rows,
            gb_average_rows=gb_average_rows,
            workbook_version=version,
            benchmark_kwh=benchmarks,
            source_sheets=(
                layout.source_sheets + (OFFICIAL_WEIGHT_SHEET,)
                if official_weights_used
                else layout.source_sheets
            ),
            raw_vat_status=raw_vat_status,
            parser_fallback_flag=False,
        )
    finally:
        formula_workbook.close()
        value_workbook.close()


def parse_dtc_workbook(
    path: Path, period: CapPeriod, source: SourceReceipt
) -> ParsedOfgemPeriod:
    """Parse one official DTC-model workbook after its signature matches."""
    return _parse_layout(Path(path), period, source, _DTC_LAYOUT)


def parse_annex9_workbook(
    path: Path, period: CapPeriod, source: SourceReceipt
) -> ParsedOfgemPeriod:
    """Parse one official final Annex 9 workbook after its signature matches."""
    return _parse_layout(Path(path), period, source, _ANNEX9_LAYOUT)


def parse_ofgem_period(
    path: Path, period: CapPeriod, source: SourceReceipt
) -> ParsedOfgemPeriod:
    """Dispatch by the locked parser family without trying a fallback parser."""
    parser_family = period.parser_family.casefold()
    if parser_family.startswith("dtc model"):
        return parse_dtc_workbook(path, period, source)
    if "annex 9" in parser_family:
        return parse_annex9_workbook(path, period, source)
    raise ValueError(f"unknown Ofgem parser family: {period.parser_family!r}")


def build_context_rows(
    parsed_periods: Sequence[ParsedOfgemPeriod],
) -> pd.DataFrame:
    """Return exactly two official GB-average Direct Debit rows per period."""
    records: list[pd.DataFrame] = []
    for parsed in parsed_periods:
        selected = parsed.gb_average_rows[
            (parsed.gb_average_rows["payment_method"] == "Direct Debit")
            & (parsed.gb_average_rows["fuel"].isin(["electricity", "gas"]))
        ].copy()
        if len(selected) != 2 or set(selected["fuel"]) != {"electricity", "gas"}:
            raise ValueError(
                f"period {parsed.period.period_start} lacks exactly two official "
                "GB-average Direct Debit fuel rows"
            )
        records.append(selected)
    if not records:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    context = pd.concat(records, ignore_index=True)
    fuel_order = pd.Categorical(
        context["fuel"], categories=["electricity", "gas"], ordered=True
    )
    context = (
        context.assign(_fuel_order=fuel_order)
        .sort_values(["period_start", "_fuel_order"], kind="stable")
        .drop(columns="_fuel_order")
        .reset_index(drop=True)
    )
    return context
