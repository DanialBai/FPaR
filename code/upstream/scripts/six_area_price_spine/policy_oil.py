"""Strict official adapters for EPG regional rates and DESNZ heating oil."""

from __future__ import annotations

from datetime import date
from html.parser import HTMLParser
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Sequence

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
import pandas as pd

from .config import (
    OFGEM_REGIONS,
    PAYMENT_METHODS,
    PRICE_SCENARIOS,
    SOURCE_SPECS,
    VAT_MULTIPLIER,
)
from .ofgem import _normalise_payment, _normalise_region
from .sources import sha256_file


EPG_PERIOD = ("2022-10-01", "2022-12-31")


def _static_source_url(source_id: str) -> str:
    matches = [
        str(spec.source_url).strip()
        for spec in SOURCE_SPECS
        if spec.source_id == source_id
    ]
    if len(matches) != 1 or not re.fullmatch(r"https://\S+", matches[0]):
        raise RuntimeError(
            f"static source registry lacks one valid HTTPS URL for {source_id}"
        )
    return matches[0]


EPG_SOURCE_URL = _static_source_url("govuk_epg_2022_oct_dec")
DESNZ_SOURCE_URL = _static_source_url("desnz_heating_oil")
EPG_PAYMENT_CAPTIONS = MappingProxyType(
    {
        "direct debit (and other payment types)": "Direct Debit",
        "standard credit (paying after usage)": "Standard Credit",
        "prepayment meters": "Prepayment",
    }
)
EPG_RATE_HEADER = (
    "region",
    "electricity: single-rate metering arrangement (p/kwh ex vat)",
    "gas (p/kwh ex vat)",
)
OIL_SHEET = "4.1.1"
OIL_VAT_EVIDENCE_SHEET = "4.1.3"
OIL_PRODUCT = "standard_grade_burning_oil"
MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
MONTHS = {
    name.casefold(): number
    for number, name in enumerate(MONTH_NAMES, start=1)
}


class _EPGTableParser(HTMLParser):
    """Collect table labels and cell text without accepting processed derivatives."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[dict[str, object]] = []
        self.visible_text: list[str] = []
        self._heading: list[str] | None = None
        self._last_heading = ""
        self._table: dict[str, object] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._caption: list[str] | None = None

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        lowered = tag.casefold()
        if lowered in {"h2", "h3", "h4"}:
            self._heading = []
        elif lowered == "table":
            self._table = {"heading": self._last_heading, "caption": "", "rows": []}
        elif lowered == "caption" and self._table is not None:
            self._caption = []
        elif lowered == "tr" and self._table is not None:
            self._row = []
        elif lowered in {"th", "td"} and self._row is not None:
            self._cell = []

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if text:
            self.visible_text.append(text)
            if self._heading is not None:
                self._heading.append(text)
            if self._caption is not None:
                self._caption.append(text)
            if self._cell is not None:
                self._cell.append(text)

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.casefold()
        if lowered in {"h2", "h3", "h4"} and self._heading is not None:
            self._last_heading = " ".join(self._heading)
            self._heading = None
        elif lowered == "caption" and self._caption is not None:
            if self._table is not None:
                self._table["caption"] = " ".join(self._caption)
            self._caption = None
        elif lowered in {"th", "td"} and self._cell is not None:
            if self._row is not None:
                self._row.append(" ".join(self._cell))
            self._cell = None
        elif lowered == "tr" and self._row is not None:
            if self._table is not None and self._row:
                self._table["rows"].append(self._row)  # type: ignore[union-attr]
            self._row = None
        elif lowered == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None


def _unique_vat_basis(texts: Sequence[str], *, source: str) -> tuple[str, float]:
    text = " ".join(texts).casefold()
    ex_vat = bool(
        re.search(r"\b(?:excluding|exclude(?:s|d)?|ex)\s+vat\b", text)
    )
    inc_vat = bool(
        re.search(r"\b(?:including|include(?:s|d)?)\s+vat\b", text)
    )
    if ex_vat == inc_vat:
        raise ValueError(f"{source} VAT evidence is missing or ambiguous")
    return ("ex_vat", VAT_MULTIPLIER) if ex_vat else ("inc_vat", 1.0)


def _parse_epg_source(path: Path) -> pd.DataFrame:
    parser = _EPGTableParser()
    try:
        parser.feed(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError("official EPG HTML snapshot is unreadable") from exc
    if len(parser.tables) != len(PAYMENT_METHODS):
        raise ValueError("official EPG HTML must contain exactly three rate tables")
    raw_vat_status, vat_multiplier = _unique_vat_basis(
        parser.visible_text, source="EPG HTML"
    )
    if raw_vat_status != "ex_vat" or vat_multiplier != VAT_MULTIPLIER:
        raise ValueError("official EPG source must document ex-VAT unit rates")
    visible = " ".join(parser.visible_text).casefold()
    if (
        "1 october" not in visible
        or "31 december 2022" not in visible
    ):
        raise ValueError("official EPG HTML period evidence is missing")

    records: list[dict[str, object]] = []
    seen_payments: set[str] = set()
    for table_number, table in enumerate(parser.tables, start=1):
        label = _normalise_cell_text(table["caption"] or table["heading"])
        payment = EPG_PAYMENT_CAPTIONS.get(label.casefold())
        if payment is None or payment not in PAYMENT_METHODS:
            raise ValueError(
                f"EPG HTML table {table_number} has an unknown caption signature"
            )
        if payment in seen_payments:
            raise ValueError("official EPG HTML contains a duplicate payment table")
        seen_payments.add(payment)
        rows = table["rows"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("official EPG HTML rate table is empty")
        header = tuple(
            _normalise_cell_text(value).casefold() for value in rows[0]
        )
        if header != EPG_RATE_HEADER:
            raise ValueError("official EPG HTML table has an unknown column signature")
        for source_row, values in enumerate(rows[1:], start=1):
            if len(values) != 3:
                raise ValueError("official EPG HTML table row has an unknown shape")
            raw_region = " ".join(str(values[0]).split())
            region = _normalise_region(
                raw_region, f"EPG HTML table {table_number} row {source_row}"
            )
            try:
                electricity = float(values[1])
                gas = float(values[2])
            except (TypeError, ValueError) as exc:
                raise ValueError("official EPG HTML unit rate is not numeric") from exc
            if not all(
                math.isfinite(value) and value > 0 for value in (electricity, gas)
            ):
                raise ValueError(
                    "official EPG HTML unit rates must be positive and finite"
                )
            records.append(
                {
                    "ofgem_region": region,
                    "payment_method": payment,
                    "unit_rate_raw_region": raw_region,
                    "unit_rate_raw_payment_method": label,
                    "unit_rate_source_table": payment,
                    "unit_rate_source_row": source_row,
                    "electricity_raw_ex_vat": electricity,
                    "gas_raw_ex_vat": gas,
                    "raw_vat_status": raw_vat_status,
                    "vat_multiplier": vat_multiplier,
                    "epg_source_key": f"{region}|{payment}",
                }
            )
    source_rows = pd.DataFrame(records)
    expected_keys = {
        (region, payment)
        for region in OFGEM_REGIONS
        for payment in PAYMENT_METHODS
    }
    actual_keys = set(
        source_rows[["ofgem_region", "payment_method"]].itertuples(
            index=False, name=None
        )
    )
    if (
        len(source_rows) != 42
        or source_rows.duplicated(["ofgem_region", "payment_method"]).any()
        or actual_keys != expected_keys
    ):
        raise ValueError(
            "EPG source keys must be complete and unique for the exact 14 x 3 contract"
        )
    return source_rows


def _prepare_s3_rows(s3_rows: pd.DataFrame) -> pd.DataFrame:
    required = {
        "period_start",
        "period_end",
        "ofgem_region",
        "payment_method",
        "fuel",
        "standing_p_per_day_inc_vat",
        "benchmark_kwh",
        "source_file",
        "source_sheet",
        "source_url",
        "source_version",
        "sha256",
    }
    missing_columns = sorted(required - set(s3_rows.columns))
    if missing_columns:
        raise ValueError(f"S3 rows are missing required columns: {missing_columns}")
    s3 = s3_rows.copy()
    s3["ofgem_region"] = [
        _normalise_region(value, f"S3 row {index}")
        for index, value in enumerate(s3["ofgem_region"])
    ]
    s3["payment_method"] = [
        _normalise_payment(value, f"S3 row {index}")
        for index, value in enumerate(s3["payment_method"])
    ]
    if set(zip(s3["period_start"], s3["period_end"])) != {EPG_PERIOD}:
        raise ValueError("S3 rows do not have exact EPG period equality")
    if set(s3["fuel"]) != {"electricity", "gas"}:
        raise ValueError("S3 rows must contain exactly electricity and gas")
    expected_keys = {
        (region, payment, fuel)
        for region in OFGEM_REGIONS
        for payment in PAYMENT_METHODS
        for fuel in ("electricity", "gas")
    }
    actual_keys = set(
        s3[["ofgem_region", "payment_method", "fuel"]].itertuples(
            index=False, name=None
        )
    )
    if (
        len(s3) != 84
        or s3.duplicated(["ofgem_region", "payment_method", "fuel"]).any()
        or actual_keys != expected_keys
    ):
        raise ValueError(
            "S3 source keys must be complete and unique for the exact 14 x 3 x 2 contract"
        )
    standing = pd.to_numeric(s3["standing_p_per_day_inc_vat"], errors="coerce")
    if not standing.map(lambda value: math.isfinite(value) and value > 0).all():
        raise ValueError("S3 standing charges must be positive and finite")
    return s3


def load_epg_regional_rates(path: Path, s3_rows: pd.DataFrame) -> pd.DataFrame:
    """Parse three official EPG HTML tables and attach exact S3 standing charges."""
    path = Path(path)
    epg = _parse_epg_source(path)
    expanded = epg.loc[epg.index.repeat(2)].reset_index(drop=True)
    expanded["fuel"] = ["electricity", "gas"] * len(epg)
    expanded["unit_rate_raw_value_ex_vat"] = [
        row.electricity_raw_ex_vat
        if row.fuel == "electricity"
        else row.gas_raw_ex_vat
        for row in expanded.itertuples()
    ]
    expanded["unit_rate_p_per_kwh_inc_vat"] = (
        expanded["unit_rate_raw_value_ex_vat"] * VAT_MULTIPLIER
    )
    s3 = _prepare_s3_rows(s3_rows)
    merged = expanded.merge(
        s3,
        on=["ofgem_region", "payment_method", "fuel"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_s3"),
    )
    if len(merged) != 84 or merged["standing_p_per_day_inc_vat"].isna().any():
        raise ValueError("EPG and S3 exact key reconciliation failed")

    source_digest = sha256_file(path)
    rows = pd.DataFrame(
        {
            "period_start": merged["period_start"],
            "period_end": merged["period_end"],
            "ofgem_region": merged["ofgem_region"],
            "price_geography": "Ofgem region",
            "payment_method": merged["payment_method"],
            "meter_type": merged["fuel"].map(
                {"electricity": "electricity_single_rate", "gas": "gas"}
            ),
            "fuel": merged["fuel"],
            "unit_rate_p_per_kwh_inc_vat": merged[
                "unit_rate_p_per_kwh_inc_vat"
            ],
            "standing_p_per_day_inc_vat": merged[
                "standing_p_per_day_inc_vat"
            ],
            "benchmark_kwh": merged["benchmark_kwh"],
            "raw_vat_status": "ex_vat",
            "vat_multiplier": VAT_MULTIPLIER,
            "canonical_vat_status": "inc_vat",
            "price_currency": "GBP",
            "unit_rate_unit": "p_per_kwh_inc_vat",
            "standing_charge_unit": "p_per_day_inc_vat",
            "price_basis": "official_epg_unit_rate_plus_ofgem_s3_standing",
            "source_file": path.name,
            "source_sheet": merged["unit_rate_source_table"],
            "source_url": EPG_SOURCE_URL,
            "source_version": pd.NA,
            "download_date": pd.NA,
            "sha256": source_digest,
            "parser_fallback_flag": False,
            "proxy_flag": False,
            "hybrid_source_flag": True,
            "notes": "EPG unit rate; S3 Ofgem standing charge.",
            "epg_source_key": merged["epg_source_key"],
            "unit_rate_raw_region": merged["unit_rate_raw_region"],
            "unit_rate_raw_payment_method": merged[
                "unit_rate_raw_payment_method"
            ],
            "unit_rate_raw_value_ex_vat": merged[
                "unit_rate_raw_value_ex_vat"
            ],
            "unit_rate_source_file": path.name,
            "unit_rate_source_table": merged["unit_rate_source_table"],
            "unit_rate_source_url": EPG_SOURCE_URL,
            "unit_rate_source_sha256": source_digest,
            "standing_charge_source_file": merged["source_file"],
            "standing_charge_source_sheet": merged["source_sheet"],
            "standing_charge_source_url": merged["source_url"],
            "standing_charge_source_version": merged["source_version"],
            "standing_charge_sha256": merged["sha256"],
        }
    )
    if (
        len(rows) != 84
        or rows.duplicated(["ofgem_region", "payment_method", "fuel"]).any()
        or set(
            rows[["ofgem_region", "payment_method", "fuel"]].itertuples(
                index=False, name=None
            )
        )
        != {
            (region, payment, fuel)
            for region in OFGEM_REGIONS
            for payment in PAYMENT_METHODS
            for fuel in ("electricity", "gas")
        }
    ):
        raise ValueError("hybrid EPG output failed its exact row contract")
    return rows


def _normalise_cell_text(value: object) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _find_oil_header(sheet) -> tuple[int, int, str]:
    header_rows = [
        row
        for row in range(1, min(sheet.max_row, 100) + 1)
        if _normalise_cell_text(sheet.cell(row, 1).value).casefold() == "year"
        and _normalise_cell_text(sheet.cell(row, 2).value).casefold() == "month"
    ]
    if len(header_rows) != 1:
        raise ValueError("DESNZ 4.1.1 Year/Month header is missing or ambiguous")
    header_row = header_rows[0]
    candidates: list[tuple[int, str]] = []
    for column in range(3, sheet.max_column + 1):
        label = _normalise_cell_text(sheet.cell(header_row, column).value)
        if "burning oil" in label.casefold():
            candidates.append((column, label))
    if len(candidates) != 1:
        raise ValueError(
            "DESNZ standard-grade burning-oil column is missing or ambiguous"
        )
    column, label = candidates[0]
    signature = re.fullmatch(
        r"(?P<product>[^()[\]]+)\s+\((?P<unit>[^()[\]]+)\)\s+"
        r"(?P<note>\[[^()[\]]+\])",
        label,
        flags=re.I,
    )
    if signature is None:
        raise ValueError(
            "DESNZ standard-grade burning-oil header has an unknown signature"
        )
    product = _normalise_cell_text(signature.group("product"))
    unit = _normalise_cell_text(signature.group("unit"))
    note = _normalise_cell_text(signature.group("note"))
    if product.casefold() != "standard grade burning oil":
        raise ValueError(
            "DESNZ heating-oil product must be exactly Standard grade burning oil"
        )
    if unit.casefold() != "pence per litre":
        raise ValueError(
            "DESNZ standard-grade burning-oil unit must be unambiguously Pence per litre"
        )
    if note.casefold() != "[note 1]":
        raise ValueError(
            "DESNZ standard-grade burning-oil note suffix is not the controlled [Note 1]"
        )
    return header_row, column, label


def _oil_vat_basis(workbook) -> tuple[str, float, str]:
    if OIL_VAT_EVIDENCE_SHEET not in workbook:
        raise ValueError("DESNZ VAT evidence sheet 4.1.3 is missing")
    sheet = workbook[OIL_VAT_EVIDENCE_SHEET]
    evidence = [
        _normalise_cell_text(cell.value)
        for row in sheet.iter_rows()
        for cell in row
        if isinstance(cell.value, str) and "vat" in cell.value.casefold()
    ]
    raw_vat_status, multiplier = _unique_vat_basis(
        evidence, source="DESNZ heating-oil"
    )
    if raw_vat_status != "inc_vat":
        raise ValueError(
            "DESNZ heating-oil VAT evidence must document VAT-inclusive prices"
        )
    matching = [
        text
        for text in evidence
        if re.search(r"\bprices?\s+include(?:s|d)?\s+vat\b", text, flags=re.I)
    ]
    if len(matching) != 1:
        raise ValueError("DESNZ heating-oil VAT evidence is missing or ambiguous")
    return raw_vat_status, multiplier, matching[0]


def load_desnz_heating_oil(path: Path) -> pd.DataFrame:
    """Parse exact standard-grade burning-oil monthly prices from DESNZ 4.1.1."""
    path = Path(path)
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except (OSError, ValueError) as exc:
        raise ValueError("DESNZ heating-oil workbook is unreadable") from exc
    try:
        if OIL_SHEET not in workbook:
            raise ValueError("DESNZ workbook is missing sheet 4.1.1")
        sheet = workbook[OIL_SHEET]
        title = _normalise_cell_text(sheet["A1"].value).casefold()
        if "table 4.1.1" not in title or "(monthly)" not in title:
            raise ValueError("DESNZ 4.1.1 monthly sheet signature is unknown")
        header_row, oil_column, source_header = _find_oil_header(sheet)
        raw_vat_status, vat_multiplier, vat_evidence = _oil_vat_basis(workbook)
        source_digest = sha256_file(path)
        records: list[dict[str, object]] = []
        for row in range(header_row + 1, sheet.max_row + 1):
            raw_year = sheet.cell(row, 1).value
            raw_month = sheet.cell(row, 2).value
            raw_price = sheet.cell(row, oil_column).value
            if raw_year is None and raw_month is None and raw_price is None:
                continue
            if isinstance(raw_year, bool) or not isinstance(raw_year, (int, float)):
                raise ValueError(
                    f"DESNZ year at data row {row} is missing or nonnumeric"
                )
            year = int(raw_year)
            if float(raw_year) != year:
                raise ValueError(f"DESNZ year at row {row} is not integral")
            if isinstance(raw_month, date):
                if raw_month.year != year:
                    raise ValueError(
                        f"DESNZ month date year at row {row} conflicts with Year"
                    )
                month = raw_month.month
                month_label = MONTH_NAMES[month - 1]
            else:
                month_label = _normalise_cell_text(raw_month)
                month = MONTHS.get(month_label.casefold())
                if month is None:
                    raise ValueError(
                        f"DESNZ month label at row {row} is ambiguous"
                    )
            if isinstance(raw_price, bool) or not isinstance(
                raw_price, (int, float)
            ):
                raise ValueError(
                    f"DESNZ heating-oil price at row {row} is missing or nonnumeric"
                )
            price = float(raw_price)
            if not math.isfinite(price) or price <= 0:
                raise ValueError(
                    f"DESNZ heating-oil price at row {row} is not positive and finite"
                )
            records.append(
                {
                    "month_start": f"{year:04d}-{month:02d}-01",
                    "year": year,
                    "month_name": month_label,
                    "product": OIL_PRODUCT,
                    "oil_p_per_litre_inc_vat": price,
                    "raw_vat_status": raw_vat_status,
                    "vat_multiplier": vat_multiplier,
                    "canonical_vat_status": "inc_vat",
                    "oil_price_unit": "p_per_litre_inc_vat",
                    "source_file": path.name,
                    "source_sheet": OIL_SHEET,
                    "source_column": get_column_letter(oil_column),
                    "source_column_label": source_header,
                    "vat_evidence_sheet": OIL_VAT_EVIDENCE_SHEET,
                    "vat_evidence": vat_evidence,
                    "source_url": DESNZ_SOURCE_URL,
                    "sha256": source_digest,
                }
            )
    finally:
        workbook.close()
    monthly = pd.DataFrame(records).sort_values(
        "month_start", kind="stable"
    ).reset_index(drop=True)
    if monthly.empty:
        raise ValueError("DESNZ 4.1.1 contains no standard-grade burning-oil rows")
    if monthly.duplicated(["month_start"]).any():
        raise ValueError("DESNZ heating-oil source contains a duplicate month")
    return monthly


def _scenario(scenario_id: str):
    matches = [
        scenario for scenario in PRICE_SCENARIOS
        if scenario.scenario_id == scenario_id
    ]
    if len(matches) != 1:
        raise ValueError(f"price scenario registry lacks unique {scenario_id}")
    return matches[0]


def build_oil_scenarios(monthly_oil: pd.DataFrame) -> pd.DataFrame:
    """Aggregate exact S0-oil and S5 windows with no regulated-tariff fields."""
    required = {
        "month_start",
        "oil_p_per_litre_inc_vat",
        "raw_vat_status",
        "vat_multiplier",
        "canonical_vat_status",
        "source_file",
        "source_sheet",
        "source_url",
        "sha256",
    }
    missing = sorted(required - set(monthly_oil.columns))
    if missing:
        raise ValueError(f"monthly oil rows are missing required columns: {missing}")
    monthly = monthly_oil.copy()
    parsed_months = pd.to_datetime(monthly["month_start"], errors="coerce")
    if (
        parsed_months.isna().any()
        or not (parsed_months.dt.day == 1).all()
        or monthly.duplicated(["month_start"]).any()
    ):
        raise ValueError("monthly oil rows contain invalid or duplicate months")
    monthly["_month"] = parsed_months.dt.strftime("%Y-%m-01")
    prices = pd.to_numeric(
        monthly["oil_p_per_litre_inc_vat"], errors="coerce"
    )
    if not prices.map(lambda value: math.isfinite(value) and value > 0).all():
        raise ValueError("monthly oil prices must be positive and finite")
    monthly["_price"] = prices

    records: list[dict[str, object]] = []
    for scenario_id in ("S0-oil", "S5"):
        scenario = _scenario(scenario_id)
        expected = {
            timestamp.strftime("%Y-%m-01")
            for timestamp in pd.date_range(
                scenario.period_start, scenario.period_end, freq="MS"
            )
        }
        selected = monthly.loc[monthly["_month"].isin(expected)].copy()
        actual = set(selected["_month"])
        if actual != expected or len(selected) != len(expected):
            missing_months = sorted(expected - actual)
            raise ValueError(
                f"{scenario_id} month set is incomplete; missing months={missing_months}"
            )
        for column in (
            "raw_vat_status",
            "vat_multiplier",
            "canonical_vat_status",
            "source_file",
            "source_sheet",
            "source_url",
            "sha256",
        ):
            if selected[column].nunique(dropna=False) != 1:
                raise ValueError(
                    f"{scenario_id} monthly source metadata is ambiguous for {column}"
                )
        peak = selected.sort_values(
            ["_price", "_month"], ascending=[False, True], kind="stable"
        ).iloc[0]
        records.append(
            {
                "scenario_id": scenario_id,
                "scenario_label": scenario.label,
                "period_start": scenario.period_start,
                "period_end": scenario.period_end,
                "fuel": "heating_oil",
                "ofgem_region": pd.NA,
                "price_geography": pd.NA,
                "payment_method": pd.NA,
                "meter_type": pd.NA,
                "unit_rate_p_per_kwh_inc_vat": float("nan"),
                "standing_p_per_day_inc_vat": float("nan"),
                "benchmark_kwh": float("nan"),
                "oil_p_per_litre_inc_vat": math.fsum(selected["_price"])
                / len(selected),
                "month_count": len(selected),
                "s5_peak_month": (
                    peak["_month"] if scenario_id == "S5" else pd.NA
                ),
                "s5_peak_oil_p_per_litre_inc_vat": (
                    peak["_price"] if scenario_id == "S5" else float("nan")
                ),
                "raw_vat_status": selected["raw_vat_status"].iloc[0],
                "vat_multiplier": selected["vat_multiplier"].iloc[0],
                "canonical_vat_status": selected[
                    "canonical_vat_status"
                ].iloc[0],
                "price_currency": "GBP",
                "oil_price_unit": "p_per_litre_inc_vat",
                "unit_rate_unit": pd.NA,
                "standing_charge_unit": pd.NA,
                "price_basis": "official_desnz_monthly_standard_grade_burning_oil",
                "source_file": selected["source_file"].iloc[0],
                "source_sheet": selected["source_sheet"].iloc[0],
                "source_url": selected["source_url"].iloc[0],
                "sha256": selected["sha256"].iloc[0],
                "parser_fallback_flag": False,
                "proxy_flag": False,
                "hybrid_source_flag": False,
                "notes": "",
            }
        )
    scenarios = pd.DataFrame(records)
    if "q2" in scenarios.loc[
        scenarios["scenario_id"] == "S5", "scenario_label"
    ].iloc[0].casefold():
        raise ValueError("S5 must not be labelled Q2")
    return scenarios
