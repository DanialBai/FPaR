#!/usr/bin/env python3
"""Reproduce v4.7 SI Table S41 from the writing repository's existing Source Data.

This is a descriptive publication summary. It does not refit incomes, change the
182 reference hidden-exposure labels, or alter the companion analysis repository.
The ONS benchmark values were transcribed from Table 1 of the FYE 2023 bulletin.
"""

from __future__ import annotations

import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SI = ROOT / "paper1" / "supplementary"
DATA = SI / "source_data"
ONS_URL = (
    "https://www.ons.gov.uk/peoplepopulationandcommunity/personalandhouseholdfinances/"
    "incomeandwealth/bulletins/smallareamodelbasedincomeestimates/financialyearending2023"
)
INPUT_NAMES = (
    "canonical_lsoa_diagnostics.csv",
    "figure5_lsoa_city_mechanisms.csv",
    "table_income_msoa_mean_calibration.csv",
)
THRESHOLD = Decimal("34500")
EXPECTED_CITY_COUNTS = {
    "Birmingham": (39, 5),
    "Bristol, City of": (38, 23),
    "Liverpool": (24, 6),
    "Manchester": (33, 1),
    "Solihull": (26, 20),
    "Westminster": (22, 17),
}


def read_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def unique_index(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    result = {row[key]: row for row in rows}
    assert len(result) == len(rows), f"Duplicate {key} in input"
    return result


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def percentage(numerator: int, denominator: int) -> str:
    return f"{Decimal(numerator) * 100 / Decimal(denominator):.1f}"


def main() -> None:
    diagnostics = unique_index(read_csv(INPUT_NAMES[0]), "lsoa21cd")
    profiles = unique_index(read_csv(INPUT_NAMES[1]), "lsoa21cd")
    calibration = unique_index(read_csv(INPUT_NAMES[2]), "msoa21cd")
    hidden = sorted(
        (row for row in diagnostics.values() if row["hidden_fuel_price_exposure_broad"] == "True"),
        key=lambda row: (row["ladnm"], row["lsoa21cd"]),
    )
    assert len(hidden) == 182, "Reference hidden class changed"

    lsoa_rows = []
    for row in hidden:
        profile = profiles[row["lsoa21cd"]]
        anchor = calibration[row["msoa21cd"]]
        assert profile["msoa21cd"] == row["msoa21cd"]
        assert profile["ladnm"] == row["ladnm"] == anchor["ladnm"]
        mean = Decimal(profile["average_income"])
        parent_mean = Decimal(anchor["official_fye2023_msoa_ahc_mean_gbp"])
        assert mean.is_finite() and parent_mean.is_finite()
        lsoa_rows.append({
            "lsoa21cd": row["lsoa21cd"],
            "msoa21cd": row["msoa21cd"],
            "ladcd": row["ladcd"],
            "ladnm": row["ladnm"],
            "reference_hidden_exposure": "True",
            "fitted_lsoa_mean_equivalised_ahc_income_fye2023_gbp": str(mean),
            "parent_msoa_mean_equivalised_ahc_income_fye2023_gbp": str(parent_mean),
            "ons_median_msoa_mean_equivalised_ahc_income_fye2023_gbp": str(THRESHOLD),
            "fitted_lsoa_mean_strictly_above_benchmark": str(mean > THRESHOLD),
            "parent_msoa_mean_strictly_above_benchmark": str(parent_mean > THRESHOLD),
            "weight": "1",
        })

    city_rows = []
    for city, expected in EXPECTED_CITY_COUNTS.items():
        members = [row for row in lsoa_rows if row["ladnm"] == city]
        numerator = sum(row["fitted_lsoa_mean_strictly_above_benchmark"] == "True" for row in members)
        assert (len(members), numerator) == expected, (city, len(members), numerator)
        city_rows.append({
            "ladnm": city,
            "hidden_lsoa_count": len(members),
            "above_benchmark_lsoa_count": numerator,
            "above_benchmark_share_percent": percentage(numerator, len(members)),
            "benchmark_gbp": str(THRESHOLD),
            "weighting": "equal_LSOA",
        })
    total = sum(row["above_benchmark_lsoa_count"] for row in city_rows)
    assert total == 72
    city_rows.append({
        "ladnm": "All six areas",
        "hidden_lsoa_count": len(lsoa_rows),
        "above_benchmark_lsoa_count": total,
        "above_benchmark_share_percent": percentage(total, len(lsoa_rows)),
        "benchmark_gbp": str(THRESHOLD),
        "weighting": "equal_LSOA",
    })

    sensitivity_rows = []
    checks = [{"check": "unique_complete_hidden_income_join", "expected": 182, "actual": len(lsoa_rows), "status": "PASS"}]
    for threshold, expected in ((30100, 96), (34450, 72), (34500, 72), (34550, 72), (38400, 51), (42800, 36)):
        count = sum(Decimal(row["fitted_lsoa_mean_equivalised_ahc_income_fye2023_gbp"]) > threshold for row in lsoa_rows)
        assert count == expected, (threshold, count, expected)
        sensitivity_rows.append({
            "comparison": f"fitted_lsoa_mean_above_{threshold}",
            "income_measure": "fitted_LSOA_mean_equivalised_AHC_FYE2023",
            "benchmark_gbp": threshold,
            "excluded_city": "",
            "denominator_lsoa_count": len(lsoa_rows),
            "numerator_lsoa_count": count,
            "share_percent": percentage(count, len(lsoa_rows)),
            "weighting": "equal_LSOA",
        })
        checks.append({"check": f"threshold_{threshold}", "expected": expected, "actual": count, "status": "PASS"})
    parent_count = sum(row["parent_msoa_mean_strictly_above_benchmark"] == "True" for row in lsoa_rows)
    assert parent_count == 67
    sensitivity_rows.append({
        "comparison": "parent_msoa_mean_above_34500",
        "income_measure": "parent_MSOA_mean_equivalised_AHC_FYE2023",
        "benchmark_gbp": str(THRESHOLD),
        "excluded_city": "",
        "denominator_lsoa_count": len(lsoa_rows),
        "numerator_lsoa_count": parent_count,
        "share_percent": percentage(parent_count, len(lsoa_rows)),
        "weighting": "equal_LSOA",
    })
    checks.append({"check": "parent_msoa_comparison", "expected": 67, "actual": parent_count, "status": "PASS"})
    for city, (denominator, numerator) in EXPECTED_CITY_COUNTS.items():
        sensitivity_rows.append({
            "comparison": "leave_one_city_out",
            "income_measure": "fitted_LSOA_mean_equivalised_AHC_FYE2023",
            "benchmark_gbp": str(THRESHOLD),
            "excluded_city": city,
            "denominator_lsoa_count": len(lsoa_rows) - denominator,
            "numerator_lsoa_count": total - numerator,
            "share_percent": percentage(total - numerator, len(lsoa_rows) - denominator),
            "weighting": "equal_LSOA",
        })
        checks.append({"check": f"city_count_{city}", "expected": f"{numerator}/{denominator}", "actual": f"{numerator}/{denominator}", "status": "PASS"})

    output_paths = []
    for name, rows in (
        ("income_benchmark_lsoa.csv", lsoa_rows),
        ("income_benchmark_by_city.csv", city_rows),
        ("income_benchmark_sensitivity.csv", sensitivity_rows),
    ):
        path = DATA / name
        write_csv(path, rows)
        output_paths.append(path)

    table = r"""% Generated by scripts/generate_paper1_income_benchmark.py; do not edit values manually.
\begin{table}[!htbp]
\centering
\caption{Reference hidden-exposure neighbourhoods above the government small-area income benchmark.}
\label{tab:supp-income-benchmark}
\begin{tabular}{lrrr}
\toprule
Area & Hidden areas & Above benchmark & Share (\%) \\
\midrule
"""
    for row in city_rows:
        city = "Bristol" if row["ladnm"] == "Bristol, City of" else row["ladnm"]
        if city == "All six areas":
            table += "\\midrule\n"
        table += f"{city} & {row['hidden_lsoa_count']} & {row['above_benchmark_lsoa_count']} & {row['above_benchmark_share_percent']}" + r" \\" + "\n"
    table += r"""\bottomrule
\end{tabular}
\medskip
\begin{minipage}{0.98\linewidth}\footnotesize
\textit{Notes:} Fitted LSOA mean equivalised disposable annual household income after housing costs is compared with \pounds34,500, the ONS FYE 2023 median of MSOA mean incomes across England and Wales. Each reference hidden LSOA receives equal weight. The pooled percentage is the LSOA share, 72 of 182. Source Data: \path{income_benchmark_by_city.csv}, \path{income_benchmark_lsoa.csv} and \path{income_benchmark_sensitivity.csv}.
\end{minipage}
\end{table}
"""
    table_path = SI / "sections" / "tables" / "income_benchmark.tex"
    table_path.write_text(table, encoding="utf-8")
    output_paths.append(table_path)
    qa_path = SI / "income_benchmark_qa.csv"
    write_csv(qa_path, checks)
    output_paths.append(qa_path)
    manifest = {
        "schema_version": 1,
        "purpose": "Reconstruct supervisor v4.7 SI Table S41 and income-breadth context from existing publication data",
        "scope": "Descriptive counts only; no income fitting, risk recalculation, classification changes or intervention estimates",
        "supervisor_provenance": "20260915/v4.7/supplementary/main.pdf, section 10.13 and Table S41, pp. 54-55; underlying table/source files absent from supplied package",
        "reproduce": "python scripts/generate_paper1_income_benchmark.py",
        "benchmark": {
            "source_url": ONS_URL,
            "source_table": "Table 1, net annual income after housing costs, equivalised",
            "source_release_date": "2025-12-10",
            "verified_date": "2026-09-16",
            "year": "FYE 2023",
            "geography": "MSOAs in England and Wales",
            "median_gbp": 34500,
            "percentile_25_gbp": 30100,
            "percentile_75_gbp": 38400,
            "percentile_90_gbp": 42800,
            "interpretation": "Median of area mean incomes; not a household poverty threshold or national LSOA income rank",
        },
        "denominator": "182 fixed reference hidden-exposure LSOAs, each weighted equally",
        "numerator_rule": "Fitted LSOA mean income strictly greater than benchmark",
        "above_benchmark": total,
        "share_percent": percentage(total, len(lsoa_rows)),
        "checks_passed": len(checks),
        "generator_sha256": sha256(Path(__file__)),
        "input_sha256": {str((DATA / name).relative_to(ROOT)).replace('\\', '/'): sha256(DATA / name) for name in INPUT_NAMES},
        "output_sha256": {str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path) for path in output_paths},
    }
    (SI / "income_benchmark_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Table S41: {total}/{len(lsoa_rows)} = {percentage(total, len(lsoa_rows))}%; parent-MSOA comparison {parent_count}/182; {len(checks)} checks PASS")


if __name__ == "__main__":
    main()
