"""Regional Direct Debit cap rates for October 2026 to March 2027 from Ofgem's Annex 9 workbooks.

The accepted price spine ends with July-September 2026 (S6c). This script adds two complete
tariff states in the same units:

    S6d  1 October to 31 December 2026   Annex 9 v1.11, published 26 August 2026
    S7   1 January to 31 March 2027      Annex 9 v1.12, published 25 November 2026

For each of the fourteen regions it reads the "Other Payment Method" (Direct Debit) block of sheet
"1a Levelised DTC": annual charges at nil consumption and at the benchmark consumption, for
single-rate electricity and for gas. Standing charge = nil / 365; unit rate = (benchmark - nil) /
benchmark kWh. Gas carries 5% VAT. Electricity carries no VAT from 1 October 2026 to 30 June 2027,
so its consumer rate equals the workbook value. The GB averages must reproduce the rates that
Ofgem publishes for consumers.

Run with an isolated interpreter because the workbooks are downloaded files:

    python -I scripts/england_fuel_risk/tariff_update.py --output <csv> \
        --workbook S6d=<v1.11.xlsx> --workbook S7=<v1.12.xlsx>
"""

import argparse
import hashlib
from pathlib import Path

import openpyxl
import pandas as pd

REGIONS = ["North West", "Northern", "Yorkshire", "Northern Scotland", "Southern", "Southern Scotland", "N Wales and Mersey",
           "London", "South East", "Eastern", "East Midlands", "Midlands", "Southern Western", "South Wales"]
BENCHMARK_KWH = {"electricity": 2500.0, "gas": 9500.0}
VAT = {"electricity": 1.00, "gas": 1.05}
PERIODS = {"S6d": ("October 2026 - December 2026", "2026-10-01", "2026-12-31"),
           "S7": ("January 2027 - March 2027", "2027-01-01", "2027-03-31")}
# GB-average Direct Debit consumer rates on Ofgem's "Energy price cap unit rates and standing charges" page
# (unit p/kWh, standing p/day), read on 25 November 2026.
PUBLISHED = {"S6d": {"electricity": (26.32, 54.83), "gas": (7.97, 29.68)},
             "S7": {"electricity": (32.69, 54.77), "gas": (10.96, 29.65)}}


def parse(path: Path, scenario: str) -> pd.DataFrame:
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    sheet = workbook[next(name for name in workbook.sheetnames if name.strip().lower() == "1a levelised dtc")]
    rows = list(sheet.iter_rows(min_row=1, max_row=30, max_col=8, values_only=True))
    period = str(rows[5][2]).strip()
    if period != PERIODS[scenario][0]:
        raise ValueError(f"{path.name}: charge restriction period is {period!r}, expected {PERIODS[scenario][0]!r}")
    if str(rows[8][1]).strip() != "Other Payment Method" or [str(v) for v in rows[10][2:8]] != [
            "ElecSingle_Other_Nil", "ElecSingle_Other_Benchmark", "ElecMulti_Other_Nil", "ElecMulti_Other_Benchmark",
            "Gas_Other_Nil", "Gas_Other_Benchmark"]:
        raise ValueError(f"{path.name}: unexpected Direct Debit block layout")
    block = rows[13:27]
    if [str(r[1]).strip() for r in block] != REGIONS or str(rows[27][1]).strip() != "GB average":
        raise ValueError(f"{path.name}: unexpected region rows")
    records = []
    for r in block:
        for fuel, nil, bench in (("electricity", r[2], r[3]), ("gas", r[6], r[7])):
            records.append({"scenario_id": scenario, "period_start": PERIODS[scenario][1], "period_end": PERIODS[scenario][2],
                            "ofgem_region": str(r[1]).strip(), "payment_method": "Direct Debit", "fuel": fuel,
                            "unit_rate_p_per_kwh_inc_vat": 100 * VAT[fuel] * (float(bench) - float(nil)) / BENCHMARK_KWH[fuel],
                            "standing_p_per_day_inc_vat": 100 * VAT[fuel] * float(nil) / 365,
                            "vat_multiplier": VAT[fuel], "source_file": path.name,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    table = pd.DataFrame(records)
    for fuel, (unit, standing) in PUBLISHED[scenario].items():
        gb = table[table.fuel.eq(fuel)]
        got = (round(gb.unit_rate_p_per_kwh_inc_vat.mean(), 2), round(gb.standing_p_per_day_inc_vat.mean(), 2))
        if abs(got[0] - unit) > .011 or abs(got[1] - standing) > .011:
            raise ValueError(f"{scenario} {fuel}: GB average {got} differs from the published {(unit, standing)}")
        print(scenario, fuel, "GB average unit, standing:", got, "published:", (unit, standing))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", action="append", required=True, help="SCENARIO=path")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = [parse(Path(item.split("=", 1)[1]), item.split("=", 1)[0]) for item in args.workbook]
    table = pd.concat(parts, ignore_index=True)
    if len(table) != 2 * 14 * len(parts) or table.isna().any().any():
        raise ValueError("Incomplete supplementary tariff table")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.groupby(["scenario_id", "fuel"])[["unit_rate_p_per_kwh_inc_vat", "standing_p_per_day_inc_vat"]].agg(["min", "mean", "max"]).round(3).to_string())
