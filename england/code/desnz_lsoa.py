"""DESNZ domestic gas and electricity consumption by LSOA (2021 geography), selected years, to one long CSV.

    python -I desnz_lsoa.py <LSOA_domestic_gas_2010-2024.xlsx> <LSOA_domestic_elec_2010-2024.xlsx> <out.csv> [years...]

Gas is weather-corrected (gas years run mid-May to mid-May from 2015); electricity is not (electricity years run
February to January). Only England rows (E01 codes) are kept; the 'Unallocated' rows are dropped.
"""
import sys

import openpyxl
import pandas as pd

gas_path, elec_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
years = [str(y) for y in (sys.argv[4:] or range(2015, 2025))]
frames = []
for fuel, path in (("gas", gas_path), ("electricity", elec_path)):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    cover = [r[0] for r in wb["Cover sheet"].iter_rows(values_only=True) if r and r[0]]
    for line in cover:
        if any(k in str(line) for k in ("May", "February", "gas year", "electricity year", "weather")):
            print(f"[{fuel} cover] {line}")
    for year in years:
        ws = wb[year]
        rows = list(ws.iter_rows(values_only=True))
        head = next(i for i, r in enumerate(rows) if r and r[0] == "Local authority code")
        cols = ["ladcd", "ladnm", "msoa21cd", "msoanm", "lsoa21cd", "lsoanm", "meters", "total_kwh", "mean_kwh", "median_kwh"]
        data = [r[:10] for r in rows[head + 1:] if r and isinstance(r[4], str) and r[4].startswith("E01")]
        f = pd.DataFrame(data, columns=cols)
        if len(rows[head]) > 10 and rows[head][10]:
            f["nonconsuming_meters"] = [r[10] for r in rows[head + 1:] if r and isinstance(r[4], str) and r[4].startswith("E01")]
        f["fuel"], f["year"] = fuel, int(year)
        frames.append(f)
        print(fuel, year, len(f), "England LSOAs")
table = pd.concat(frames, ignore_index=True)
for c in ("meters", "total_kwh", "mean_kwh", "median_kwh", "nonconsuming_meters"):
    table[c] = pd.to_numeric(table[c], errors="coerce")
table.drop(columns=["ladnm", "msoanm", "lsoanm"]).to_csv(out, index=False)
print("written", out, len(table))
