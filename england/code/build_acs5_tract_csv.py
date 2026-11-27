# -*- coding: utf-8 -*-
"""Combine the ACS 2020-2024 5-year table-based Summary File tables into one tract CSV.

Run with -I, with this script kept outside the raw folder:
    python -I build_acs5_tract_csv.py <raw_dir> <out_csv>

Inputs (raw, unmodified downloads from www2.census.gov, read as data only):
    acsdt5y2024-b25040.dat, -b19080.dat, -b19013.dat, -b25024.dat, -b25003.dat
Each is pipe-delimited with a GEO_ID column and <TABLE>_E### (estimate) and
<TABLE>_M### (margin of error) columns.

Output: one row per census tract (summary level 140) in the 50 states and DC.
Columns: state, county, tract, GEOID, then the estimates renamed to the Census
API naming (B25040_E004 -> B25040_004E). Values are copied as published; no
recoding of jam values or blanks, and no analysis.
"""
import io
import sys

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

raw_dir = sys.argv[1]
out_csv = sys.argv[2]

WANTED = [
    ("b25040", ["B25040_%03dE" % i for i in range(1, 11)]),
    ("b19080", ["B19080_001E", "B19080_002E"]),
    ("b19013", ["B19013_001E"]),
    ("b25024", ["B25024_%03dE" % i for i in range(1, 12)]),
    ("b25003", ["B25003_%03dE" % i for i in range(1, 4)]),
]
TRACT_PREFIX = "1400000US"
EXCLUDE_STATES = {"72"}  # Puerto Rico


def api_to_sf(name):
    # B25040_004E -> B25040_E004
    table, rest = name.split("_")
    return "%s_E%s" % (table, rest[:3])


merged = None
for stem, api_names in WANTED:
    path = "%s/acsdt5y2024-%s.dat" % (raw_dir, stem)
    df = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False, na_filter=False)
    n_all = len(df)
    df = df[df["GEO_ID"].str.startswith(TRACT_PREFIX)].copy()
    n_tract_all = len(df)
    df["GEOID"] = df["GEO_ID"].str[len(TRACT_PREFIX):]
    bad_len = int((df["GEOID"].str.len() != 11).sum())
    df = df[~df["GEOID"].str[:2].isin(EXCLUDE_STATES)]
    cols = {api_to_sf(n): n for n in api_names}
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise SystemExit("missing columns in %s: %s" % (path, missing_cols))
    df = df[["GEOID"] + list(cols)].rename(columns=cols)
    dup = int(df["GEOID"].duplicated().sum())
    print("%s: rows in file %d; tract rows (incl. PR) %d; tract rows kept %d; GEOID length != 11: %d; duplicate GEOID: %d"
          % (stem, n_all, n_tract_all, len(df), bad_len, dup))
    if merged is None:
        merged = df
    else:
        before = len(merged)
        merged = merged.merge(df, on="GEOID", how="outer", validate="one_to_one", indicator=True)
        only = merged["_merge"].value_counts().to_dict()
        print("   merge: both=%d left_only=%d right_only=%d (rows before %d, after %d)"
              % (only.get("both", 0), only.get("left_only", 0), only.get("right_only", 0), before, len(merged)))
        merged = merged.drop(columns="_merge")

merged["state"] = merged["GEOID"].str[:2]
merged["county"] = merged["GEOID"].str[2:5]
merged["tract"] = merged["GEOID"].str[5:]
var_cols = [n for _, names in WANTED for n in names]
merged = merged[["state", "county", "tract", "GEOID"] + var_cols].sort_values("GEOID")
merged.to_csv(out_csv, index=False, encoding="utf-8", lineterminator="\n")

print("")
print("rows (tracts): %d" % len(merged))
print("states (incl. DC): %d -> %s" % (merged["state"].nunique(), ",".join(sorted(merged["state"].unique()))))
print("counties (state+county): %d" % (merged["state"] + merged["county"]).nunique())
print("")
print("value coding per variable (tract rows kept): blank strings, negative values, non-integer strings")
for c in var_cols:
    s = merged[c]
    blank = int((s == "").sum())
    num = pd.to_numeric(s, errors="coerce")
    nonnum = int((num.isna() & (s != "")).sum())
    neg = s[num < 0].value_counts().to_dict()
    print("%s: blank=%d non_numeric=%d negative=%s min_nonneg=%s max=%s"
          % (c, blank, nonnum, neg, num[num >= 0].min(), num.max()))
