# -*- coding: utf-8 -*-
"""Housing systems outside England for Fig. 7b: United States counties and French departements.

    python -I scripts/england_fuel_risk/other_systems.py

Public small-area statistics give, for every census tract (American Community Survey 2020-2024) and every IRIS or
undivided commune (French census 2023), the share of homes whose main heating fuel is electricity. Each unit is given an
English neighbourhood with a similar electric-heating share, from which it takes the baseline burden relative to its
authority and the observed response to each stress. Local ranks are then recomputed inside each county or departement.
Only the distribution of heating mixes across neighbourhoods comes from the other country; burdens, prices and
responses are English, so the results are conditional expectations.

The source tables are stored under data/external/recurrence_systems (provenance in its SOURCES.md) and are read as data.
The script writes two tables to outputs/england_20260630_derived, which the figure and value scripts read:
    other-system-units.csv   one row per tract, IRIS or commune
    other-systems.csv        one row per county or departement
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import national_analysis as na  # noqa: E402

SOURCES = na.REPO / "data/external/recurrence_systems"
US_TRACTS = SOURCES / "us_acs/acs5_tract_heating_income.csv"
FR_HOUSING = SOURCES / "fr_insee/raw/rp2023_logement_iris/DS_RP_LOGEMENT_PRINC_IRIS_2023_CSV_FR/DS_RP_LOGEMENT_PRINC_IRIS_2023_data.csv"
FR_INCOME = SOURCES / "fr_insee/raw/filosofi2021_iris/BASE_TD_FILO_IRIS_2021_DISP_CSV/BASE_TD_FILO_IRIS_2021_DISP.csv"
UNIT_MINIMUM = 100          # homes needed for a tract, IRIS or commune to enter
MATCH_WINDOW = 150          # English neighbourhoods on each side, in order of electric-heating share
DRAWS = 50
COUNTRIES = {"united_states": "United States", "france": "France"}
# Heating-mix groups in which the systems are summarised (share of homes with electric main heating).
MIX_EDGES = {"united_states": [0, .10, .20, .34, .50, .65, .80, 1.0001], "france": [0, .25, .35, .45, .55, 1.0001]}


def united_states_units() -> pd.DataFrame:
    """Census tracts: occupied housing units by house heating fuel (B25040), units in structure (B25024), lowest-quintile income (B19080)."""
    t = pd.read_csv(US_TRACTS, dtype={"state": str, "county": str, "tract": str, "GEOID": str}).replace(-666666666, np.nan)
    homes = t.B25040_001E
    structure = t.B25024_001E.where(t.B25024_001E.gt(0))
    out = pd.DataFrame({"country": "united_states", "system": t.state + t.county, "unit": t.GEOID, "homes": homes,
                        "electric": t.B25040_004E / homes, "gas": t.B25040_002E / homes,
                        # Homes in buildings with two or more units, as a share of all housing units.
                        "multi_unit": t[[f"B25024_{i:03d}E" for i in range(4, 10)]].sum(axis=1) / structure,
                        "mobile_home": t.B25024_010E / structure,
                        "low_income": t.B19080_001E.where(t.B19080_001E.gt(0))})
    return out[out.homes.ge(UNIT_MINIMUM) & out.electric.notna()]


def france_units() -> pd.DataFrame:
    """IRIS and undivided communes of metropolitan France: main residences by main heating fuel and dwelling type, census 2023."""
    dims = ["L_STAY", "TDW", "NRG_SRC", "CARS", "CARPARK", "NOR", "TSH", "BUILD_END", "UFS"]
    keep = {"NRG_SRC": {"ELC": "electric_n", "TOWN_GAS": "gas_n"}, "TDW": {"2": "flat_n"}}
    parts = []
    for chunk in pd.read_csv(FR_HOUSING, sep=";", dtype=str, chunksize=500000,
                             usecols=["GEO", "GEO_OBJECT", "OCS", "RP_MEASURE", "TIME_PERIOD", "OBS_VALUE", *dims]):
        chunk = chunk[chunk.RP_MEASURE.eq("DWELLINGS") & chunk.OCS.eq("DW_MAIN") & chunk.TIME_PERIOD.eq("2023")]
        varied = (chunk[dims] != "_T").sum(axis=1)
        parts.append(chunk[varied.eq(0)].assign(series="homes")[["GEO", "series", "OBS_VALUE"]])
        one = chunk[varied.eq(1)]
        for dim, codes in keep.items():
            sub = one[one[dim].isin(codes)]
            parts.append(sub.assign(series=sub[dim].map(codes))[["GEO", "series", "OBS_VALUE"]])
    long = pd.concat(parts)
    long["OBS_VALUE"] = pd.to_numeric(long.OBS_VALUE, errors="coerce")
    t = long.pivot_table(index="GEO", columns="series", values="OBS_VALUE", aggfunc="sum").reset_index()
    t = t[~t.GEO.str.startswith("97") & t.electric_n.notna()]          # the fuel series covers metropolitan France
    income = pd.read_csv(FR_INCOME, sep=";", dtype=str)
    income["low_income"] = pd.to_numeric(income.DISP_D121.str.replace(",", "."), errors="coerce")   # first decile, disposable income per consumption unit
    t = t.merge(income[["IRIS", "low_income"]].rename(columns={"IRIS": "GEO"}), on="GEO", how="left")
    out = pd.DataFrame({"country": "france", "system": t.GEO.str[:2], "unit": t.GEO, "homes": t.homes,
                        "electric": t.electric_n / t.homes, "gas": t.gas_n / t.homes,     # gas includes district heat in the published category
                        "multi_unit": t.flat_n / t.homes, "mobile_home": np.nan, "low_income": t.low_income.where(t.low_income.gt(0))})
    return out[out.homes.ge(UNIT_MINIMUM) & out.electric.notna()]


def english_pool() -> pd.DataFrame:
    """Assessable English neighbourhoods in order of electric-heating share, with relative baseline burden and stress responses."""
    frame = na.neighbourhoods()
    a = frame[frame.assessable]
    log_base = np.log(a.p90_S0)
    pool = pd.DataFrame({"electric": a.electric_heating_share, "relative_log_burden": log_base - log_base.groupby(a.ladcd).transform("mean")})
    for key, state in na.REORDER_STATES.items():
        pool["response_" + key] = a["p90_" + state] / a.p90_S0
    return pool.sort_values("electric", kind="stable").reset_index(drop=True)


def correlation(x: pd.Series, y: pd.Series) -> float:
    ok = x.notna() & y.notna()
    if ok.sum() < na.SYSTEM_MINIMUM or x[ok].std() == 0 or y[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def systems(units: pd.DataFrame, pool: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Reordering in every county or departement when each unit takes an English neighbourhood with a similar heating mix."""
    rng = np.random.default_rng(seed)
    shares = pool.electric.to_numpy()
    relative = pool.relative_log_burden.to_numpy()
    response = {key: pool["response_" + key].to_numpy() for key in na.REORDER_STATES}
    rows = []
    for (country, system), g in units.groupby(["country", "system"]):
        if len(g) < na.SYSTEM_MINIMUM:
            continue
        share = float(np.average(g.electric, weights=g.homes))
        between = float(g.electric.std(ddof=1))
        row = {"country": country, "system": system, "units": len(g), "homes": float(g.homes.sum()), "electric_heating_share": share,
               "gas_share": float(np.average(g.gas, weights=g.homes)), "share_sd_between_units": between,
               "concentration": between ** 2 / (share * (1 - share)),
               "correlation_electric_multi_unit": correlation(g.electric, g.multi_unit),
               "correlation_electric_low_income": correlation(g.electric, np.log(g.low_income))}
        centre = np.clip(np.searchsorted(shares, g.electric.to_numpy()), MATCH_WINDOW, len(pool) - MATCH_WINDOW - 1)
        picks = centre + rng.integers(-MATCH_WINDOW, MATCH_WINDOW + 1, size=(DRAWS, len(g)))
        base = np.exp(relative[picks])
        for key in na.REORDER_STATES:
            stressed = base * response[key][picks]
            row["replaced_" + key] = float(np.mean([na.quarter_replaced(b, s) for b, s in zip(base, stressed)]))
        rows.append(row)
    return pd.DataFrame(rows)


def groups(table: pd.DataFrame, country: str) -> pd.DataFrame:
    """Systems of one country grouped by heating mix: mean and interquartile range of the replaced share under each stress."""
    use = table[table.country.eq(country)]
    grouped = use.groupby(pd.cut(use.electric_heating_share, MIX_EDGES[country], right=False), observed=True)
    out = grouped.agg(systems=("system", "size"), share=("electric_heating_share", "mean"))
    for key in na.REORDER_STATES:
        column = grouped["replaced_" + key]
        out[key], out[key + "_low"], out[key + "_high"] = column.mean(), column.quantile(.25), column.quantile(.75)
    out["low"], out["high"] = [i.left for i in out.index], [min(i.right, 1.0) for i in out.index]
    return out.reset_index(drop=True)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two derived tables; run this script once to create them from the source files."""
    return pd.read_csv(na.DERIVED / "other-systems.csv", dtype={"system": str}), pd.read_csv(na.DERIVED / "other-system-units.csv", dtype={"system": str, "unit": str})


if __name__ == "__main__":
    if na.PUBLIC_DATA:
        sys.exit("Set FUEL_RISK_ANALYSIS_ROOT to the prepared England analysis tree to recompute the census matches.")
    units = pd.concat([united_states_units(), france_units()], ignore_index=True)
    table = systems(units, english_pool(), na.SEED)
    kept = units.merge(table[["country", "system"]], on=["country", "system"])
    na.DERIVED.mkdir(parents=True, exist_ok=True)
    kept.to_csv(na.DERIVED / "other-system-units.csv", index=False, float_format="%.6g")
    table.to_csv(na.DERIVED / "other-systems.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    for country in COUNTRIES:
        all_units, used, t = units[units.country.eq(country)], kept[kept.country.eq(country)], table[table.country.eq(country)]
        print(COUNTRIES[country], "| units with at least", UNIT_MINIMUM, "homes:", len(all_units), "| in systems of at least", na.SYSTEM_MINIMUM, "units:", len(used),
              "| systems:", len(t), "| share of homes:", round(used.homes.sum() / all_units.homes.sum(), 3),
              "| electric share, all units:", round(np.average(all_units.electric, weights=all_units.homes), 4))
        print(t[["electric_heating_share", "gas_share", "concentration", "correlation_electric_multi_unit", "correlation_electric_low_income",
                 "replaced_electricity", "replaced_gas", "replaced_current"]].describe(percentiles=[.05, .5, .95]).T[["count", "min", "5%", "50%", "95%", "max"]])
        print(groups(table, country).round(3))
