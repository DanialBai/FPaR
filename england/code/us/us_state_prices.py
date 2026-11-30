# -*- coding: utf-8 -*-
"""State residential electricity and gas prices (EIA) and each state's price move since 2021.

Usage: python us_state_prices.py SRC_DIR OUT_CSV
Electricity: EIA-861M sales and revenue, residential revenue / sales by state and month (sales_revenue.xlsx).
Gas: EIA natural gas residential price by state, monthly, dollars per thousand cubic feet (NG_PRI_SUM_A_EPG0_PRS_DMCF_M.xls).
A period price is revenue over sales for electricity and the mean of the published monthly prices for gas.
rho = (electricity price / its 2021 value) / (gas price / its 2021 value).
"""
import sys
import numpy as np
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
FIPS = {"AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08", "CT": "09", "DE": "10", "DC": "11", "FL": "12", "GA": "13", "HI": "15",
        "ID": "16", "IL": "17", "IN": "18", "IA": "19", "KS": "20", "KY": "21", "LA": "22", "ME": "23", "MD": "24", "MA": "25", "MI": "26", "MN": "27",
        "MS": "28", "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33", "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38", "OH": "39",
        "OK": "40", "OR": "41", "PA": "42", "RI": "44", "SC": "45", "SD": "46", "TN": "47", "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53",
        "WV": "54", "WI": "55", "WY": "56"}
NAMES = {"Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
         "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
         "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
         "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ",
         "New Mexico": "NM", "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
         "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
         "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY"}

e = pd.read_excel(SRC + "/sales_revenue.xlsx", sheet_name="Monthly-States", header=2)
e = e[e.State.isin(FIPS)].rename(columns={"Thousand Dollars": "revenue", "Megawatthours": "sales"})
e["Year"], e["Month"] = e.Year.astype(int), e.Month.astype(int)
print("electricity months:", e.Year.min(), "to", int(e.Year.max()), int(e[e.Year.eq(e.Year.max())].Month.max()))

g = pd.read_excel(SRC + "/NG_PRI_SUM_A_EPG0_PRS_DMCF_M.xls", sheet_name="Data 1", header=2)
g["Date"] = pd.to_datetime(g["Date"])
cols = {}
for c in g.columns[1:]:
    name = c.replace(" Price of Natural Gas Delivered to Residential Consumers (Dollars per Thousand Cubic Feet)", "").replace("Residential Price", "").strip()
    name = name.replace("Natural Gas", "").strip()
    if name in NAMES:
        cols[c] = NAMES[name]
g = g[["Date"] + list(cols)].rename(columns=cols).melt("Date", var_name="State", value_name="gas").dropna()
g["Year"], g["Month"] = g.Date.dt.year, g.Date.dt.month
print("gas states:", g.State.nunique(), "months to", g.Date.max().date())


def period(year_from, month_from, year_to, month_to):
    key = lambda d: d.Year * 12 + d.Month
    lo, hi = year_from * 12 + month_from, year_to * 12 + month_to
    ee = e[(key(e) >= lo) & (key(e) <= hi)].groupby("State").agg(revenue=("revenue", "sum"), sales=("sales", "sum"), months=("Month", "size"))
    gg = g[(key(g) >= lo) & (key(g) <= hi)].groupby("State").agg(gas=("gas", "mean"), gas_months=("gas", "size"))
    return pd.DataFrame({"electricity": ee.revenue / ee.sales * 100, "gas": gg.gas, "months_e": ee.months, "months_g": gg.gas_months})


last_y, last_m = int(g.Date.max().year), int(g.Date.max().month)
last_e = e[e.Year.eq(e.Year.max())].Month.max()
end_y, end_m = min((last_y, last_m), (int(e.Year.max()), int(last_e)))
start_y, start_m = (end_y - 1, end_m + 1) if end_m < 12 else (end_y, 1)
P = {"2021": period(2021, 1, 2021, 12), "2022": period(2022, 1, 2022, 12), "2023": period(2023, 1, 2023, 12), "2024": period(2024, 1, 2024, 12),
     "2025": period(2025, 1, 2025, 12), "latest12": period(start_y, start_m, end_y, end_m)}
print("latest 12 months:", (start_y, start_m), "to", (end_y, end_m))
out = pd.DataFrame({"state": list(FIPS), "state_fips": list(FIPS.values())}).set_index("state")
for k, p in P.items():
    out[f"electricity_{k}"], out[f"gas_{k}"] = p.electricity, p.gas
    if k != "2021":
        ok = (p.months_e >= 12) & (p.months_g >= 10)
        out[f"rho_{k}"] = ((p.electricity / P["2021"].electricity) / (p.gas / P["2021"].gas)).where(ok)
out.reset_index().to_csv(OUT, index=False)
pd.set_option("display.width", 220)
print(out.filter(like="rho_").describe().round(3).to_string())
print(out.loc[["MD", "CA", "TX", "NY", "FL", "IL", "WA", "MA"], ["electricity_2021", "gas_2021", "electricity_latest12", "gas_latest12", "rho_2022", "rho_latest12"]].round(3).to_string())
