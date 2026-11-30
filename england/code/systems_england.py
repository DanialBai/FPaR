"""England authorities as housing systems, on the measures used for France and the United States.

Usage:  python systems_england.py /path/to/FPaR/england/data out

Writes out/england_systems.csv: one row per authority with at least 20 assessable neighbourhoods, for two cost bases:
'heating' (the primary analysis: heating, hot water and lighting) and 'with_appliances' (2,500 kWh of electricity a year
added to every home, the appliance check of v1_analysis.py). Columns follow france_systems.csv and us_counties.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
f = pd.read_parquet(DATA / "primary/neighbourhood-aggregates.parquet")
x = pd.read_parquet(DATA / "extension/neighbourhood-extension.parquet")
f = f.merge(x[[c for c in x.columns if c not in f.columns or c == "lsoa21cd"]], on="lsoa21cd", validate="one_to_one")
A = f[f.assessable.fillna(False).astype(bool)].copy()
t = pd.read_csv(DATA / "extension/england-reference-tariff.csv").pivot(index="scenario_id", columns="fuel", values="unit_rate_p_per_kwh_inc_vat")
APPLIANCE = 2500.0 * float(t.loc["S0", "electricity"]) / 100
RATIO = t / t.loc["S0"]
RHO = np.unique(np.round(np.concatenate([np.geomspace(.25, 4, 41), [1 / 3, .5, 1.0, 2.0, 3.0]]), 5))


def top(v):
    k = int(np.ceil(len(v) / 4))
    return set(np.argsort(-v, kind="stable")[:k])


def replaced(b, s):
    a, c = top(b), top(s)
    return 1 - len(a & c) / len(a)


def rule(b, s):
    r = min(max(float(np.corrcoef(np.log(b), np.log(s))[0, 1]), -.999999), .999999)
    z = norm.ppf(.75)
    return float(1 - multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([-z, -z]) / .25)


rows, curves = [], {"heating": [], "with_appliances": []}
for lad, g in A.groupby("ladcd"):
    if len(g) < 20:
        continue
    for basis, extra in (("heating", 0.0), ("with_appliances", APPLIANCE)):
        G = g.burden_gas_s0.to_numpy(float)
        E = g.burden_electricity_s0.to_numpy(float) + extra / g.income_p10.to_numpy(float)
        F = g.burden_fixed_s0.fillna(0).to_numpy(float) if "burden_fixed_s0" in g else np.zeros(len(g))  # standing charges (restated basis)
        B = G + E + F
        rows.append({"authority": lad, "name": g.ladnm.iloc[0], "basis": basis, "neighbourhoods": len(g), "homes": float(g.core_properties.sum()),
                     "electric_heating_share": float(np.average(g.electric_heating_share, weights=g.core_properties)),
                     "electricity_cost_share_median": float(np.median(E / B)), "electricity_cost_share_spread": float(np.std(E / B, ddof=1)),
                     "baseline_spread": float(np.log(B).std(ddof=1)),
                     "gas_x3": replaced(B, 3 * G + E + F), "electricity_x3": replaced(B, G + 3 * E + F),
                     # from the unit rates of the unmitigated cap of late 2022 (S3) to those of the January-March 2027 cap (S7)
                     "late_2022_to_2027_cap": replaced(RATIO.loc["S3", "gas"] * G + RATIO.loc["S3", "electricity"] * E + F,
                                                       RATIO.loc["S7", "gas"] * G + RATIO.loc["S7", "electricity"] * E + F),
                     "rule_gas_x3": rule(B, 3 * G + E + F), "rule_electricity_x3": rule(B, G + 3 * E + F)})
        curves[basis].append([replaced(B, max(1, 1 / r) * G + max(1, r) * E + F) for r in RHO])
s = pd.DataFrame(rows)
s.to_csv(OUT / "england_systems.csv", index=False)
c = pd.DataFrame({"rho": RHO})
for basis, v in curves.items():
    v = np.array(v)
    c[basis + "_mean"], c[basis + "_q25"], c[basis + "_q75"] = v.mean(axis=0), np.percentile(v, 25, axis=0), np.percentile(v, 75, axis=0)
c.to_csv(OUT / "england_turnover_curve.csv", index=False)
print(s.groupby("basis")[["electric_heating_share", "electricity_cost_share_median", "gas_x3", "electricity_x3", "rule_gas_x3", "rule_electricity_x3"]].mean().round(3).to_string())
print(s.groupby("basis").electricity_cost_share_median.describe().round(3).to_string())
