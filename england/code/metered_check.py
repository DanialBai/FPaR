"""Exploratory check of the exposure measure against metered domestic consumption (DESNZ LSOA statistics).

    python metered_check.py <FPaR/england/data> <restated results dir> <desnz_lsoa_2015_2024.csv> <out dir>

A. Level: modelled annual gas per gas-metered core home (rating-method energy, gas part) against DESNZ mean domestic gas
   per meter (weather-corrected), and the ratio by income and efficiency.
B. Crisis response: change in log mean gas per meter between gas years (2019 = mid-May 2019 to mid-May 2020; 2021 = mid-May
   2021 to mid-May 2022; 2022 = mid-May 2022 to mid-May 2023; 2023 = mid-May 2023 to mid-May 2024) against exposure, within
   authorities, and for the hidden, visible and comparison groups.
C. Electricity in mainly electrically heated neighbourhoods (not weather-corrected).
Neighbourhood level only; no household is observed.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

DATA, RES, DESNZ, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)

f = pd.read_parquet(DATA / "primary/neighbourhood-aggregates.parquet")
x = pd.read_parquet(DATA / "extension/neighbourhood-extension.parquet")
f = f.merge(x[[c for c in x.columns if c not in f.columns or c == "lsoa21cd"]], on="lsoa21cd", validate="one_to_one")
o = pd.read_csv(DATA / "derived/official-rule-neighbourhoods.csv")
f = f.merge(o[["lsoa21cd", "region", "official_high", "rule_high", "rule_low_band_share"]], on="lsoa21cd", validate="one_to_one")
r = pd.read_parquet(RES / "neighbourhood-restated.parquet").drop(columns=["ladcd"])
f = f.merge(r, on="lsoa21cd", how="left", validate="one_to_one", suffixes=("", "_r"))
d = pd.read_csv(DESNZ)
for fuel in ("gas", "electricity"):
    w = d[d.fuel.eq(fuel)].pivot(index="lsoa21cd", columns="year", values=["meters", "mean_kwh", "median_kwh"])
    w.columns = [f"{fuel}_{a}_{y}" for a, y in w.columns]
    f = f.merge(w, left_on="lsoa21cd", right_index=True, how="left", validate="one_to_one")
for c in ("reference_high", "reference_hidden", "official_high", "assessable"):
    f[c] = f[c].fillna(False).astype(bool)

A = f[f.assessable].copy()
A["low_band_share"] = A.rule_low_band_share  # share of coverage homes rated D-G
A["model_gas_per_home"] = A.model_kwh_gas_sum / A.model_gas_meters
A["model_elec_per_home"] = A.model_kwh_electricity_sum / A.core_properties


def within(values, frame):
    """Rank within authority, scaled to (0, 1]."""
    return pd.Series(values, index=frame.index).groupby(frame.ladcd).rank(pct=True)


def demean(values, frame):
    s = pd.Series(values, index=frame.index)
    return s - s.groupby(frame.ladcd).transform("mean")


R = {}
# ---------------------------------------------------------------- A. level agreement (gas)
ok = A.model_gas_meters.ge(50) & A.gas_meters_2019.ge(50) & A.gas_mean_kwh_2019.gt(0) & A.model_gas_per_home.gt(0)
L = A[ok].copy()
L["income_decile"] = pd.qcut(L.income_p10, 10, labels=False) + 1
L["band_decile"] = pd.qcut(L.low_band_share.rank(method="first"), 10, labels=False) + 1
level = {}
for y in (2019, 2021):
    ratio = L[f"gas_mean_kwh_{y}"] / L.model_gas_per_home
    level[y] = {"neighbourhoods": int(len(L)), "pearson_log": float(pearsonr(np.log(L[f"gas_mean_kwh_{y}"]), np.log(L.model_gas_per_home))[0]),
                "spearman": float(spearmanr(L[f"gas_mean_kwh_{y}"], L.model_gas_per_home).statistic),
                "median_metered_kwh": float(L[f"gas_mean_kwh_{y}"].median()), "median_modelled_kwh": float(L.model_gas_per_home.median()),
                "ratio_median": float(ratio.median()),
                "ratio_by_income_decile": ratio.groupby(L.income_decile).median().round(3).to_dict(),
                "ratio_by_low_band_decile": ratio.groupby(L.band_decile).median().round(3).to_dict(),
                "within_authority_spearman": float(spearmanr(demean(np.log(L[f"gas_mean_kwh_{y}"]), L), demean(np.log(L.model_gas_per_home), L)).statistic)}
R["A_level_gas"] = level

# ---------------------------------------------------------------- B. crisis response (gas)
groups = np.select([A.reference_hidden, A.reference_high & A.official_high, A.official_high & ~A.reference_high],
                   ["hidden", "visible", "mirror"], default="comparison")
A["group"] = groups
resp = {}
pairs = [(2019, 2022), (2019, 2023), (2021, 2023), (2021, 2022)]
use = A.gas_meters_2019.ge(50) & A.gas_meters_2021.ge(50) & A.gas_mean_kwh_2019.gt(0) & A.gas_mean_kwh_2021.gt(0)
B = A[use].copy()
for b in ("primary", "restated"):
    B[f"x_{b}"] = within(B[f"{b}__fpar90"], B)  # within-authority rank of crisis exposure
B["x_official"] = within(B.official_fuel_poverty_rate, B)
B["x_income"] = within(B.income_p10, B)
for a0, a1 in pairs:
    dlt = np.log(B[f"gas_mean_kwh_{a1}"]) - np.log(B[f"gas_mean_kwh_{a0}"])
    key = f"{a0}->{a1}"
    dd = demean(dlt, B)
    out = {"mean_change_pct": float(100 * (np.exp(dlt.mean()) - 1)),
           "group_change_pct_within_authority": {g: float(100 * dd[B.group.eq(g)].mean()) for g in ("hidden", "visible", "mirror", "comparison")},
           "group_n": B.group.value_counts().to_dict()}
    for b in ("primary", "restated"):
        dec = pd.qcut(B[f"x_{b}"], 10, labels=False) + 1
        out[f"by_exposure_decile_{b}"] = (100 * dd.groupby(dec).mean()).round(2).to_dict()
        out[f"spearman_within_{b}"] = float(spearmanr(dd, demean(B[f"x_{b}"], B)).statistic)
    dec = pd.qcut(B.x_official, 10, labels=False) + 1
    out["by_official_rate_decile"] = (100 * dd.groupby(dec).mean()).round(2).to_dict()
    out["spearman_within_official"] = float(spearmanr(dd, demean(B.x_official, B)).statistic)
    dec = pd.qcut(B.x_income, 10, labels=False) + 1
    out["by_lower_end_income_decile"] = (100 * dd.groupby(dec).mean()).round(2).to_dict()
    # Within-authority regression of the change on exposure, official rate and baseline use (all within-authority ranks)
    X = np.column_stack([demean(B[c], B) for c in ("x_restated", "x_official")] +
                        [demean(np.log(B[f"gas_mean_kwh_{a0}"]), B), demean(B.electric_heating_share.fillna(0), B),
                         demean(B.flat_share.fillna(0), B)])
    beta, *_ = np.linalg.lstsq(X, dd.to_numpy(), rcond=None)
    out["regression_within_authority"] = dict(zip(["exposure_rank_restated", "official_rate_rank", "log_baseline_use",
                                                   "electric_heating_share", "flat_share"], np.round(beta * 100, 3)))
    resp[key] = out
R["B_response_gas"] = resp

# ---------------------------------------------------------------- C. electricity in mainly electrically heated neighbourhoods
C = A[A.electric_heating_share.ge(.5) & A.electricity_meters_2019.ge(50)].copy()
elec = {"neighbourhoods": int(len(C))}
if len(C) > 50:
    dlt = np.log(C.electricity_mean_kwh_2022) - np.log(C.electricity_mean_kwh_2019)
    elec["mean_change_2019_2022_pct"] = float(100 * (np.exp(dlt.mean()) - 1))
    elec["spearman_change_vs_restated_exposure"] = float(spearmanr(dlt, C.restated__fpar90).statistic)
    elec["level_spearman_2019"] = float(spearmanr(C.electricity_mean_kwh_2019, C.model_kwh_electricity_electric_sum / C.model_electric_homes).statistic)
    elec["ratio_median_2019"] = float((C.electricity_mean_kwh_2019 / (C.model_kwh_electricity_electric_sum / C.model_electric_homes)).median())
R["C_electricity"] = elec
(OUT / "metered_results.json").write_text(json.dumps(R, indent=1, default=float))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
a = ax[0]
a.hexbin(L.model_gas_per_home / 1000, L.gas_mean_kwh_2019 / 1000, gridsize=60, bins="log", cmap="Greys", mincnt=1,
         extent=(0, 40, 0, 25))
a.plot([0, 25], [0, 25], color="k", lw=.6)
a.set_xlabel("Modelled gas per gas-metered home (MWh)")
a.set_ylabel("Metered mean gas per meter, 2019 (MWh)")
a.set_title("a  Level (neighbourhoods)", loc="left", fontsize=10)
a = ax[1]
key = "2019->2022"
for b, style in (("primary", "o-"), ("restated", "s-")):
    v = resp[key][f"by_exposure_decile_{b}"]
    a.plot(list(v.keys()), list(v.values()), style, ms=4, label=f"exposure ({b})")
v = resp[key]["by_official_rate_decile"]
a.plot(list(v.keys()), list(v.values()), "^--", ms=4, color="grey", label="official rate")
a.axhline(0, color="k", lw=.5)
a.set_xlabel("Within-authority decile")
a.set_ylabel("Change in gas per meter vs authority mean (pp)")
a.set_title("b  Gas, 2019 to 2022 gas year", loc="left", fontsize=10)
a.legend(fontsize=7, frameon=False)
a = ax[2]
names = ["hidden", "visible", "mirror", "comparison"]
for i, k in enumerate(pairs):
    v = resp[f"{k[0]}->{k[1]}"]["group_change_pct_within_authority"]
    a.bar(np.arange(4) + i * .2 - .3, [v[n] for n in names], width=.2, label=f"{k[0]} to {k[1]}")
a.set_xticks(range(4), names)
a.axhline(0, color="k", lw=.5)
a.set_ylabel("Change vs authority mean (pp)")
a.set_title("c  By group (crisis exposure vs official map)", loc="left", fontsize=10)
a.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "metered_check.png", dpi=170)
print(json.dumps(R, indent=1, default=float))
