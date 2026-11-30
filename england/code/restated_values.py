"""LaTeX macros for the restated baseline, the rating-price comparison and the metered gas check.

    python -I restated_values.py <england_property dir> <rating-price data dir (FPaR/england/data)> <restated release dir> <out .tex>

Sources: results/diagnostics.csv and results/neighbourhood-restated.parquet (property-level restatement run),
s0_multiregister.csv, the restated release (England tariff-region weights) and the rating-price release (the basis before
restatement), and metered/metered_results.json (DESNZ LSOA domestic gas, 2019 and 2021 gas years).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EP, RATING, REL, OUT = (Path(p) for p in sys.argv[1:5])
M = {}
pct = lambda v, d=1: f"{100 * v:.{d}f}"
num = lambda v: f"{int(round(v)):,}"

# ------------------------------------------------------------------ restatement factors
d = pd.read_csv(EP / "results/diagnostics.csv")
core = d.n.sum()
M["RestCore"] = num(core)
M["RestSapTwelveShare"] = pct(d.loc[d.table.eq("sap2012"), "n"].sum() / core)
M["RestSapTenShare"] = pct(d.loc[d.table.eq("sap102"), "n"].sum() / core)
d["group"] = d.carrier + "|" + np.where(d.tariff_class.eq("std"), "std", "offpeak")
g = d.groupby("group")[["n", "c0_sum", "c0_restated_sum"]].sum()
change = g.c0_restated_sum / g.c0_sum - 1
M["RestGasChange"] = pct(-(g.loc[["mains_gas|std", "mains_gas|offpeak"], "c0_restated_sum"].sum()
                          / g.loc[["mains_gas|std", "mains_gas|offpeak"], "c0_sum"].sum() - 1), 0)
M["RestStdElecChange"] = pct(change["electricity|std"], 0)
M["RestOffpeakElecChange"] = pct(change["electricity|offpeak"], 0)
M["RestOffpeakElecShare"] = pct(g.loc["electricity|offpeak", "n"] / core)
e = d[d.carrier.eq("electricity")].groupby("system")[["n", "c0_sum", "c0_restated_sum"]].sum()
M["RestStorageChange"] = pct(e.loc["storage", "c0_restated_sum"] / e.loc["storage", "c0_sum"] - 1, 0)
M["RestStorageHomes"] = f"{e.loc['storage', 'n'] / 1e6:.2f}"
M["RestHeatPumpChange"] = pct((e.loc[["ashp", "gshp"], "c0_restated_sum"].sum() / e.loc[["ashp", "gshp"], "c0_sum"].sum()) - 1, 0)
M["RestTotalChange"] = pct(d.c0_restated_sum.sum() / d.c0_sum.sum() - 1, 1)

# ------------------------------------------------------------------ prices used
sap = {"SapTwelveGas": 3.48, "SapTwelveElec": 13.19, "SapTwelveDay": 15.29, "SapTwelveNight": 5.50,
       "SapTenGas": 3.64, "SapTenElec": 16.49, "SapTenDay": 19.60, "SapTenNight": 9.40}
M.update({"Rest" + k: f"{v:.2f}" for k, v in sap.items()})
M["RestSapTwelveGasStanding"] = "120"
M["RestEsevenDayShare"] = "58"
multi = pd.read_csv(EP / "s0_multiregister.csv").set_index("ofgem_region")
w = pd.read_csv(REL / "extension/tariff-region-weights.csv").set_index("ofgem_region").weight
w = w / w.sum()
lam = multi.multi_unit_p_per_kwh_inc_vat / (.58 * 19.60 + .42 * 9.40)
M["RestSingleRate"] = f"{np.average(multi.single_unit_p_per_kwh_inc_vat.reindex(w.index), weights=w):.2f}"
M["RestMultiRate"] = f"{np.average(multi.multi_unit_p_per_kwh_inc_vat.reindex(w.index), weights=w):.2f}"
M["RestDayRate"] = f"{np.average((lam * 19.60).reindex(w.index), weights=w):.2f}"
M["RestNightRate"] = f"{np.average((lam * 9.40).reindex(w.index), weights=w):.2f}"
ref = pd.read_csv(REL / "extension/england-reference-tariff.csv").set_index(["scenario_id", "fuel"])
M["RestGasRate"] = f"{ref.loc[('S0', 'gas'), 'unit_rate_p_per_kwh_inc_vat']:.2f}"
M["RestGasStanding"] = num(3.65 * ref.loc[("S0", "gas"), "standing_p_per_day_inc_vat"])

# ------------------------------------------------------------------ the rating-price basis (before restatement)
f = pd.read_parquet(RATING / "primary/neighbourhood-aggregates.parquet")
x = pd.read_parquet(RATING / "extension/neighbourhood-extension.parquet")
n = f.core_properties.sum()
M["RatingReachSzero"] = pct(f.above10_S0.sum() / n)
M["RatingReachSthree"] = pct(f.above10_S3.sum() / n)
M["RatingReachSseven"] = pct(x.above10_S7.sum() / n)
a = f[f.assessable.fillna(False).astype(bool)]
M["RatingHiddenShare"] = pct(a.reference_hidden.fillna(False).sum() / a.reference_high.fillna(False).sum())
tab = pd.read_csv(RATING / "extension/regional-tabulations.csv")
t = tab[tab.table.eq("category__price_carrier")].groupby(["row", "column"]).value.sum().unstack()
for fuel, name in (("mains_gas", "Gas"), ("electricity", "Elec")):
    for s, sname in (("S0", "Szero"), ("S7", "Sseven")):
        M[f"Rating{name}Homes{sname}"] = pct(t.loc[fuel, "above10_" + s] / t.loc[fuel, "properties"])
r = pd.read_parquet(EP / "results/neighbourhood-restated.parquet")
for b, pre in (("primary", "RatingCheck"), ("restated", "RestCheck")):
    M[pre + "ReachSseven"] = pct(r[f"{b}__above10_S7"].sum() / r.core_properties.sum())

# ------------------------------------------------------------------ metered gas (level only)
m = json.loads((EP / "metered/metered_results.json").read_text())["A_level_gas"]
y19, y21 = m["2019"], m["2021"]
M["MeterNeighbourhoods"] = num(y19["neighbourhoods"])
M["MeterPearson"] = f"{y19['pearson_log']:.2f}"
M["MeterSpearman"] = f"{y19['spearman']:.2f}"
M["MeterWithinRho"] = f"{y19['within_authority_spearman']:.2f}"
M["MeterRatio"] = f"{y19['ratio_median']:.2f}"
M["MeterRatioTwentyOne"] = f"{y21['ratio_median']:.2f}"
band = y19["ratio_by_low_band_decile"]
M["MeterRatioEfficient"], M["MeterRatioInefficient"] = f"{band['1']:.2f}", f"{band['10']:.2f}"
inc = list(y19["ratio_by_income_decile"].values())
M["MeterRatioIncomeMin"], M["MeterRatioIncomeMax"] = f"{min(inc):.2f}", f"{max(inc):.2f}"
M["MeterModelled"] = num(round(y19["median_modelled_kwh"], -2))
M["MeterMetered"] = num(round(y19["median_metered_kwh"], -2))

# ------------------------------------------------------------------ Supplementary table: restatement by tariff and heating system
names = {"not_electric": "Gas-heated", "storage": "Storage heaters", "direct": "Direct electric", "boiler": "Electric boiler",
         "underfloor": "Electric underfloor", "ashp": "Air-source heat pump", "gshp": "Ground- or water-source heat pump"}
d["tariff"] = np.where(d.tariff_class.eq("std"), "Standard", "Off-peak")
rows = []
for (system, tariff), q in d.groupby(["system", "tariff"]):
    if q.n.sum() < 1000:
        continue
    k = q.n.sum()
    factor = q.k_g_sum.sum() / k if system == "not_electric" else q.k_e_sum.sum() / k
    rows.append((list(names).index(system), tariff != "Standard", [names[system], tariff, f"{k / 1000:,.0f}",
                 f"{100 * q.loc[q.table.eq('sap2012'), 'n'].sum() / k:.1f}", f"{factor:.2f}",
                 f"{q.c0_sum.sum() / k:,.0f}", f"{q.c0_restated_sum.sum() / k:,.0f}", f"{100 * (q.c0_restated_sum.sum() / q.c0_sum.sum() - 1):+.0f}"]))
rows = [r for *_, r in sorted(rows)]
body = " \\\\\n".join(" & ".join(r) for r in rows)
table = ("\\begin{table}[htbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
         "\\caption{Restatement of the baseline cost at 2021 tariffs, by heating system and electricity tariff.}\n\\label{tab:restatement}\n"
         "\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n"
         "Heating system & Tariff & \\shortstack{Homes\\\\(thousands)} & \\shortstack{SAP 2012\\\\table (\\%)} & \\shortstack{Unit-price\\\\factor} & "
         "\\shortstack{Rating\\\\cost (\\pounds)} & \\shortstack{Restated\\\\cost (\\pounds)} & \\shortstack{Change\\\\(\\%)} \\\\\n\\midrule\n"
         + body + " \\\\\n\\bottomrule\n\\end{tabular}\n\\medskip\n\\begin{minipage}{0.98\\linewidth}\\footnotesize\\textit{Notes:} "
         f"Core gas/electricity properties ({M['RestCore']}). The unit-price factor is the mean ratio of the S0 regional price to the "
         "rating method's table price, for gas in gas-heated homes and for electricity (weighted over heating, hot water and lighting) "
         "in electrically heated homes. Rating cost is the cost at the method's table prices including the standing charges it counts; "
         "restated cost is the S0 cost with S0 standing charges. Groups with fewer than 1,000 homes are not shown.\\end{minipage}\n\\end{table}\n")
(OUT.parent.parent / "si/generated_v1/table_restatement.tex").write_text(table, encoding="utf-8")

lines = ["% Generated by england_property/restated_values.py (property-level restatement, rating-price basis, DESNZ metered gas)."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
