"""Detail of the heat-pump conversion: who gains and loses, the order of conversion, performance and break-even.

    python -I electrification_detail_analysis.py <detailed cluster results> <restated release> <output folder>

Reads the files added by electrify_detail.py (run of 3 December 2026) and writes detail_results.json and CSV tables.
The random-order results of the first run are analysed by electrification_analysis.py, which reads the same folder.
Lists follow cases_analysis.py: an authority's list is its most exposed quarter of neighbourhoods (ceil(n/4),
authorities with at least 20 assessable neighbourhoods). The share replaced is measured since 2021, as in Fig. 1a: the
share of a stock's list under a price state that is not on the same stock's list at 2021 prices, averaged across
authorities. For a converted stock the 2021 list is that of the converted stock.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P, D, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
R = {}
man = json.loads((P / "manifest.json").read_text())
core = man["core"]
STATES = ["S0", "S6b", "S6d", "S7", "S3", "S4", "gas_3x", "electricity_3x", "gas_S0_electricity_S7", "common_3x"]
R["graded_spf"] = man["graded_spf"]
R["income_cuts"] = man["income_cuts"]

# ---------------------------------------------------------------- A. effect of converting each gas-heated house
eff = pd.read_csv(P / "conversion-effects-detail.csv", dtype={"spf": str, "value": str})
eff = eff[eff.state.isin(STATES)].copy()
eff["base_reach"] = 100 * eff.base_above10 / eff.homes
eff["conv_reach"] = 100 * eff.conv_above10 / eff.homes
eff["base_prob"] = 100 * eff.base_mass / eff.homes
eff["conv_prob"] = 100 * eff.conv_mass / eff.homes
eff["base_cost"] = eff.base_cost_sum / eff.homes
eff["conv_cost"] = eff.conv_cost_sum / eff.homes
eff["base_burden"] = 100 * eff.base_burden_sum / eff.homes
eff["conv_burden"] = 100 * eff.conv_burden_sum / eff.homes
eff["cheaper_pct"] = 100 * eff.cheaper / eff.homes
eff["up_pct"] = 100 * eff.crossing_up / eff.homes
eff["down_pct"] = 100 * eff.crossing_down / eff.homes
keep = ["homes", "base_reach", "conv_reach", "base_prob", "conv_prob", "base_cost", "conv_cost", "base_burden", "conv_burden",
        "cheaper_pct", "up_pct", "down_pct"]
eff[["spf", "dimension", "value", "state"] + keep].to_csv(OUT / "detail_effects.csv", index=False)
R["effect"] = {}
for (spf, dim), g in eff.groupby(["spf", "dimension"]):
    R["effect"].setdefault(spf, {})[dim] = {
        v: {s: {k: float(row[k]) for k in keep} for s, row in h.set_index("state").iterrows()} for v, h in g.groupby("value")}
total = eff[(eff.spf == "2.8") & (eff.dimension == "all") & (eff.state == "S0")].homes.iloc[0]
R["houses"] = int(total)
R["group_share_of_houses"] = {dim: {v: float(h.homes.iloc[0] / total) for v, h in g.groupby("value")}
                              for dim, g in eff[(eff.spf == "2.8") & (eff.state == "S0")].groupby("dimension")}

# ---------------------------------------------------------------- B. order of conversion and graded performance: national
tabs = pd.read_csv(P / "variant-tabulations.csv")
tabs = tabs[tabs.state.isin(STATES)]
nat = tabs.groupby(["variant", "state"])[["above10", "mass"]].sum() / core * 100
base_tabs = pd.read_csv(P / "national-tabulations.csv")
base_tabs = base_tabs[base_tabs.state.isin(STATES)]
base_nat = base_tabs.groupby(["scenario", "state"])[["above10", "mass"]].sum() / core * 100
R["orders"] = {}
for variant, g in nat.groupby(level="variant"):
    rule, share, spf = variant.split("|")
    R["orders"][variant] = {"rule": rule, "share": float(share), "spf": spf,
                            "reach": {s: float(g.loc[(variant, s), "above10"]) for s in STATES},
                            "probability": {s: float(g.loc[(variant, s), "mass"]) for s in STATES}}
for scenario, g in base_nat.groupby(level="scenario"):
    share, spf = scenario.split("|")
    R["orders"][f"random|{float(share):.2f}|{spf}"] = {
        "rule": "random", "share": float(share), "spf": spf,
        "reach": {s: float(g.loc[(scenario, s), "above10"]) for s in STATES},
        "probability": {s: float(g.loc[(scenario, s), "mass"]) for s in STATES}}
rows = [{"variant": k, **{"reach_" + s: v["reach"][s] for s in STATES}, **{"prob_" + s: v["probability"][s] for s in STATES}}
        for k, v in sorted(R["orders"].items())]
pd.DataFrame(rows).to_csv(OUT / "detail_orders.csv", index=False)

conv = pd.read_csv(P / "variant-converted.csv", dtype={"value": str})
conv["share"] = conv.converted / conv.houses
R["converted"] = {v: {dim: {val: float(s) for val, s in zip(h.value, h.share)} for dim, h in g.groupby("dimension")}
                  for v, g in conv.groupby("variant")}

# ---------------------------------------------------------------- C. order of conversion: today's list
frame = pd.read_parquet(D / "primary/neighbourhood-aggregates.parquet")[["lsoa21cd", "ladcd", "assessable", "income_p10"]]
frame["assessable"] = frame.assessable.fillna(False).astype(bool)
A = frame[frame.assessable].sort_values("lsoa21cd").reset_index(drop=True)
GROUPS = [g.index.to_numpy() for _, g in A.groupby("ladcd") if len(g) >= 20]
t = pd.read_csv(D / "extension/england-reference-tariff.csv").pivot(index="scenario_id", columns="fuel",
                                                                  values="unit_rate_p_per_kwh_inc_vat")
ratio = t / t.loc["S0"]
MG7, ME7 = float(ratio.loc["S7", "gas"]), float(ratio.loc["S7", "electricity"])
UNIT = {"cap_2027": (MG7, ME7), "gas_3x": (3.0, 1.0), "electricity_3x": (1.0, 3.0), "gas_2021_electricity_2027": (1.0, ME7)}


def lists(values):
    on = np.zeros(len(A), bool)
    for i in GROUPS:
        k = int(np.ceil(len(i) / 4))
        on[i[np.argsort(-values[i], kind="stable")[:k]]] = True
    return on


def replaced(reference, new):
    v = np.array([1 - (reference[i] & new[i]).sum() / new[i].sum() for i in GROUPS])
    return {"mean": float(v.mean()), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))}


def parts(x):
    return tuple(x[c].to_numpy(float) for c in ("burden_gas_s0", "burden_electricity_s0", "burden_fixed_s0"))


rank_columns = ["lsoa21cd", "converted", "burden_gas_s0", "burden_electricity_s0", "burden_fixed_s0"]
pool = pd.read_parquet(P / "neighbourhood-conversion-pool.parquet")
ls = pd.read_parquet(P / "neighbourhood-rank-inputs.parquet", columns=["scenario", *rank_columns]).merge(
    pool, on="lsoa21cd", validate="many_to_one")
va = pd.read_parquet(P / "neighbourhood-variant-rank-inputs.parquet", columns=["variant", *rank_columns]).merge(
    pool, on="lsoa21cd", validate="many_to_one").rename(columns={"variant": "scenario"})
base = ls[ls.scenario.eq("0.00|2.8")].set_index("lsoa21cd").reindex(A.lsoa21cd)
G0, E0, F0 = parts(base)
L21 = lists(G0 + E0 + F0)
R["list_2021"] = {"neighbourhoods": int(L21.sum()), "authorities": len(GROUPS)}
frames = {f"random|{float(sc.split('|')[0]):.2f}|{sc.split('|')[1]}": g for sc, g in ls.groupby("scenario")}
frames.update({sc: g for sc, g in va.groupby("scenario")})
R["list"] = {}
rows = []
for name, g in sorted(frames.items()):
    x = g.set_index("lsoa21cd").reindex(A.lsoa21cd)
    gg, ee, ff = parts(x)
    rec = {}
    own = lists(gg + ee + ff)
    for key, (mg, me) in UNIT.items():
        rec[key] = replaced(own, lists(mg * gg + me * ee + ff))
    rec["conversion_at_2021_prices"] = replaced(L21, own)
    houses, done = x.gas_houses.to_numpy(float), x.converted.to_numpy(float)
    rec["converted_share_on_today_list"] = float(done[L21].sum() / houses[L21].sum())
    rec["converted_share_elsewhere"] = float(done[~L21].sum() / houses[~L21].sum())
    R["list"][name] = rec
    rows.append({"variant": name, **{f"{k}_{m}": v[m] for k, v in rec.items() if isinstance(v, dict) for m in v},
                 "converted_on_list": rec["converted_share_on_today_list"], "converted_elsewhere": rec["converted_share_elsewhere"]})
pd.DataFrame(rows).to_csv(OUT / "detail_lists.csv", index=False)

# ---------------------------------------------------------------- D. break-even of each house
be = pd.read_csv(P / "break-even.csv", dtype={"spf": str})
R["break_even"] = {}
for (spf, band), g in be.groupby(["spf", "band"]):
    g = g.sort_values("bin")
    cum = g.homes.cumsum().to_numpy(float) / g.homes.sum()
    edges = g.bin.to_numpy(float)
    q = {f"p{int(100 * p)}": float(np.interp(p, cum, edges + 1.0)) for p in (.05, .25, .50, .75, .95)}
    q["homes"] = int(g.homes.sum())
    R["break_even"].setdefault(spf, {})[band] = q
pass_through = {"cap_2027": 100 * (ME7 - 1) / (MG7 - 1),
                "unmitigated_2022": 100 * (float(ratio.loc["S3", "electricity"]) - 1) / (float(ratio.loc["S3", "gas"]) - 1)}
R["pass_through_observed"] = pass_through
g = be[(be.spf == "2.8") & (be.band == "all")].sort_values("bin")
for key, value in pass_through.items():
    R[f"houses_break_even_above_{key}"] = float(g.homes[g.bin + 1 > value].sum() / g.homes.sum())
be.to_csv(OUT / "detail_break_even.csv", index=False)

(OUT / "detail_results.json").write_text(json.dumps(R, indent=1))
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
show = ["S0", "S6d", "S7", "gas_3x", "electricity_3x"]
print(pd.DataFrame({k: v["reach"] for k, v in R["orders"].items()}).T[show].round(1).to_string())
print(pd.DataFrame({k: v["probability"] for k, v in R["orders"].items()}).T[show].round(1).to_string())
print(pd.DataFrame({k: {m: 100 * v[m]["mean"] for m in list(UNIT) + ["conversion_at_2021_prices"]} | {"on_list": 100 * v["converted_share_on_today_list"]}
                    for k, v in R["list"].items()}).T.round(1).to_string())
print(json.dumps(R["break_even"], indent=0)[:1500])
