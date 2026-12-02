"""Summary of the heat-pump conversion of gas-heated houses (main-text Fig. 6 and Supplementary section 7).

    python -I electrification_analysis.py <cluster results> <restated release> <output folder>

Reads the neighbourhood and national aggregates copied from CREATE and the restated release, and writes
electrification_results.json and CSV tables. Turnover follows v1_analysis.py: within each authority with at least 20
assessable neighbourhoods, the share of the most exposed quarter that is replaced; the mean is taken across authorities.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm, spearmanr

P, D, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
R = {}

man = json.loads((P / "manifest.json").read_text())
ls = pd.read_parquet(P / "neighbourhood-rank-inputs.parquet")
tabs = pd.read_csv(P / "national-tabulations.csv")
eff = pd.read_csv(P / "conversion-effects.csv")
stock = pd.read_csv(P / "stock-groups.csv").set_index("group")
frame = pd.read_parquet(D / "primary/neighbourhood-aggregates.parquet")[
    ["lsoa21cd", "ladcd", "assessable", "reference_hidden", "reference_high", "income_p10", "electric_heating_share", "flat_share"]]
rule = pd.read_csv(D / "derived/official-rule-neighbourhoods.csv")[["lsoa21cd", "official_high", "rule_high", "region"]]
frame = frame.merge(rule, on="lsoa21cd", validate="one_to_one")
for c in ("assessable", "reference_hidden", "reference_high", "official_high", "rule_high"):
    frame[c] = frame[c].fillna(False).astype(bool)
A = frame[frame.assessable].sort_values("lsoa21cd").reset_index(drop=True)
LAD = A.ladcd
LADS = [idx for _, idx in A.groupby("ladcd").indices.items() if len(idx) >= 20]
OFF = A.official_high.to_numpy()
R["authorities"] = len(LADS)

t = pd.read_csv(D / "extension/england-reference-tariff.csv").pivot(index="scenario_id", columns="fuel",
                                                                  values="unit_rate_p_per_kwh_inc_vat")
ratio = t / t.loc["S0"]
MG7, ME7 = float(ratio.loc["S7", "gas"]), float(ratio.loc["S7", "electricity"])
MG3, ME3 = float(ratio.loc["S3", "gas"]), float(ratio.loc["S3", "electricity"])
ETA, SPF = man["eta"], man["spf_central"]
R["reference_tariff"] = {s: {"price_ratio": float(t.loc[s, "electricity"] / t.loc[s, "gas"]),
                             "heat_cost_ratio": float(t.loc[s, "electricity"] / SPF / (t.loc[s, "gas"] / ETA))} for s in t.index}
R["parity_price_ratio"] = SPF / ETA
R["pass_through_observed"] = {"cap_2027": (ME7 - 1) / (MG7 - 1), "unmitigated_2022": (ME3 - 1) / (MG3 - 1)}
R["manifest"] = {k: man[k] for k in ("core", "gas_heated", "gas_houses", "eta", "spf_central", "mean_gas_kwh", "mean_gas_cost_s0",
                                     "mean_gas_standing_s0", "baseline_reach_gap", "baseline_max_relative_gap")}


def name(share, spf=SPF):
    return f"{share:.2f}|{spf:.1f}"


BASE = name(0)
PASS_STATES = ["gas_3x"] + [f"gas_3x_pass_{k}" for k in range(1, 10)] + ["common_3x"]
PASS_B = np.arange(11) / 10
SHOW = ["S0", "S3", "S4", "S6d", "S7", "gas_3x", "electricity_3x", "common_3x", "S7_gas_150", "S7_electricity_150", "gas_S0_electricity_S7"]
ALL_STATES = SHOW + [s for s in PASS_STATES if s not in SHOW]
core = man["core"]

# ---------------------------------------------------------------- stock
s = stock.copy()
R["stock"] = {}
for grp, row in s.iterrows():
    known = row.owner_occupied + row.private_rented + row.social_rented
    R["stock"][grp] = {"homes": int(row.homes), "share_of_core": float(row.homes / core),
                       "mean_floor_area": float(row.floor_area_sum / row.homes),
                       "mean_income_p10": float(row.income_p10_sum / row.homes),
                       "mean_cost_s0": float(row.cost_s0_sum / row.homes), "mean_gas_cost_s0": float(row.gas_cost_s0_sum / row.homes),
                       "owner_occupied_share_known": float(row.owner_occupied / known),
                       "private_rented_share_known": float(row.private_rented / known),
                       "social_rented_share_known": float(row.social_rented / known),
                       "rented_share_known": float((row.private_rented + row.social_rented) / known),
                       "band_abc_share": float(row.band_abc / row.homes), "band_efg_share": float(row.band_efg / row.homes),
                       "flat": int(row.flat), "maisonette": int(row.maisonette), "house": int(row.house), "bungalow": int(row.bungalow)}

# ---------------------------------------------------------------- A. national reach and mean probability by scenario
# National groups cover the entire core stock, including homes outside the ranked areas.
totals = tabs.groupby(["scenario", "state"])[["homes", "above10", "mass"]].sum()
if not totals.homes.eq(core).all():
    raise ValueError("Heating groups do not partition the core stock")
national_reach = (totals.above10 / totals.homes).unstack("state")
reference_reach = pd.DataFrame(man["reach"]).T
if set(national_reach.index) != set(reference_reach.index) or set(national_reach) != set(reference_reach):
    raise ValueError("National scenarios disagree with the CREATE manifest")
np.testing.assert_allclose(national_reach.loc[reference_reach.index, reference_reach.columns],
                           reference_reach, rtol=0, atol=1e-14)
reach = national_reach[ALL_STATES] * 100
reach.index.name = "scenario"
reach.to_csv(OUT / "reach_by_scenario.csv")
R["reach_pct"] = {k: {st: float(v) for st, v in row.items()} for k, row in reach.iterrows()}
mass = (totals.mass / totals.homes).unstack("state")[ALL_STATES] * 100
mass.to_csv(OUT / "mean_probability_by_scenario.csv")
R["mean_probability_pct"] = mass.to_dict(orient="index")
homes_by_group = tabs.loc[tabs.state.eq("S0")].pivot(index="scenario", columns="group", values="homes")
converted = homes_by_group["house_heat_pump"]
electric = core - man["gas_heated"] + converted
R["converted_share_of_core"] = (converted / core).to_dict()
R["electric_heating_share_of_core"] = (electric / core).to_dict()

# ---------------------------------------------------------------- B. reach by group
tabs["reach"] = tabs.above10 / tabs.homes.where(tabs.homes > 0) * 100
tabs["probability"] = tabs.mass / tabs.homes.where(tabs.homes > 0) * 100
tabs["mean_cost"] = tabs.cost_sum / tabs.homes.where(tabs.homes > 0)
tabs.to_csv(OUT / "group_tabulations.csv", index=False)
g = tabs.pivot_table(index=["scenario", "group"], columns="state", values="reach")[ALL_STATES]
homes = tabs[tabs.state.eq("S0")].set_index(["scenario", "group"]).homes
R["group_reach_pct"] = {}
for sc in (BASE, name(.5), name(1)):
    R["group_reach_pct"][sc] = {grp: {"homes": int(homes[(sc, grp)]), **{st: float(g.loc[(sc, grp), st]) for st in ALL_STATES}}
                                for grp in g.loc[sc].index if homes[(sc, grp)] > 0}

# ---------------------------------------------------------------- C. effect of converting each gas-heated house
eff["delta_mean"] = (eff.conv_cost_sum - eff.base_cost_sum) / eff.homes
eff["base_mean"] = eff.base_cost_sum / eff.homes
eff["conv_mean"] = eff.conv_cost_sum / eff.homes
eff["cheaper_pct"] = eff.cheaper / eff.homes * 100
eff["base_reach"] = eff.base_above10 / eff.homes * 100
eff["conv_reach"] = eff.conv_above10 / eff.homes * 100
eff["up_pct"] = eff.crossing_up / eff.homes * 100
eff["down_pct"] = eff.crossing_down / eff.homes * 100
eff.to_csv(OUT / "conversion_effects.csv", index=False)
cols = ["homes", "base_mean", "conv_mean", "delta_mean", "cheaper_pct", "base_reach", "conv_reach", "up_pct", "down_pct"]
R["effect_all"] = {}
for spf in man["spf"]:
    sub = eff[(eff.spf == spf) & (eff.dimension == "all")].set_index("state")[cols]
    R["effect_all"][f"{spf:.1f}"] = {st: {c: float(sub.at[st, c]) for c in cols} for st in ALL_STATES}
R["effect_by_dimension"] = {}
for dim in ("epc", "tenure", "floor_area"):
    sub = eff[(eff.spf == SPF) & (eff.dimension == dim) & eff.state.isin(["S0", "S7", "electricity_3x", "gas_S0_electricity_S7"])]
    R["effect_by_dimension"][dim] = {f"{v}|{st}": {c: float(x) for c, x in row[cols].items()}
                                     for (v, st), row in sub.set_index(["value", "state"]).iterrows()}

# Pass-through at which a converted house costs as much to run as the same house on gas (threefold gas price).
sub = eff[(eff.spf == SPF) & (eff.dimension == "all")].set_index("state")
diff = np.array([sub.at[st, "delta_mean"] for st in PASS_STATES])
R["pass_through_cost_parity"] = float(np.interp(0.0, diff, PASS_B))
R["pass_through_cost"] = {f"{b:.1f}": {"base_mean": float(sub.at[st, "base_mean"]), "conv_mean": float(sub.at[st, "conv_mean"])}
                          for b, st in zip(PASS_B, PASS_STATES)}

# ---------------------------------------------------------------- D. pass-through and reach
rows = []
for share in (0, .25, .5, .75, 1):
    sc = name(share)
    for b, st in zip(PASS_B, PASS_STATES):
        rows.append({"share": share, "b": b, "state": st, "reach": float(reach.at[sc, st]), "probability": float(mass.at[sc, st])})
pt = pd.DataFrame(rows)
pt.to_csv(OUT / "pass_through_reach.csv", index=False)
gap = (pt[pt.share.eq(1)].set_index("b").reach - pt[pt.share.eq(0)].set_index("b").reach).to_numpy()
R["pass_through_reach_parity"] = float(np.interp(0.0, gap, PASS_B))
R["pass_through_reach"] = {f"{r.share}|{r.b:.1f}": r.reach for r in pt.itertuples()}

# ---------------------------------------------------------------- E. neighbourhood rankings


def replaced(base, stress):
    k = int(np.ceil(len(base) / 4))
    return 1 - len(np.intersect1d(np.argsort(-base, kind="stable")[:k], np.argsort(-stress, kind="stable")[:k])) / k


def predicted(b, x):
    lb, d = np.log(b), np.log(x) - np.log(b)
    sb, sd, cov = lb.std(ddof=1), d.std(ddof=1), np.cov(lb, d)[0, 1]
    if sd < 1e-12:
        return 0.0
    r = (sb ** 2 + cov) / (sb * np.sqrt(sb ** 2 + sd ** 2 + 2 * cov))
    r = min(max(r, -.999999), .999999)
    c = norm.ppf(.75)
    return float(1 - multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([-c, -c]) / .25)


def per_authority(base, stress):
    return np.array([replaced(base[i], stress[i]) for i in LADS])


def mean_replaced(base, stress):
    return float(per_authority(base, stress).mean())


def top_quarter(values):
    x = pd.Series(np.asarray(values, float), index=A.index)
    return (x >= x.groupby(LAD).transform("quantile", q=.75)).to_numpy()


def scenario_frame(sc):
    x = ls[ls.scenario.eq(sc)].set_index("lsoa21cd").reindex(A.lsoa21cd)
    if x.core_properties.isna().any():
        raise ValueError("Assessable neighbourhood missing from " + sc)
    return x


def parts(x):
    return tuple(x[c].to_numpy(float) for c in ("burden_gas_s0", "burden_electricity_s0", "burden_fixed_s0"))


def unit_states(g, e, f):
    """Mean lower-end burden at unit-rate states, with standing charges at their 2021 level (as in v1_analysis.py)."""
    return {"cap_2027": MG7 * g + ME7 * e + f, "gas_3x": 3 * g + e + f, "electricity_3x": g + 3 * e + f,
            "gas_2021_electricity_2027": g + ME7 * e + f}


def pooled_new(base_top, stress):
    """Share of the most exposed quarter under `stress` that lies outside `base_top`, pooled across authorities.

    The same definition as 'top_quarter_new_vs_2027' in v1_analysis.py (\\VoneMoveCapToElecThree, \\VoneMoveCapToGasBack)."""
    top = top_quarter(stress)
    return float((top & ~base_top).sum() / top.sum())


b0 = scenario_frame(BASE)
G0, E0, F0 = parts(b0)
UNIT_TODAY = unit_states(G0, E0, F0)
TOP_UNIT_TODAY = top_quarter(UNIT_TODAY["cap_2027"])
TODAY = {col[4:]: b0[col].to_numpy(float) for col in b0 if col.startswith("p90_")}
HID7 = top_quarter(TODAY["S7"]) & ~OFF
TOP7 = top_quarter(TODAY["S7"])
R["today"] = {"turnover_2021_gas_x3": mean_replaced(G0 + E0 + F0, 3 * G0 + E0 + F0),
              "turnover_2021_electricity_x3": mean_replaced(G0 + E0 + F0, G0 + 3 * E0 + F0),
              "map_2027_to_electricity_x3": mean_replaced(TODAY["S7"], TODAY["electricity_3x"]),
              "map_2027_to_gas_x3": mean_replaced(TODAY["S7"], TODAY["gas_3x"]),
              "map_2027_to_gas_2021_electricity_2027": mean_replaced(TODAY["S7"], TODAY["gas_S0_electricity_S7"]),
              "fuel_maps_differ": mean_replaced(TODAY["gas_3x"], TODAY["electricity_3x"]),
              "median_electricity_cost_share": float(np.median(E0 / (G0 + E0 + F0)))}
rows = []
per = {}
for sc in sorted(ls.scenario.unique()):
    x = scenario_frame(sc)
    gg, ee, ff = parts(x)
    s0 = gg + ee + ff
    share, spf = (float(v) for v in sc.split("|"))
    w = x.core_properties.to_numpy(float)
    conv = x.converted.to_numpy(float) / w
    row = {"scenario": sc, "share": share, "spf": spf,
           "median_electricity_cost_share": float(np.median(ee / s0)),
           "mean_burden_S0": float(np.average(x.p90_S0, weights=w)), "mean_burden_S7": float(np.average(x.p90_S7, weights=w)),
           "areas_at_10pct_S0": float((x.p90_S0 >= .10).mean()), "areas_at_10pct_S7": float((x.p90_S7 >= .10).mean())}
    # The same price state, today's stock against the converted stock: how far conversion itself moves the list.
    for st in ("S0", "S7", "S3", "electricity_3x", "gas_3x", "gas_S0_electricity_S7"):
        row["shift_" + st] = mean_replaced(TODAY[st], x["p90_" + st].to_numpy(float))
    # Today's list under the 2027 cap against the converted stock under other price states.
    for st in ("electricity_3x", "gas_3x", "gas_S0_electricity_S7", "S7_electricity_150", "S7"):
        row["today_2027_vs_" + st] = mean_replaced(TODAY["S7"], x["p90_" + st].to_numpy(float))
    # Within the converted stock: its 2027 list against its lists under other states, and gas-led against electricity-led.
    for st in ("electricity_3x", "gas_3x", "gas_S0_electricity_S7"):
        row["own_2027_vs_" + st] = mean_replaced(x.p90_S7.to_numpy(float), x["p90_" + st].to_numpy(float))
    row["own_gas_x3_vs_electricity_x3"] = mean_replaced(x.p90_gas_3x.to_numpy(float), x.p90_electricity_3x.to_numpy(float))
    for label, (mg, me) in {"gas_x3": (3, 1), "electricity_x3": (1, 3), "cap_2027_unit": (MG7, ME7)}.items():
        row["own_2021_" + label] = mean_replaced(s0, mg * gg + me * ee + ff)
        row["rule_2021_" + label] = float(np.mean([predicted(s0[i], (mg * gg + me * ee + ff)[i]) for i in LADS]))
    row["rank_rho_S7_vs_today"] = float(spearmanr(x.p90_S7, TODAY["S7"]).statistic)
    row["rank_rho_electricity_3x_vs_today_S7"] = float(spearmanr(x.p90_electricity_3x, TODAY["S7"]).statistic)
    h7 = top_quarter(x.p90_S7.to_numpy(float)) & ~OFF
    row["hidden_S7"] = int(h7.sum())
    row["hidden_S7_new_vs_today"] = float((h7 & ~HID7).sum() / h7.sum())
    he = top_quarter(x.p90_electricity_3x.to_numpy(float)) & ~OFF
    row["hidden_electricity_3x_new_vs_today_S7"] = float((he & ~HID7).sum() / he.sum())
    hg = top_quarter(x.p90_gas_3x.to_numpy(float)) & ~OFF
    row["hidden_gas_3x_new_vs_today_S7"] = float((hg & ~HID7).sum() / hg.sum())
    # Housing of the most exposed quarter under each fuel-specific shock.
    for st in ("S7", "electricity_3x", "gas_3x"):
        top = top_quarter(x["p90_" + st].to_numpy(float))
        row["top_flat_share_" + st] = float(np.average(A.flat_share[top], weights=w[top]))
        row["top_converted_share_" + st] = float(np.average(conv[top], weights=w[top]))
    # Main-text measure (Fig. 6c): today's most exposed quarter at the 2027 unit rates against the converted stock,
    # pooled across authorities, with the spread across authorities.
    unit = unit_states(gg, ee, ff)
    for key, values in unit.items():
        row["map_pooled_" + key] = pooled_new(TOP_UNIT_TODAY, values)
    rows.append(row)
    if spf == SPF:
        per[share] = {key: (row["map_pooled_" + key], per_authority(UNIT_TODAY["cap_2027"], values)) for key, values in unit.items()}
nb = pd.DataFrame(rows)
nb.to_csv(OUT / "neighbourhood_summary.csv", index=False)
R["neighbourhood"] = {r["scenario"]: {k: v for k, v in r.items() if k != "scenario"} for r in rows}
bands = []
for share, d in sorted(per.items()):
    for key, (pooled, v) in d.items():
        bands.append({"share": share, "measure": key, "pooled": pooled, "mean": float(v.mean()),
                      "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))})
pd.DataFrame(bands).to_csv(OUT / "map_shift_by_share.csv", index=False)

# ---------------------------------------------------------------- F. today's most exposed quarter (2027 cap) after conversion
R["today_top_quarter_S7"] = {}
for sc in (BASE, name(.5), name(1)):
    x = scenario_frame(sc)
    w = x.core_properties.to_numpy(float)
    rec = {"converted_share_top": float(x.converted[TOP7].sum() / w[TOP7].sum()),
           "converted_share_rest": float(x.converted[~TOP7].sum() / w[~TOP7].sum())}
    for st in ("S0", "S7", "electricity_3x", "gas_3x", "gas_S0_electricity_S7"):
        rec["reach_top_" + st] = float(x["above10_" + st][TOP7].sum() / w[TOP7].sum())
        rec["reach_rest_" + st] = float(x["above10_" + st][~TOP7].sum() / w[~TOP7].sum())
    R["today_top_quarter_S7"][sc] = rec

(OUT / "electrification_results.json").write_text(json.dumps(R, indent=1))
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
print(json.dumps({k: R[k] for k in ("manifest", "stock", "parity_price_ratio", "pass_through_observed", "pass_through_cost_parity",
                                    "pass_through_reach_parity", "today", "converted_share_of_core",
                                    "electric_heating_share_of_core")}, indent=1))
print(reach[SHOW].round(1).to_string())
print(nb.round(3).T.to_string())
