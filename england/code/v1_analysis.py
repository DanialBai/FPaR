"""v1 additions for the England manuscript, computed from the public neighbourhood aggregates.

Usage:  python3 v1_analysis.py /path/to/england/data  out_dir  [rating-price-burdens.parquet] [income-pairing-uprating.parquet]

Reads only data files (Parquet/CSV); runs none of their code. Everything here works at neighbourhood (LSOA) level.
On the restated baseline (29 November 2026) the mean P90 burden of a neighbourhood under gas and electricity
unit-price multipliers (m_g, m_e), with standing charges at S0, is exactly

    B_l(m_g, m_e) = m_g * G_l + m_e * E_l + F_l

where G_l and E_l are the gas and electricity energy parts of its S0 burden and F_l its standing charges
(column burden_fixed_s0; zero on the rating-price basis). Local ranks therefore depend mainly on the relative price
move rho = m_e / m_g; the fixed part makes them depend slightly on the price level as well. Where a curve is drawn
against rho, the fuel that rises is multiplied by max(rho, 1/rho) and the other stays at its 2021 rate.

The price-basis check uses the published rating-price burden components. The income
bounds and income uprating use neighbourhood totals from the same restated property run.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm, pearsonr, spearmanr

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RATING = Path(sys.argv[3]) if len(sys.argv) > 3 else DATA / "sensitivity/rating-price-burdens.parquet"
BOUNDS = Path(sys.argv[4]) if len(sys.argv) > 4 else DATA / "sensitivity/income-pairing-uprating.parquet"
OUT.mkdir(parents=True, exist_ok=True)
R = {}  # results


def load(data):
    f = pd.read_parquet(data / "primary/neighbourhood-aggregates.parquet")
    x = pd.read_parquet(data / "extension/neighbourhood-extension.parquet")
    f = f.merge(x[[c for c in x.columns if c not in f.columns or c == "lsoa21cd"]], on="lsoa21cd", validate="one_to_one")
    o = pd.read_csv(data / "derived/official-rule-neighbourhoods.csv")
    f = f.merge(o[["lsoa21cd", "region", "official_high", "rule_rate", "rule_high", "rule_low_band_share"]],
                on="lsoa21cd", validate="one_to_one")
    for c in ("reference_high", "reference_hidden", "official_high", "rule_high", "assessable"):
        f[c] = f[c].fillna(False).astype(bool)
    if "burden_fixed_s0" not in f:
        f["burden_fixed_s0"] = 0.0
    return f


F_ALL = load(DATA)
A = F_ALL[F_ALL.assessable].copy().reset_index(drop=True)
G, E = A.burden_gas_s0.to_numpy(float), A.burden_electricity_s0.to_numpy(float)
F = A.burden_fixed_s0.fillna(0).to_numpy(float)
LAD = A.ladcd


def top_quarter(values):
    s = pd.Series(np.asarray(values, float), index=A.index)
    return (s >= s.groupby(LAD).transform("quantile", q=.75)).to_numpy()


OFF = A.official_high.to_numpy()
REF_HID = A.reference_hidden.to_numpy()
REF_HIGH = A.reference_high.to_numpy()


def hidden(values, official=OFF):
    return top_quarter(values) & ~official


def entry(h, ref):
    return float((h & ~ref).sum() / h.sum())


def jaccard(a, b):
    return float((a & b).sum() / (a | b).sum())


def burden(mg, me, g=G, e=E, f=F):
    return mg * g + me * e + f


def mult(rho):
    """Multipliers for a relative price move: the fuel that rises is multiplied, the other stays at 2021."""
    return (1.0, rho) if rho >= 1 else (1.0 / rho, 1.0)


# ------------------------------------------------------------------ checks against the published values
chk = {
    "identity_S0_max_abs": float(np.abs(G + E + F - A.p90_S0).max()),
    "identity_gas3_max_abs": float(np.abs(burden(3, 1) - A.p90_gas_3x).max()),
    "identity_elec3_max_abs": float(np.abs(burden(1, 3) - A.p90_electricity_3x).max()),
    "reference_hidden": int(REF_HID.sum()),
    "reference_hidden_recomputed": int(hidden(A.fpar90).sum()),
    "elec3_entry_published": entry(hidden(burden(1, 3)), REF_HID),
    "gas3_entry_published": entry(hidden(burden(3, 1)), REF_HID),
    "S7_entry_published": entry(hidden(A.p90_S7), REF_HID),
    "assessable": int(len(A)), "top_quarter": int(top_quarter(A.fpar90).sum()),
}
R["checks"] = chk

# ------------------------------------------------------------------ tariffs (England reference)
t = pd.read_csv(DATA / "extension/england-reference-tariff.csv").pivot(index="scenario_id", columns="fuel",
                                                                     values="unit_rate_p_per_kwh_inc_vat")
ratio = t / t.loc["S0"]
STATES = {s: (float(ratio.loc[s, "gas"]), float(ratio.loc[s, "electricity"])) for s in ratio.index}
MG7, ME7 = STATES["S7"]
HID7_UNIT = hidden(burden(MG7, ME7))
HID7 = hidden(A.p90_S7)
R["states"] = {s: {"gas": g, "electricity": e, "rho": e / g} for s, (g, e) in STATES.items()}
R["S7_unit_vs_full_hidden_jaccard"] = jaccard(HID7_UNIT, HID7)
R["s7_vs_reference"] = {"same": int((HID7 & REF_HID).sum()), "new": int((HID7 & ~REF_HID).sum()),
                        "dropped": int((REF_HID & ~HID7).sum()), "hidden_S7": int(HID7.sum())}

# ------------------------------------------------------------------ item 3: turnover against the relative price move
rhos = np.unique(np.round(np.concatenate([np.geomspace(.2, 6, 69), [1.0, 1.5, 2.0, 3.0, ME7 / MG7, ME7, 2.6 / MG7]]), 4))
S0_HID = hidden(burden(1, 1))
rows = []
for rho in rhos:
    x = burden(*mult(rho))
    h = hidden(x)
    rows.append({"rho": rho, "hidden": int(h.sum()),
                 "new_vs_reference": entry(h, REF_HID), "new_vs_2027": entry(h, HID7_UNIT), "new_vs_2021": entry(h, S0_HID),
                 "jaccard_reference": jaccard(h, REF_HID), "jaccard_2027": jaccard(h, HID7_UNIT),
                 "rank_rho_reference": float(spearmanr(x, A.fpar90).statistic),
                 "top_quarter_new_vs_2027": float((top_quarter(x) & ~top_quarter(burden(MG7, ME7))).sum() / top_quarter(x).sum())})
curve = pd.DataFrame(rows)
curve.to_csv(OUT / "turnover_curve.csv", index=False)

# Named price cases at their actual multipliers.
MARKS = {"2022_unmitigated_S3": STATES["S3"], "2027_cap_S7": (MG7, ME7), "2027_electricity_plus50": (MG7, 1.5 * ME7),
         "electricity_catches_gas": (MG7, MG7), "gas_at_mid2026_electricity_2027": (STATES["S6b"][0], ME7),
         "gas_at_2021_electricity_2027": (1.0, ME7), "rho_1.5": (1.0, 1.5), "rho_2": (1.0, 2.0), "electricity_only_x3": (1.0, 3.0)}


def case(mg, me, g=G, e=E, f=F, base=None):
    x = burden(mg, me, g, e, f)
    h = hidden(x)
    h27 = hidden(burden(MG7, ME7, g, e, f))
    return {"rho": me / mg, "new_vs_2027": entry(h, h27), "new_vs_reference": entry(h, REF_HID),
            "top_quarter_new_vs_2027": float((top_quarter(x) & ~top_quarter(burden(MG7, ME7, g, e, f))).sum() / top_quarter(x).sum())}


R["turnover"] = {k: case(*v) for k, v in MARKS.items()}


def area_reach(mg, me, g=G, e=E, f=F):
    return float((burden(mg, me, g, e, f) >= .10).mean())


R["area_reach"] = {"S0": area_reach(1, 1), "S7_unit": area_reach(MG7, ME7), "S7_full": float((A.p90_S7 >= .10).mean()),
                   "S7_electricity_follows_gas": area_reach(MG7, MG7), "gas_2021_electricity_2027": area_reach(1, ME7),
                   "gas_2021_electricity_x3": area_reach(1, 3)}

# ------------------------------------------------------------------ item 1: price basis
# The primary baseline restates each home's rating-method cost at the regional 2021 tariffs (property level). The check
# repeats the headline quantities on the fixed prices of the rating method (the published basis before restatement).
rr = pd.read_parquet(RATING).set_index("lsoa21cd", verify_integrity=True).loc[A.lsoa21cd]
GR, ER = rr.burden_gas_s0.to_numpy(float), rr.burden_electricity_s0.to_numpy(float)
FR = np.zeros(len(A))


def scenario_block(g, e, label, f=F):
    """Headline quantities for a modified baseline (g, e, f): hidden share and turnover relative to the 2027 map."""
    h7 = hidden(burden(MG7, ME7, g, e, f))
    out = {"hidden_share_2027": float(h7.sum() / top_quarter(burden(MG7, ME7, g, e, f)).sum()),
           "jaccard_2027_with_primary": jaccard(h7, HID7_UNIT),
           "rank_rho_2027_with_primary": float(spearmanr(burden(MG7, ME7, g, e, f), burden(MG7, ME7)).statistic),
           "area_reach_S0": area_reach(1, 1, g, e, f), "area_reach_2027": area_reach(MG7, ME7, g, e, f),
           "area_reach_gas3": area_reach(3, 1, g, e, f), "area_reach_elec3": area_reach(1, 3, g, e, f)}
    for name, (mg, me) in {"2021": (1, 1), "electricity_catches_gas": (MG7, MG7), "gas_2021_electricity_2027": (1, ME7),
                           "gas_x3": (3, 1), "electricity_x3": (1, 3)}.items():
        out["new_vs_2027__" + name] = entry(hidden(burden(mg, me, g, e, f)), h7)
    R[label] = out
    return out


scenario_block(G, E, "primary_like_for_like")
scenario_block(GR, ER, "rating_prices", f=FR)

# ------------------------------------------------------------------ item 5a: standard appliance and cooking load
Q10 = A.income_p10.to_numpy(float)
APPLIANCE_KWH = 2500.0
APPLIANCE_COST = APPLIANCE_KWH * float(t.loc["S0", "electricity"]) / 100
R["appliance_cost_s0_gbp"] = APPLIANCE_COST
scenario_block(G, E + APPLIANCE_COST / Q10, "with_appliance_load")
scenario_block(GR, ER + APPLIANCE_COST / Q10, "rating_with_appliance_load", f=FR)
R["electricity_share_of_cost"] = {"primary_median": float(np.median(E / (G + E + F))),
                                  "with_appliances_median": float(np.median((E + APPLIANCE_COST / Q10) / (G + E + F + APPLIANCE_COST / Q10))),
                                  "rating_median": float(np.median(ER / (GR + ER + FR))),
                                  "fixed_share_median": float(np.median(F / (G + E + F)))}
SPECS = {"primary": (G, E, F), "rating": (GR, ER, FR), "appliances": (G, E + APPLIANCE_COST / Q10, F),
         "rating_appliances": (GR, ER + APPLIANCE_COST / Q10, FR)}
rows = []
for rho in rhos:
    row = {"rho": rho}
    mg, me = mult(rho)
    for label, (g, e, f) in SPECS.items():
        row[label] = entry(hidden(burden(mg, me, g, e, f)), hidden(burden(MG7, ME7, g, e, f)))
    rows.append(row)
sens = pd.DataFrame(rows)
sens.to_csv(OUT / "turnover_curve_sensitivity.csv", index=False)
R["turnover_sensitivity"] = {k: {label: case(*v, *SPECS[label])["new_vs_2027"] for label in SPECS} for k, v in MARKS.items()}

# ------------------------------------------------------------------ item 5b: which incomes the homes are paired with
x7 = A.p90_S7.to_numpy(float)
pair = {}
for q in ("income_q25", "income_q50"):
    h = hidden(x7 * Q10 / A[q].to_numpy(float))
    pair[q] = {"hidden": int(h.sum()), "jaccard_with_p10": jaccard(h, HID7), "replaced": float(1 - (h & HID7).sum() / HID7.sum()),
               "rank_rho": float(spearmanr(x7 * Q10 / A[q], x7).statistic)}
prob = (A.mass_S7 / A.core_properties).to_numpy(float)
h = hidden(prob)
pair["mean_probability"] = {"hidden": int(h.sum()), "jaccard_with_p10": jaccard(h, HID7), "replaced": float(1 - (h & HID7).sum() / HID7.sum()),
                            "rank_rho": float(spearmanr(prob, x7).statistic),
                            "hidden_share": float(h.sum() / top_quarter(prob).sum())}
if BOUNDS is not None:
    bd = pd.read_parquet(BOUNDS)
    core = bd.core_properties.fillna(0).sum()
    ba = bd.set_index("lsoa21cd").reindex(A.lsoa21cd)
    if not np.allclose(ba["restated__p90_S7"].to_numpy(float), x7, rtol=1e-9):
        raise SystemExit("bounds file is not on the basis of the neighbourhood data")
    for name, kind in (("rank_matched", "rm"), ("rank_reversed", "am")):
        v = ba[f"restated__{kind}_mean_S7"].to_numpy(float)
        h = hidden(v)
        pair[name] = {"hidden": int(h.sum()), "jaccard_with_p10": jaccard(h, HID7), "replaced": float(1 - (h & HID7).sum() / HID7.sum()),
                      "rank_rho": float(spearmanr(v, x7).statistic),
                      "hidden_share": float(h.sum() / top_quarter(v).sum()),
                      "reach_S7": float(bd[f"restated__{kind}_above10_S7"].sum() / core),
                      "reach_S0": float(bd[f"restated__{kind}_above10_S0"].sum() / core)}
    R["uprating_property"] = {"1.00": float(bd["restated__above10_S7"].sum() / core),
                              **{f"{int(u) / 100:.2f}": float(bd[f"restated__above10_S7_u{u}"].sum() / core)
                                 for u in ("105", "110", "115", "120", "125")}}
R["income_pairing_2027"] = pair

# ------------------------------------------------------------------ item 2: the 2027 cap by heating fuel; national reweighting
tab = pd.read_csv(DATA / "extension/regional-tabulations.csv")


def by_category(name):
    g = tab[tab.table.eq(name)].groupby(["row", "column"]).value.sum().unstack()
    out = pd.DataFrame({"properties": g.properties, "mean_cost_s0": g.c0_sum / g.properties})
    for s in ("S0", "S3", "S6c", "S7", "gas_3x", "electricity_3x"):
        out["reach_" + s] = g["above10_" + s] / g.properties
        out["probability_" + s] = g["mass_" + s] / g.properties
    return out


fuel = by_category("category__price_carrier")
system = by_category("category__electric_system")
fuel.to_csv(OUT / "by_heating_fuel.csv")
system.to_csv(OUT / "by_electric_system.csv")
R["by_fuel"] = fuel.to_dict("index")
R["by_electric_system"] = system.to_dict("index")
core = F_ALL.core_properties.sum()
R["national"] = {s: {"reach": float(F_ALL["above10_" + s].sum() / core), "reach20": float(F_ALL["above20_" + s].sum() / core),
                     "probability": float(F_ALL["mass_" + s].sum() / core)} for s in ("S0", "S3", "S4", "S6c", "S7")}
# Reweight to the national heating mix (9% electric main heating, English Housing Survey 2023-24) and to official household counts.
share_e = float(fuel.loc["electricity", "properties"] / fuel.properties.sum())
R["sample_electric_share"] = share_e
rw = {}
for s in ("S0", "S3", "S7", "gas_3x", "electricity_3x"):
    rw[s] = {"reach_sample": float(F_ALL["above10_" + s].sum() / core) if "above10_" + s in F_ALL else None,
             "reach_fuel_reweighted": float(.91 * fuel.loc["mains_gas", "reach_" + s] + .09 * fuel.loc["electricity", "reach_" + s]),
             "probability_fuel_reweighted": float(.91 * fuel.loc["mains_gas", "probability_" + s] + .09 * fuel.loc["electricity", "probability_" + s])}
have = F_ALL[F_ALL.core_properties.gt(0) & F_ALL.fuel_poverty_households.gt(0)]
for s in ("S0", "S3", "S7"):
    rw[s]["reach_household_weighted"] = float(np.average(have["above10_" + s] / have.core_properties, weights=have.fuel_poverty_households))
R["reweighted"] = rw

# Unit-rate price surface (standing charges at S0) for the price-plane panel and a few marks.
surf = pd.read_csv(DATA / "extension/price-surface-by-region.csv")
R["surface_standing_increments"] = sorted(surf.standing_increment.unique().tolist())
s0 = surf[surf.standing_increment.eq(0)].groupby(["gas_multiplier", "electricity_multiplier"]).high_burden_properties.sum().unstack()
gm, em, z = s0.index.to_numpy(float), s0.columns.to_numpy(float), s0.to_numpy(float) / core
s0.div(core).to_csv(OUT / "price_surface_england.csv")


def surface(mg, me):
    mg, me = np.clip(mg, gm[0], gm[-1]), np.clip(me, em[0], em[-1])
    i, j = min(np.searchsorted(gm, mg, "right") - 1, len(gm) - 2), min(np.searchsorted(em, me, "right") - 1, len(em) - 2)
    a, b = (mg - gm[i]) / (gm[i + 1] - gm[i]), (me - em[j]) / (em[j + 1] - em[j])
    return float((1 - a) * (1 - b) * z[i, j] + a * (1 - b) * z[i + 1, j] + (1 - a) * b * z[i, j + 1] + a * b * z[i + 1, j + 1])


R["surface_marks"] = {"S7_unit_rates": surface(MG7, ME7), "gas_x3": surface(3, 1), "electricity_x3": surface(1, 3), "both_x3": surface(3, 3),
                      "2027_then_electricity_follows": surface(MG7, min(MG7, 3.0)), "gas_2021_electricity_2027": surface(1, ME7)}

# ------------------------------------------------------------------ item 4: where the hidden share comes from
RULE = A.rule_high.to_numpy()
steps = {}
for label, values, official in (("crisis_exposure_vs_published", A.fpar90, OFF), ("crisis_exposure_vs_rule", A.fpar90, RULE),
                                ("2021_exposure_vs_published", A.p90_S0, OFF), ("2021_exposure_vs_rule", A.p90_S0, RULE),
                                ("2027_exposure_vs_published", A.p90_S7, OFF), ("2027_exposure_vs_rule", A.p90_S7, RULE)):
    high = top_quarter(values)
    steps[label] = {"high": int(high.sum()), "hidden": int((high & ~official).sum()), "hidden_share": float((high & ~official).sum() / high.sum())}
both = REF_HIGH & ~OFF & ~RULE
steps["hidden_under_both"] = int(both.sum())
steps["hidden_published_only"] = int((REF_HIGH & ~OFF & RULE).sum())
steps["hidden_rule_only"] = int((REF_HIGH & OFF & ~RULE).sum())
steps["rule_vs_published_top_quarter_jaccard"] = jaccard(RULE, OFF)
A["cls"] = np.select([both, REF_HIGH & ~OFF & RULE, REF_HIGH & OFF], ["hidden_both", "hidden_published_only", "visible"], "other")
prof = A.groupby("cls").agg(n=("cls", "size"), low_band_share=("rule_low_band_share", "mean"), income_p10=("income_p10", "mean"),
                            income_mean=("income_mean", "mean"), floor_area=("floor_area", "mean"),
                            electric_heating=("electric_heating_share", "mean"), p90_S0=("p90_S0", "mean"))
prof.to_csv(OUT / "hidden_breakdown_profiles.csv")
steps["profiles"] = prof.to_dict("index")
cross = {}
for g, mask in (("hidden", REF_HID), ("visible", REF_HIGH & OFF), ("comparison", ~REF_HIGH & ~OFF)):
    cross[g] = {s: float((A.loc[mask, "p90_" + s] >= .10).mean()) for s in ("S0", "S1", "S2", "S3", "S6c", "S7")}
steps["areas_at_10pct"] = cross
R["hidden_breakdown"] = steps


# ------------------------------------------------------------------ item 6: a three-quantity rule, tested on every authority
def replaced(base, stress):
    k = int(np.ceil(len(base) / 4))
    return 1 - len(np.intersect1d(np.argsort(-base, kind="stable")[:k], np.argsort(-stress, kind="stable")[:k])) / k


def predicted_replaced(r, q=.25):
    """Share of the top quarter replaced when baseline and stressed log burdens are bivariate normal with correlation r."""
    r = min(max(r, -.999999), .999999)
    c = norm.ppf(1 - q)
    both_top = multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([-c, -c])
    return float(1 - both_top / q)


rows = []
stresses = {"electricity_x3": (1, 3), "gas_x3": (3, 1), "cap_2027": (MG7, ME7)}
for lad, idx in A.groupby("ladcd").indices.items():
    if len(idx) < 20:
        continue
    g = A.iloc[idx]
    gg, ee, ff = G[idx], E[idx], F[idx]
    b = np.log(gg + ee + ff)
    row = {"ladcd": lad, "ladnm": g.ladnm.iloc[0], "region": g.region.iloc[0], "n": len(g), "baseline_spread": b.std(ddof=1),
           "electric_heating_share": float(np.average(g.electric_heating_share, weights=g.core_properties))}
    for name, (mg, me) in stresses.items():
        d = np.log(mg * gg + me * ee + ff) - b
        sb, sd, cov = b.std(ddof=1), d.std(ddof=1), np.cov(b, d)[0, 1]
        r = (sb ** 2 + cov) / (sb * np.sqrt(sb ** 2 + sd ** 2 + 2 * cov))
        row.update({f"{name}_response_spread": sd, f"{name}_corr_baseline_response": cov / (sb * sd),
                    f"{name}_rank_agreement": r, f"{name}_predicted": predicted_replaced(r),
                    f"{name}_observed": replaced(gg + ee + ff, mg * gg + me * ee + ff)})
    rows.append(row)
rule = pd.DataFrame(rows)
rule.to_csv(OUT / "rule_validation_authorities.csv", index=False)
val = {"authorities": len(rule)}
for name in stresses:
    p, o = rule[name + "_predicted"], rule[name + "_observed"]
    val[name] = {"mean_predicted": float(p.mean()), "mean_observed": float(o.mean()), "pearson": float(pearsonr(p, o)[0]),
                 "spearman": float(spearmanr(p, o).statistic), "mean_abs_error": float((p - o).abs().mean()),
                 "r2_about_identity": float(1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum())}
pp = pd.concat([rule[n + "_predicted"] for n in stresses]); oo = pd.concat([rule[n + "_observed"] for n in stresses])
val["pooled"] = {"pearson": float(pearsonr(pp, oo)[0]), "mean_abs_error": float((pp - oo).abs().mean()),
                 "r2_about_identity": float(1 - ((oo - pp) ** 2).sum() / ((oo - oo.mean()) ** 2).sum()), "n": int(len(pp))}
# Sampling noise floor: a top quarter of k areas can only change in steps of 1/k.
val["median_top_quarter_size"] = float(np.ceil(rule.n / 4).median())
R["rule_validation"] = val

# What sets baseline burden: exact split of log burden into income, floor area and cost per square metre.
lb = np.log(A.p90_S0); parts = {"income": -np.log(A.income_p10), "floor_area": np.log(A.floor_area), "cost_per_m2": np.log(A.c0 / A.floor_area)}
dem = lambda s: s - s.groupby(LAD).transform("mean")
tot = dem(lb)
R["baseline_split_approx"] = {k: float((dem(v) * tot).sum() / (tot ** 2).sum()) for k, v in parts.items()}

# ------------------------------------------------------------------ turnover on the 2021 basis (main-text Fig. 3a)
# Share of each authority's most exposed quarter that a price move replaces, relative to its 2021 ranking.
# Mean across authorities with at least 20 assessable neighbourhoods: the measure of main-text Fig. 5.
rho21 = np.unique(np.round(np.concatenate([np.geomspace(.2, 6, 81), [1.0, 1 / 3, 1.5, 2.0, 3.0, ME7 / MG7, ME7, 1.5 * ME7 / MG7,
                                                                  STATES["S3"][1] / STATES["S3"][0]]]), 5))
marks21 = {"gas_only_x3": (3.0, 1.0), **MARKS}
per21 = {k: [] for k in SPECS}
per21_marks = {k: {m: [] for m in marks21} for k in SPECS}
pooled_marks = {m: [0, 0] for m in marks21}
pooled_n, pooled_d = np.zeros(len(rho21)), np.zeros(len(rho21))
for _, idx in A.groupby("ladcd").indices.items():
    if len(idx) < 20:
        continue
    k = int(np.ceil(len(idx) / 4))
    for name, (g0, e0, f0) in SPECS.items():
        gg, ee, ff = g0[idx], e0[idx], f0[idx]
        ref = set(np.argsort(-(gg + ee + ff), kind="stable")[:k])
        row = []
        for i, r in enumerate(rho21):
            mg, me = mult(r)
            new = k - len(ref & set(np.argsort(-(mg * gg + me * ee + ff), kind="stable")[:k])); row.append(new / k)
            if name == "primary":
                pooled_n[i] += new; pooled_d[i] += k
        per21[name].append(row)
        for m, (mg, me) in marks21.items():
            new = k - len(ref & set(np.argsort(-(mg * gg + me * ee + ff), kind="stable")[:k]))
            per21_marks[name][m].append(new / k)
            if name == "primary":
                pooled_marks[m][0] += new; pooled_marks[m][1] += k
c21 = pd.DataFrame({"rho": rho21, "mean": np.mean(per21["primary"], axis=0), "q25": np.percentile(per21["primary"], 25, axis=0),
                    "q75": np.percentile(per21["primary"], 75, axis=0), "pooled": pooled_n / pooled_d,
                    **{k: np.mean(v, axis=0) for k, v in per21.items() if k != "primary"}})
c21.to_csv(OUT / "turnover_2021_basis.csv", index=False)
R["turnover_2021"] = {m: {"rho": me / mg, "mean": float(np.mean(per21_marks["primary"][m])),
                          "q25": float(np.percentile(per21_marks["primary"][m], 25)), "q75": float(np.percentile(per21_marks["primary"][m], 75)),
                          "pooled": pooled_marks[m][0] / pooled_marks[m][1],
                          **{k: float(np.mean(per21_marks[k][m])) for k in SPECS if k != "primary"}}
                      for m, (mg, me) in marks21.items()}
R["turnover_2021_authorities"] = len(per21["primary"])
(OUT / "v1_results.json").write_text(json.dumps(R, indent=1, default=float))
A[["lsoa21cd", "ladcd", "region", "burden_gas_s0", "burden_electricity_s0", "burden_fixed_s0", "income_p10", "official_high", "rule_high",
   "reference_high", "reference_hidden"]].assign(hidden_2027=HID7_UNIT, hidden_elec3=hidden(burden(1, 3)),
                                                  hidden_rho_1p73=hidden(burden(1, ME7))).to_csv(OUT / "area_classes.csv", index=False)
print(json.dumps(R, indent=1, default=float))
