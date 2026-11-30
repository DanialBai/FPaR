"""Headline quantities of the England analysis on the published and the restated cost bases.

    python restated_analysis.py <FPaR/england/data> <results dir with neighbourhood-restated.parquet> <out dir>

Bases: primary (published), restated (property-level, standing charges replaced), unit (property-level unit-rate factors),
approx (one factor per fuel, the v1 approximation). Definitions follow v1_analysis.py: local top quarters within each
authority over assessable neighbourhoods, hidden = top quarter of exposure and not in the official top quarter, turnover =
share of an authority's top quarter replaced (authorities with at least 20 assessable neighbourhoods).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

DATA, RES, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

f = pd.read_parquet(DATA / "primary/neighbourhood-aggregates.parquet")
x = pd.read_parquet(DATA / "extension/neighbourhood-extension.parquet")
f = f.merge(x[[c for c in x.columns if c not in f.columns or c == "lsoa21cd"]], on="lsoa21cd", validate="one_to_one")
o = pd.read_csv(DATA / "derived/official-rule-neighbourhoods.csv")
f = f.merge(o[["lsoa21cd", "region", "official_high", "rule_rate", "rule_high"]], on="lsoa21cd", validate="one_to_one")
r = pd.read_parquet(RES / "neighbourhood-restated.parquet")
f = f.merge(r.drop(columns=["ladcd"]), on="lsoa21cd", how="left", validate="one_to_one", suffixes=("", "_r"))
for c in ("reference_high", "reference_hidden", "official_high", "rule_high", "assessable"):
    f[c] = f[c].fillna(False).astype(bool)
A = f[f.assessable].copy().reset_index(drop=True)
LAD = A.ladcd
OFF = A.official_high.to_numpy()
t = pd.read_csv(DATA / "extension/england-reference-tariff.csv").pivot(index="scenario_id", columns="fuel",
                                                                     values="unit_rate_p_per_kwh_inc_vat")
MG7, ME7 = float(t.loc["S7", "gas"] / t.loc["S0", "gas"]), float(t.loc["S7", "electricity"] / t.loc["S0", "electricity"])
KG, KE = float(t.loc["S0", "gas"]) / 3.48, float(t.loc["S0", "electricity"]) / 13.19


def top_quarter(values, frame=A):
    s = pd.Series(np.asarray(values, float), index=frame.index)
    return (s >= s.groupby(frame.ladcd).transform("quantile", q=.75)).to_numpy()


def hidden(values, official=OFF):
    return top_quarter(values) & ~official


def entry(h, ref):
    return float((h & ~ref).sum() / h.sum())


def jaccard(a, b):
    return float((a & b).sum() / (a | b).sum())


def turnover(base, stress, min_n=20):
    shares = []
    for _, idx in A.groupby("ladcd").indices.items():
        if len(idx) < min_n:
            continue
        k = int(np.ceil(len(idx) / 4))
        b = np.argsort(-base[idx], kind="stable")[:k]
        s = np.argsort(-stress[idx], kind="stable")[:k]
        shares.append(1 - len(np.intersect1d(b, s)) / k)
    return float(np.mean(shares)), len(shares)


core_all = f.core_properties.fillna(0).sum()
R = {"multipliers_S7": {"gas": MG7, "electricity": ME7}, "approx_factors": {"gas": KG, "electricity": KE}}
bases = {}
for b in ("primary", "restated", "unit"):
    bases[b] = {"G": A[b + "__burden_gas_s0"].to_numpy(float), "E": A[b + "__burden_electricity_s0"].to_numpy(float),
                "F": A[b + "__burden_fixed_s0"].to_numpy(float), "fpar90": A[b + "__fpar90"].to_numpy(float),
                "S7": A[b + "__p90_S7"].to_numpy(float), "S0": A[b + "__p90_S0"].to_numpy(float)}
bases["approx"] = {"G": KG * A.burden_gas_s0.to_numpy(float), "E": KE * A.burden_electricity_s0.to_numpy(float),
                   "F": np.zeros(len(A)), "fpar90": None, "S7": None, "S0": None}

# Checks: the primary basis reproduces the published neighbourhood values and classes.
pb = bases["primary"]
R["checks"] = {"fpar90_max_abs": float(np.abs(pb["fpar90"] - A.fpar90).max()), "S0_max_abs": float(np.abs(pb["S0"] - A.p90_S0).max()),
               "reference_hidden_equal": bool((hidden(pb["fpar90"]) == A.reference_hidden.to_numpy()).all()),
               "rule_high_equal": bool((A.assessable & A.primary__rule_rate.ge(A.groupby("ladcd").primary__rule_rate.transform("quantile", q=.75))
                                        ).to_numpy().__eq__(A.rule_high.to_numpy()).all()),
               "primary_rule_rate_max_abs": float(np.abs(A.primary__rule_rate - A.rule_rate).max())}

rows = {}
for b, v in bases.items():
    G, E, F = v["G"], v["E"], v["F"]
    out = {}
    base0 = G + E + F
    out["electricity_share_of_cost_median"] = float(np.median(E / base0))
    out["electricity_share_excl_fixed_median"] = float(np.median(E / (G + E)))
    out["fixed_share_median"] = float(np.median(F / base0))
    stress = {"gas_x3": 3 * G + E + F, "electricity_x3": G + 3 * E + F, "cap_2027_unit": MG7 * G + ME7 * E + F}
    if v["S7"] is not None:
        stress["cap_2027_complete"] = v["S7"]
    for name, s in stress.items():
        out["turnover_2021__" + name], out["turnover_authorities"] = turnover(base0, s)
    if v["fpar90"] is not None:
        ref_high = top_quarter(v["fpar90"])
        ref_hid = ref_high & ~OFF
        out["reference_high"] = int(ref_high.sum())
        out["reference_hidden"] = int(ref_hid.sum())
        out["hidden_share_crisis_vs_published"] = float(ref_hid.sum() / ref_high.sum())
        rule_rate = A[(b if b != "unit" else "primary") + "__rule_rate"]
        rule_high = (rule_rate >= rule_rate.groupby(LAD).transform("quantile", q=.75)).to_numpy()
        out["hidden_share_crisis_vs_rule"] = float((ref_high & ~rule_high).sum() / ref_high.sum())
        out["jaccard_reference_hidden_with_primary"] = jaccard(ref_hid, hidden(pb["fpar90"]))
        for name, s in (("electricity_x3", A[b + "__p90_electricity_3x"]), ("gas_x3", A[b + "__p90_gas_3x"]), ("S7", A[b + "__p90_S7"])):
            h = hidden(s)
            out["entry_vs_reference__" + name] = entry(h, ref_hid)
            out["hidden_count__" + name] = int(h.sum())
        h7 = hidden(v["S7"])
        out["hidden_share_S7"] = float(h7.sum() / top_quarter(v["S7"]).sum())
        out["jaccard_S7_hidden_with_primary"] = jaccard(h7, hidden(pb["S7"]))
        out["jaccard_S0_hidden_with_primary"] = jaccard(hidden(v["S0"]), hidden(pb["S0"]))
        out["jaccard_S7_hidden_with_own_crisis_reference"] = jaccard(h7, ref_hid)
        # entrants under electricity-only tripling: housing profile
        he = hidden(A[b + "__p90_electricity_3x"])
        ent = he & ~ref_hid
        out["electricity_x3_entrants_flat_share"] = float(A.loc[ent, "flat_share"].mean())
        out["electricity_x3_entrants_electric_heating"] = float(A.loc[ent, "electric_heating_share"].mean())
        out["reference_hidden_electric_heating"] = float(A.loc[ref_hid, "electric_heating_share"].mean())
        # national reach (all neighbourhoods with core properties)
        for s in ("S0", "S3", "S4", "S6c", "S7", "gas_3x", "electricity_3x"):
            out["reach__" + s] = float(f[b + "__above10_" + s].sum() / core_all)
        for u in ("105", "110", "115", "120", "125"):
            out["reach_S7_u" + u] = float(f[f"{b}__above10_S7_u{u}"].sum() / core_all)
        if b != "unit":
            for kind in ("rm", "am"):
                hk = hidden(A[f"{b}__{kind}_mean_S7"])
                out[kind + "_jaccard_S7_hidden_with_p10"] = jaccard(hk, h7)
                out[kind + "_hidden_share_S7"] = float(hk.sum() / top_quarter(A[f"{b}__{kind}_mean_S7"]).sum())
                out[kind + "_reach_S7"] = float(f[f"{b}__{kind}_above10_S7"].sum() / core_all)
                out[kind + "_reach_S0"] = float(f[f"{b}__{kind}_above10_S0"].sum() / core_all)
                out[kind + "_rank_rho_S7_with_p10"] = float(spearmanr(A[f"{b}__{kind}_mean_S7"], v["S7"]).statistic)
            # official rule on the same costs, England rate weighted by official household counts
            have = f[f[b + "__rule_rate"].notna() & f.fuel_poverty_households.gt(0)]
            out["rule_rate_england"] = float(np.average(have[b + "__rule_rate"], weights=have.fuel_poverty_households))
            out["rule_pearson_with_official"] = float(pearsonr(have[b + "__rule_rate"], have.official_fuel_poverty_rate)[0])
    rows[b] = out
R["bases"] = rows

# By fuel and electric system, from the national property tabulations.
tab = pd.read_csv(RES / "national-tabulations.csv")
piv = tab.pivot_table(index=["basis", "dimension", "value"], columns="metric", values="number", aggfunc="sum")
fuel = pd.DataFrame({s: piv["above10_" + s] / piv.properties for s in ("S0", "S3", "S7", "gas_3x", "electricity_3x")})
fuel["properties"] = piv.properties
fuel["u110_S7"] = piv["above10_S7_u110"] / piv.properties
fuel["u120_S7"] = piv["above10_S7_u120"] / piv.properties
fuel.to_csv(OUT / "reach_by_fuel_system_tariff.csv")
R["reach_by_group"] = {f"{k[0]}|{k[1]}|{k[2]}": {c: float(v) for c, v in row.items()} for k, row in fuel.iterrows()}

(OUT / "restated_results.json").write_text(json.dumps(R, indent=1, default=float))
table = pd.DataFrame(rows).T
table.T.to_csv(OUT / "restated_headlines.csv")
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)
print(json.dumps(R["checks"], indent=1))
print(table.T.to_string())
print(fuel.round(3).to_string())
