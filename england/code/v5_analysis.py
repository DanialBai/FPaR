"""[Restated basis, 3 December 2026: mean lower-end burden is m_g * G + m_e * E + F, with F the standing-charge part (burden_fixed_s0), as in v1_analysis.py.]

v5 additions: the two crises compared directly, and the three-quantity rule at the dated price states.

Usage:  python3 v5_analysis.py /path/to/FPaR/england/data  out_dir

Same public data and conventions as v4_analysis.py (neighbourhood aggregates, unit rates varied with standing
charges at their 2021 level). Writes out_dir/v5_results.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm, pearsonr, spearmanr

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
R = {}
f = pd.read_parquet(DATA / "primary/neighbourhood-aggregates.parquet")
x = pd.read_parquet(DATA / "extension/neighbourhood-extension.parquet")
f = f.merge(x[[c for c in x.columns if c not in f.columns or c == "lsoa21cd"]], on="lsoa21cd", validate="one_to_one")
f["assessable"] = f["assessable"].fillna(False).astype(bool)
A = f[f.assessable].copy().reset_index(drop=True)
G, E = A.burden_gas_s0.to_numpy(float), A.burden_electricity_s0.to_numpy(float)
A["burden_fixed_s0"] = A.burden_fixed_s0.fillna(0) if "burden_fixed_s0" in A else 0.0
F = A.burden_fixed_s0.to_numpy(float)
W = A.core_properties.to_numpy(float)
EH = A.electric_heating_share.to_numpy(float)
t = pd.read_csv(DATA / "extension/england-reference-tariff.csv").pivot(index="scenario_id", columns="fuel",
                                                                     values="unit_rate_p_per_kwh_inc_vat")
ratio = t / t.loc["S0"]
ST = {s: (float(ratio.loc[s, "gas"]), float(ratio.loc[s, "electricity"])) for s in ratio.index}
R["price_states"] = {s: {"gas": g, "electricity": e, "tilt": e / g,
                         "price_ratio_per_kwh": float(t.loc[s, "electricity"] / t.loc[s, "gas"])} for s, (g, e) in ST.items()}


def burden(s):
    mg, me = ST[s]
    return mg * G + me * E + F


def lists(values):
    """Priority list: top quarter (ceil(n/4)) in each authority with >= 20 neighbourhoods; same convention as turnover."""
    on = np.zeros(len(A), bool)
    for _, g in A.groupby("ladcd"):
        if len(g) < 20:
            continue
        i = g.index.to_numpy()
        k = int(np.ceil(len(i) / 4))
        on[i[np.argsort(-values[i], kind="stable")[:k]]] = True
    return on


def replaced(a, b):
    """Mean over authorities of the share of list b that is not on list a."""
    out = []
    for _, g in A.groupby("ladcd"):
        if len(g) < 20:
            continue
        i = g.index.to_numpy()
        out.append(1 - (a[i] & b[i]).sum() / b[i].sum())
    return float(np.mean(out))


def wmean(col, m):
    v = A[col].to_numpy(float)
    ok = m & np.isfinite(v)
    return float(np.average(v[ok], weights=W[ok]))


def profile(m):
    return {"neighbourhoods": int(m.sum()), "electric_heating_share": wmean("electric_heating_share", m),
            "flat_share": wmean("flat_share", m), "income_p10": wmean("income_p10", m)}


L = {s: lists(burden(s)) for s in ("S0", "S3", "S4", "S6d", "S7")}
most = EH > .60
cmp = {}
for a, b in (("S3", "S7"), ("S4", "S7"), ("S6d", "S7"), ("S0", "S3"), ("S0", "S7")):
    cmp[f"{a}_to_{b}"] = {"list_replaced": replaced(L[a], L[b]),
                          "spearman": float(spearmanr(burden(a), burden(b)).statistic),
                          "left": profile(L[a] & ~L[b]), "joined": profile(~L[a] & L[b]), "on_both": int((L[a] & L[b]).sum())}
R["crisis_comparison"] = cmp
R["most_electric_on_list"] = {s: float(L[s][most].mean()) for s in L}
R["areas_mean_burden_ge10"] = {s: float((burden(s) >= .10).mean()) for s in L}
CORE = float(f.core_properties.sum())
R["homes_high"] = {s: float(f["above10_" + s].sum() / CORE) for s in ("S0", "S3", "S4", "S6d", "S7") if "above10_" + s in f}
R["homes_high_most_electric"] = {s: float(A["above10_" + s].to_numpy(float)[most].sum() / W[most].sum())
                                 for s in ("S0", "S3", "S4", "S6d", "S7") if "above10_" + s in A}
least = EH < .05
R["homes_high_least_electric"] = {s: float(A["above10_" + s].to_numpy(float)[least].sum() / W[least].sum())
                                  for s in ("S0", "S3", "S4", "S6d", "S7") if "above10_" + s in A}


# ------------------------------------------------------------------ the three-quantity rule at dated price states
def predicted_replaced(r, q=.25):
    r = min(max(r, -.999999), .999999)
    c = norm.ppf(1 - q)
    return float(1 - multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([-c, -c]) / q)


def obs_replaced(base, stress):
    k = int(np.ceil(len(base) / 4))
    return 1 - len(np.intersect1d(np.argsort(-base, kind="stable")[:k], np.argsort(-stress, kind="stable")[:k])) / k


stresses = {"electricity_x3": (1, 3), "gas_x3": (3, 1), "cap_2027": ST["S7"], "late_2022": ST["S3"], "guarantee_2022": ST["S4"],
            "apr_jun_2026": ST["S6b"]}
rows = []
for lad, g in A.groupby("ladcd"):
    if len(g) < 20:
        continue
    gg, ee, ff = (g[c].to_numpy(float) for c in ("burden_gas_s0", "burden_electricity_s0", "burden_fixed_s0"))
    b = np.log(gg + ee + ff)
    row = {"ladcd": lad, "n": len(g)}
    for name, (mg, me) in stresses.items():
        d = np.log(mg * gg + me * ee + ff) - b
        sb, sd, cov = b.std(ddof=1), d.std(ddof=1), np.cov(b, d)[0, 1]
        r = (sb ** 2 + cov) / (sb * np.sqrt(sb ** 2 + sd ** 2 + 2 * cov))
        row[name + "_predicted"] = predicted_replaced(r)
        row[name + "_observed"] = obs_replaced(gg + ee + ff, mg * gg + me * ee + ff)
    rows.append(row)
rule = pd.DataFrame(rows)
rule.to_csv(OUT / "v5_rule_dated_states.csv", index=False)
val = {"authorities": len(rule)}
for name in stresses:
    p, o = rule[name + "_predicted"], rule[name + "_observed"]
    val[name] = {"mean_predicted": float(p.mean()), "mean_observed": float(o.mean()), "pearson": float(pearsonr(p, o)[0]),
                 "mean_abs_error": float((p - o).abs().mean())}
R["rule_dated_states"] = val
(OUT / "v5_results.json").write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
