"""[Restated basis, 3 December 2026: mean lower-end burden is m_g * G + m_e * E + F, with F the standing-charge part (burden_fixed_s0), as in v1_analysis.py.]

v4 additions for the England manuscript: four price regimes and the existing electric-heating gradient.

Usage:  python3 v4_analysis.py /path/to/FPaR/england/data  out_dir

Reads only data files of the public FPaR release (github.com/DanialBai/FPaR, folder england/data), on the same
basis as v1_analysis.py: neighbourhood (LSOA) aggregates, unit rates varied with standing charges at their 2021
level, so that mean lower-end burden is  B_l(m_g, m_e) = m_g * G_l + m_e * E_l.

Nothing here changes the housing stock. Neighbourhoods are grouped by the share of their homes whose main
heating fuel is electricity today, and each group is followed through the price regimes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
R = {}

f = pd.read_parquet(DATA / "primary/neighbourhood-aggregates.parquet")
x = pd.read_parquet(DATA / "extension/neighbourhood-extension.parquet")
f = f.merge(x[[c for c in x.columns if c not in f.columns or c == "lsoa21cd"]], on="lsoa21cd", validate="one_to_one")
o = pd.read_csv(DATA / "derived/official-rule-neighbourhoods.csv")
f = f.merge(o[["lsoa21cd", "region", "official_high", "rule_rate", "rule_high", "rule_low_band_share"]], on="lsoa21cd",
            validate="one_to_one")
for c in ("reference_high", "reference_hidden", "official_high", "rule_high", "assessable"):
    f[c] = f[c].fillna(False).astype(bool)
A = f[f.assessable].copy().reset_index(drop=True)
G, E = A.burden_gas_s0.to_numpy(float), A.burden_electricity_s0.to_numpy(float)
F = A.burden_fixed_s0.fillna(0).to_numpy(float) if "burden_fixed_s0" in A else np.zeros(len(A))
W = A.core_properties.to_numpy(float)
LAD = A.ladcd
OFF, RULE, REF = A.official_high.to_numpy(), A.rule_high.to_numpy(), A.reference_high.to_numpy()
Q10 = A.income_p10.to_numpy(float)

t = pd.read_csv(DATA / "extension/england-reference-tariff.csv").pivot(index="scenario_id", columns="fuel",
                                                                     values="unit_rate_p_per_kwh_inc_vat")
ratio = t / t.loc["S0"]
ST = {s: (float(ratio.loc[s, "gas"]), float(ratio.loc[s, "electricity"])) for s in ratio.index}
MG7, ME7 = ST["S7"]
APPLIANCE = 2500.0 * float(t.loc["S0", "electricity"]) / 100 / Q10  # same check as v1: 2,500 kWh a year per home

# ------------------------------------------------------------------ the regimes
# key: (label, gas multiple, electricity multiple, regime, published home-count column or None)
REGIMES = {
    "s0": ("2021", 1.0, 1.0, "low_low", "S0"),
    "s6b": ("Apr-Jun 2026", *ST["S6b"], "low_low", "S6b"),
    "s7": ("2027 cap", MG7, ME7, "high_high", "S7"),
    "s3": ("Late 2022, unmitigated", *ST["S3"], "high_high", "S3"),
    "gas3": ("Gas x3 only", 3.0, 1.0, "high_low", "gas_3x"),
    "gasback": ("Gas at 2021, electricity at 2027", 1.0, ME7, "low_high", None),
    "elec3": ("Electricity x3 only", 1.0, 3.0, "low_high", "electricity_3x"),
}


def burden(mg, me, app=0):
    return mg * G + me * (E + app * APPLIANCE) + F


def top_quarter(values):
    s = pd.Series(np.asarray(values, float), index=A.index)
    return (s >= s.groupby(LAD).transform("quantile", q=.75)).to_numpy()


# Home-level share at high burden over the unit-price plane (standing charges at 2021), as in main-text Fig. 1a.
surf = pd.read_csv(DATA / "extension/price-surface-by-region.csv")
s0 = surf[surf.standing_increment.eq(0)].groupby(["gas_multiplier", "electricity_multiplier"]).high_burden_properties.sum().unstack()
CORE = float(f.core_properties.sum())
gm, em, z = s0.index.to_numpy(float), s0.columns.to_numpy(float), s0.to_numpy(float) / CORE
s0.div(CORE).to_csv(OUT / "price_surface_england.csv")


def surface(mg, me):
    mg, me = np.clip(mg, gm[0], gm[-1]), np.clip(me, em[0], em[-1])
    i = min(np.searchsorted(gm, mg, "right") - 1, len(gm) - 2)
    j = min(np.searchsorted(em, me, "right") - 1, len(em) - 2)
    u, v = (mg - gm[i]) / (gm[i + 1] - gm[i]), (me - em[j]) / (em[j + 1] - em[j])
    return float((1 - u) * (1 - v) * z[i, j] + u * (1 - v) * z[i + 1, j] + (1 - u) * v * z[i, j + 1] + u * v * z[i + 1, j + 1])


def turnover(mg, me, app=0):
    """Share of each authority's most exposed quarter outside its 2021 quarter; mean over authorities with >= 20 areas."""
    out = []
    for _, g in A.groupby("ladcd"):
        if len(g) < 20:
            continue
        i = g.index.to_numpy()
        b0, b1 = burden(1, 1, app)[i], burden(mg, me, app)[i]
        k = int(np.ceil(len(i) / 4))
        out.append(1 - len(np.intersect1d(np.argsort(-b0, kind="stable")[:k], np.argsort(-b1, kind="stable")[:k])) / k)
    return float(np.mean(out)), len(out)


T21 = top_quarter(burden(1, 1))
reg = {}
for k, (label, mg, me, regime, col) in REGIMES.items():
    b = burden(mg, me)
    tv, n_auth = turnover(mg, me)
    reg[k] = {"label": label, "regime": regime, "gas": mg, "electricity": me, "rho": me / mg,
              "homes_high_unit_surface": surface(mg, me),
              "homes_high_published": None if col is None else float(f["above10_" + col].sum() / CORE),
              "areas_mean_burden_ge10": float((b >= .10).mean()),
              "turnover_vs_2021": tv, "turnover_vs_2021_appliances": turnover(mg, me, 1)[0],
              "turnover_vs_crisis_map": float((top_quarter(b) & ~REF).sum() / top_quarter(b).sum())}
R["regimes"] = reg
R["authorities"] = n_auth

# Turnover over the whole unit-price plane (for the figure): depends on rho only.
rhos = np.unique(np.round(np.geomspace(.2, 6, 61), 4))
pd.DataFrame({"rho": rhos, "turnover": [turnover(1, r)[0] if r >= 1 else turnover(1 / r, 1)[0] for r in rhos]}).to_csv(
    OUT / "turnover_by_rho.csv", index=False)

# ------------------------------------------------------------------ the existing electric-heating gradient
EH = A.electric_heating_share.to_numpy(float)
EDGES, NAMES = [-.01, .05, .15, .30, .60, 1.0], ["<5", "5-15", "15-30", "30-60", ">60"]
A["eh_group"] = pd.cut(EH, EDGES, labels=NAMES)


def wmean(col, m):
    v = A[col].to_numpy(float)
    ok = m & np.isfinite(v)
    return float(np.average(v[ok], weights=W[ok]))


def describe(m):
    d = {"neighbourhoods": int(m.sum()), "homes": float(W[m].sum()), "electric_heating_share": wmean("electric_heating_share", m),
         "flat_share": wmean("flat_share", m), "income_p10": wmean("income_p10", m), "income_mean": wmean("income_mean", m),
         "floor_area": wmean("floor_area", m), "electricity_cost_share_median": float(np.median((E / (G + E + F))[m])),
         "low_band_share": wmean("rule_low_band_share", m),
         "official_top_quarter": float(OFF[m].mean()), "rule_top_quarter": float(RULE[m].mean()),
         "crisis_map": float(REF[m].mean()),
         "on_neither_map_given_2021_list": float((T21 & ~REF & ~OFF)[m].sum() / max(T21[m].sum(), 1))}
    for k, (label, mg, me, regime, col) in REGIMES.items():
        b = burden(mg, me)
        d["list_" + k] = float(top_quarter(b)[m].mean())
        d["list_appliances_" + k] = float(top_quarter(burden(mg, me, 1))[m].mean())
        d["areas_ge10_" + k] = float((b[m] >= .10).mean())
        if col is not None:
            d["homes_high_" + k] = float(A["above10_" + col].to_numpy(float)[m].sum() / W[m].sum())
    return d


R["eh_groups"] = {n: describe((A.eh_group == n).to_numpy()) for n in NAMES}
R["eh_ge30"] = describe(EH >= .30)
R["eh_lt5"] = describe(EH < .05)
R["all"] = describe(np.ones(len(A), bool))
pd.DataFrame(R["eh_groups"]).T.to_csv(OUT / "electric_heating_groups.csv")

# Finer gradient for the figure: twenty equal-count groups by electric-heating share.
A["eh_q"] = pd.qcut(pd.Series(EH).rank(method="first"), 20, labels=False)
rows = []
for q, g in A.groupby("eh_q"):
    m = (A.eh_q == q).to_numpy()
    row = {"q": int(q), "electric_heating_share": float(np.average(EH[m], weights=W[m]))}
    for k, (label, mg, me, regime, col) in REGIMES.items():
        row["list_" + k] = float(top_quarter(burden(mg, me))[m].mean())
    row["list_crisis"] = float(REF[m].mean()); row["official"] = float(OFF[m].mean())
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "electric_heating_gradient.csv", index=False)

# ------------------------------------------------------------------ who a gas-led crisis moves off the list
T7 = top_quarter(burden(MG7, ME7))
sets = {"left_at_cap": T21 & ~T7, "joined_at_cap": T7 & ~T21, "stayed_at_cap": T21 & T7,
        "list2021_on_neither_map": T21 & ~REF & ~OFF, "list2021": T21, "crisis_map": REF}
R["sets"] = {k: {**describe(m), "areas_ge10_cap_full_tariff": float((A.p90_S7.to_numpy(float)[m] >= .10).mean())} for k, m in sets.items()}

# Fig. 2a (comment): why the hidden list of the crisis map and of the 2027 cap differ at the margin.
HID_REF, HID7 = A.reference_hidden.to_numpy(), top_quarter(A.p90_S7) & ~OFF
cut = lambda v: pd.Series(np.asarray(v, float)).groupby(LAD.to_numpy()).transform("quantile", q=.75).to_numpy()
r_crisis, r_cap = A.fpar90.to_numpy(float) / cut(A.fpar90), A.p90_S7.to_numpy(float) / cut(A.p90_S7)
new, dropped, same = HID7 & ~HID_REF, HID_REF & ~HID7, HID7 & HID_REF
R["fig2a_margin"] = {
    "new": int(new.sum()), "dropped": int(dropped.sum()), "same": int(same.sum()),
    "new_median_crisis_ratio": float(np.median(r_crisis[new])), "dropped_median_cap_ratio": float(np.median(r_cap[dropped])),
    "new_within_10pct_of_cutoff": float((r_crisis[new] >= .9).mean()), "dropped_within_10pct_of_cutoff": float((r_cap[dropped] >= .9).mean()),
    "new_electric_heating_share": wmean("electric_heating_share", new), "dropped_electric_heating_share": wmean("electric_heating_share", dropped),
    "same_electric_heating_share": wmean("electric_heating_share", same)}

# ------------------------------------------------------------------ authorities by their existing electric-heating share
rows = []
for lad, g in A.groupby("ladcd"):
    if len(g) < 20:
        continue
    i = g.index.to_numpy(); k = int(np.ceil(len(i) / 4))
    row = {"ladcd": lad, "ladnm": g.ladnm.iloc[0], "electric_heating_share": float(np.average(EH[i], weights=W[i]))}
    b0 = burden(1, 1)[i]
    for key in ("s7", "s3", "gas3", "gasback", "elec3"):
        _, mg, me, _, _ = REGIMES[key]
        b1 = burden(mg, me)[i]
        row["turnover_" + key] = 1 - len(np.intersect1d(np.argsort(-b0, kind="stable")[:k], np.argsort(-b1, kind="stable")[:k])) / k
    rows.append(row)
auth = pd.DataFrame(rows)
auth["fifth"] = pd.qcut(auth.electric_heating_share, 5, labels=False)
auth.to_csv(OUT / "authorities_electric_heating.csv", index=False)
R["authority_fifths"] = {int(q): {"n": int(len(g)), "eh_min": float(g.electric_heating_share.min()), "eh_max": float(g.electric_heating_share.max()),
                                  **{c: float(g[c].mean()) for c in auth.columns if c.startswith("turnover_")}}
                         for q, g in auth.groupby("fifth")}
R["authority_spearman"] = {c: float(spearmanr(auth.electric_heating_share, auth[c]).statistic) for c in auth.columns if c.startswith("turnover_")}
R["authority_most_electric"] = auth.nlargest(6, "electric_heating_share")[["ladnm", "electric_heating_share"]].values.tolist()

(OUT / "v4_results.json").write_text(json.dumps(R, indent=1, default=float))
print(json.dumps(R, indent=1, default=float))
