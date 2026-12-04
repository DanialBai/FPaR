"""Four price cases: where each price state lies, how many homes it burdens and how far it changes today's list.

Usage:  python -I cases_analysis.py <restated release> <output folder> [electrification results folder]

Neighbourhood aggregates of the restated release, on the conventions of v1_analysis.py: the mean lower-end burden of a
neighbourhood at unit-price multipliers (m_g, m_e), with standing charges at their 2021 level, is m_g*G + m_e*E + F.

Cases. A price state is in case 1 (both low), 2 (both high), 3 (high gas, low electricity) or 4 (low gas, high
electricity) according to whether its gas multiplier exceeds GAS_LINE and its electricity multiplier ELECTRICITY_LINE.
The lines are for display; they are chosen so that every dated state lies in case 1 or 2.

Lists. An authority's list is its most exposed quarter of neighbourhoods (ceil(n/4), authorities with at least 20
assessable neighbourhoods). "Today's list" is the list at the unit rates of the January-March 2027 cap. The share
replaced is the share of a state's list that is not on the reference list, averaged across authorities.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ELEC = Path(sys.argv[3]) if len(sys.argv) > 3 else None
OUT.mkdir(parents=True, exist_ok=True)
# Each line lies midway between the highest multiplier of the seven dated tariffs outside the crises and the lowest
# multiplier of the crisis tariffs and stylised states on the high side: gas (2.39 + 3.00) / 2, electricity (1.51 + 1.73) / 2.
GAS_LINE, ELECTRICITY_LINE = 2.7, 1.6
R = {"gas_line": GAS_LINE, "electricity_line": ELECTRICITY_LINE}

f = pd.read_parquet(DATA / "primary/neighbourhood-aggregates.parquet")
x = pd.read_parquet(DATA / "extension/neighbourhood-extension.parquet")
f = f.merge(x[[c for c in x.columns if c not in f.columns or c == "lsoa21cd"]], on="lsoa21cd", validate="one_to_one")
f["assessable"] = f["assessable"].fillna(False).astype(bool)
CORE = float(f.core_properties.sum())
A = f[f.assessable].copy().reset_index(drop=True)
G, E = A.burden_gas_s0.to_numpy(float), A.burden_electricity_s0.to_numpy(float)
F = A.burden_fixed_s0.fillna(0).to_numpy(float)
W = A.core_properties.to_numpy(float)
GROUPS = [g.index.to_numpy() for _, g in A.groupby("ladcd") if len(g) >= 20]
R["authorities"] = len(GROUPS)

t = pd.read_csv(DATA / "extension/england-reference-tariff.csv").pivot(index="scenario_id", columns="fuel",
                                                                     values="unit_rate_p_per_kwh_inc_vat")
ratio = t / t.loc["S0"]
ST = {s: (float(ratio.loc[s, "gas"]), float(ratio.loc[s, "electricity"])) for s in ratio.index}
MG7, ME7 = ST["S7"]


def case(mg, me):
    return 1 + (mg > GAS_LINE) + 2 * (me > ELECTRICITY_LINE) if not (mg > GAS_LINE and me > ELECTRICITY_LINE) else 2


def case_of(mg, me):
    high_g, high_e = mg > GAS_LINE, me > ELECTRICITY_LINE
    return {(False, False): 1, (True, True): 2, (True, False): 3, (False, True): 4}[(high_g, high_e)]


def burden(mg, me):
    return mg * G + me * E + F


def lists(values):
    on = np.zeros(len(A), bool)
    for i in GROUPS:
        k = int(np.ceil(len(i) / 4))
        on[i[np.argsort(-values[i], kind="stable")[:k]]] = True
    return on


def replaced(reference, new):
    """Share of the list `new` that is not on the list `reference`; mean and quartiles across authorities, and pooled."""
    v = np.array([1 - (reference[i] & new[i]).sum() / new[i].sum() for i in GROUPS])
    return {"mean": float(v.mean()), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
            "pooled": float((new & ~reference).sum() / new.sum())}


R["dated_states"] = {s: {"gas": g, "electricity": e, "relative_price_move": e / g, "case": case_of(g, e),
                         "price_ratio": float(t.loc[s, "electricity"] / t.loc[s, "gas"]),
                         "homes_high": float(f["above10_" + s].sum() / CORE) if "above10_" + s in f else None}
                     for s, (g, e) in ST.items()}
outside = [s for s, d in R["dated_states"].items() if d["case"] not in (1, 2)]
if outside:
    raise ValueError(f"Dated states outside cases 1 and 2: {outside}")

elec_reach = {}
if ELEC is not None and (ELEC / "manifest.json").is_file():
    elec_reach = json.loads((ELEC / "manifest.json").read_text())["reach"]["0.00|2.8"]
POINTS = {  # key: label, gas, electricity, dated, reach
    "s0": ("2021", 1.0, 1.0, True, R["dated_states"]["S0"]["homes_high"]),
    "s6b": ("Apr-Jun 2026", *ST["S6b"], True, R["dated_states"]["S6b"]["homes_high"]),
    "s6d": ("Oct-Dec 2026", *ST["S6d"], True, R["dated_states"]["S6d"]["homes_high"]),
    "s4": ("Late 2022, guarantee", *ST["S4"], True, R["dated_states"]["S4"]["homes_high"]),
    "s3": ("Late 2022, unmitigated", *ST["S3"], True, R["dated_states"]["S3"]["homes_high"]),
    "s7": ("2027 cap", MG7, ME7, True, R["dated_states"]["S7"]["homes_high"]),
    "gas3": ("Gas x3 only", 3.0, 1.0, False, float(f.above10_gas_3x.sum() / CORE)),
    "gasback": ("Gas at 2021, electricity at 2027", 1.0, ME7, False, elec_reach.get("gas_S0_electricity_S7")),
    "elec3": ("Electricity x3 only", 1.0, 3.0, False, float(f.above10_electricity_3x.sum() / CORE)),
}
L21, L27 = lists(burden(1, 1)), lists(burden(MG7, ME7))
pts = {}
point_lists = {}
for k, (label, mg, me, dated, reach) in POINTS.items():
    L = lists(burden(mg, me))
    point_lists[k] = L
    pts[k] = {"label": label, "gas": mg, "electricity": me, "dated": dated, "case": case_of(mg, me), "homes_high": reach,
              "relative_price_move": me / mg, "replaced_since_2021": replaced(L21, L), "today_list_replaced": replaced(L27, L)}
R["points"] = pts
R["single_fuel_turnover"] = replaced(point_lists["gas3"], point_lists["elec3"])
R["today_list_size"] = int(L27.sum())
low = [d for d in R["dated_states"].values() if d["case"] == 1]
high = [d for d in R["dated_states"].values() if d["case"] == 2]
R["line_rule"] = {"gas_low_max": max(d["gas"] for d in low), "gas_high_min": min([d["gas"] for d in high] + [3.0]),
                  "electricity_low_max": max(d["electricity"] for d in low),
                  "electricity_high_min": min([d["electricity"] for d in high] + [ME7, 3.0])}
R["line_rule"]["gas_midpoint"] = (R["line_rule"]["gas_low_max"] + R["line_rule"]["gas_high_min"]) / 2
R["line_rule"]["electricity_midpoint"] = (R["line_rule"]["electricity_low_max"] + R["line_rule"]["electricity_high_min"]) / 2

# Today's list along the relative price move: one fuel at its 2021 rate, the other multiplied (as in v1_analysis.py).
rhos = np.unique(np.round(np.concatenate([np.geomspace(.2, 6, 69), [1.0, ME7 / MG7, 1 / 3, 3.0, ME7]]), 4))
rows = []
for rho in rhos:
    mg, me = (1.0, rho) if rho >= 1 else (1.0 / rho, 1.0)
    r = replaced(L27, lists(burden(mg, me)))
    rows.append({"rho": rho, **{"today_" + k: v for k, v in r.items()}, "since_2021": replaced(L21, lists(burden(mg, me)))["mean"]})
pd.DataFrame(rows).to_csv(OUT / "today_list_by_rho.csv", index=False)

(OUT / "cases_results.json").write_text(json.dumps(R, indent=1))
show = pd.DataFrame({k: {"case": d["case"], "gas": round(d["gas"], 2), "elec": round(d["electricity"], 2),
                         "homes_high": None if d["homes_high"] is None else round(100 * d["homes_high"], 1),
                         "since_2021": round(100 * d["replaced_since_2021"]["mean"], 1),
                         "today_mean": round(100 * d["today_list_replaced"]["mean"], 1),
                         "today_pooled": round(100 * d["today_list_replaced"]["pooled"], 1)} for k, d in pts.items()}).T
print(show.to_string())
print(pd.DataFrame(R["dated_states"]).T.round(3).to_string())
