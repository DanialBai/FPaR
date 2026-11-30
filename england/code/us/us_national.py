"""United States whole-bill test at national scale, from the DOE LEAD Tool 2022 census-tract files.

Usage:
    python us_national.py build   TRACTS_DIR OUT_DIR [workers]   # one pass over the state files (AMI and FPL)
    python us_national.py analyse OUT_DIR [STATE_PRICES_CSV]     # housing systems, turnover, rule and summaries

LEAD gives, for every census tract and household group (income band x tenure x building age x building type x heating
fuel), the number of households, their income and their annual spending on electricity, gas and other fuels. Spending
is actual and covers the whole bill. Burden is (electricity + gas spending) / income of the lower-income households of
a tract; a neighbourhood is a census tract and a housing system is a county. Price changes multiply spending by fuel
with use held fixed, as in the England analysis.

This script extends pilot_maryland.py to the 50 states and the District of Columbia. Differences from the pilot:
tract codes are padded to 11 digits (state codes below 10 lose their leading zero in the files); renting is read from
TEN == "REN" (the pilot compared with "RENT", which never matches); the federal-poverty-level file gives a third
definition of the lower end; and results are reported by heating mix, by electricity share of the bill and by region.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

TAU = 0.10
MIN_HOUSEHOLDS, MIN_TRACTS = 30, 20
USE = ["FIP", "TEN-BLD", "TEN-HFL", "TEN", "UNITS", "FREQUENCY", "HINCP*UNITS", "ELEP*UNITS", "GASP*UNITS", "FULP*UNITS"]
SINGLE = ["1 DETACHED", "1 ATTACHED", "MOBILE_TRAILER", "OTHER_UNIT", "BOAT_RV_VAN"]
BANDS = {"below_30pct_ami": ("AMI", "AMI150", ["0-30%"]), "below_60pct_ami": ("AMI", "AMI150", ["0-30%", "30-60%"]),
         "below_poverty_line": ("FPL", "FPL150", ["0-100%"])}
PRIMARY = "below_30pct_ami"
STRESS = {"gas_x3": (3.0, 1.0), "electricity_x3": (1.0, 3.0)}
RHO = np.unique(np.round(np.concatenate([np.geomspace(.25, 4, 41), [1 / 3, .5, 1.0, 2.0, 3.0]]), 5))
REGION = {"Northeast": [9, 23, 25, 33, 34, 36, 42, 44, 50], "Midwest": [17, 18, 19, 20, 26, 27, 29, 31, 38, 39, 46, 55],
          "South": [1, 5, 10, 11, 12, 13, 21, 22, 24, 28, 37, 40, 45, 47, 48, 51, 54], "West": [2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56]}
REGION_OF = {f"{s:02d}": r for r, states in REGION.items() for s in states}


# ----------------------------------------------------------------------------------------------- build
def read(path, band_column):
    d = pd.read_csv(path, usecols=USE + [band_column], dtype={"FIP": str})
    d = d[d.UNITS.gt(0)].copy()
    d["FIP"] = d.FIP.str.zfill(11)
    d["hfl"] = d["TEN-HFL"].str.replace(r"^(OWNER|RENTER) ", "", regex=True)
    d["bld"] = d["TEN-BLD"].str.replace(r"^(OWNER|RENTER) ", "", regex=True)
    return d.rename(columns={"HINCP*UNITS": "Y", "ELEP*UNITS": "E", "GASP*UNITS": "G", "FULP*UNITS": "F"})


def wsum(frame, column):
    return (frame[column] * frame.UNITS).groupby(frame.FIP).sum()


def build_state(args):
    state, folder = args
    out = {"tracts": [], "reach": [], "mix": None}
    cache = {}
    for band, (kind, column, values) in BANDS.items():
        if kind not in cache:
            cache[kind] = read(Path(folder) / f"{state} {kind} Census Tracts 2022.csv", column)
        d = cache[kind]
        if out["mix"] is None:
            mix = d.groupby("hfl").UNITS.sum().rename("households").reset_index()
            mix["state"] = state
            out["mix"] = mix
        core = d[d.hfl.isin(["ELECTRICITY", "UTILITY GAS"])].copy()
        core["elec"] = core.hfl.eq("ELECTRICITY").astype(float)
        core["multi"] = (~core.bld.isin(SINGLE)).astype(float)
        core["mobile"] = core.bld.eq("MOBILE_TRAILER").astype(float)
        core["rent"] = core.TEN.eq("REN").astype(float)
        n = core.groupby("FIP").UNITS.sum()
        attributes = pd.DataFrame({"n": n, "elec": wsum(core, "elec") / n, "multi": wsum(core, "multi") / n,
                                   "mobile": wsum(core, "mobile") / n, "rent": wsum(core, "rent") / n,
                                   "all_households": d.groupby("FIP").UNITS.sum()})
        low = core[core[column].isin(values) & core.Y.gt(0)]
        t = low.groupby("FIP").agg(units=("UNITS", "sum"), E=("E", "sum"), G=("G", "sum"), Y=("Y", "sum"), F=("F", "sum"),
                                   rows=("UNITS", "size"), frequency=("FREQUENCY", "sum"))
        t = t.join(attributes, how="left").reset_index()
        t["band"], t["state"] = band, state
        out["tracts"].append(t)
        # Household groups by heating fuel: share at high burden at baseline and under each single-fuel stress.
        bg, be = low.G / low.Y, low.E / low.Y
        for fuel, mask in (("electric", low.elec.eq(1)), ("gas", low.elec.eq(0))):
            w = low.UNITS[mask]
            row = {"band": band, "state": state, "fuel": fuel, "households": float(w.sum()),
                   "baseline": float(w[(bg + be)[mask] >= TAU].sum())}
            for name, (mg, me) in STRESS.items():
                row[name] = float(w[(mg * bg + me * be)[mask] >= TAU].sum())
            row["electricity_spending"], row["gas_spending"] = float(low.E[mask].sum()), float(low.G[mask].sum())
            out["reach"].append(row)
    return out


def build(folder, out, workers):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    states = sorted(p.name.split(" ")[0] for p in Path(folder).glob("* AMI Census Tracts 2022.csv"))
    with Pool(workers) as pool:
        results = pool.map(build_state, [(s, folder) for s in states])
    tracts = pd.concat([t for r in results for t in r["tracts"]], ignore_index=True)
    tracts.to_parquet(out / "us_tract_table.parquet", index=False)
    pd.DataFrame([x for r in results for x in r["reach"]]).to_csv(out / "us_reach_by_fuel_state.csv", index=False)
    pd.concat([r["mix"] for r in results]).to_csv(out / "us_heating_mix_state.csv", index=False)
    print(f"states {len(states)}; tract rows {len(tracts)}; tracts {tracts.FIP.nunique()}")


# ----------------------------------------------------------------------------------------------- analyse
def top(x):
    k = int(np.ceil(len(x) / 4))
    return set(np.argsort(-x, kind="stable")[:k])


def replaced(base, stress):
    a, c = top(base), top(stress)
    return 1 - len(a & c) / len(a)


def rule(base, stress):
    """Bivariate-normal prediction of the replaced share from the correlation of log baseline and log stressed burden."""
    r = float(np.corrcoef(np.log(base), np.log(stress))[0, 1])
    r = min(max(r, -.999999), .999999)
    z = norm.ppf(.75)
    return float(1 - multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([-z, -z]) / .25)


def county_systems(t):
    rows, curves = [], []
    for county, g in t.groupby("county"):
        if len(g) < MIN_TRACTS:
            continue
        G, E = g.Gb.to_numpy(float), g.Eb.to_numpy(float)
        B = G + E
        share = float(np.average(g.elec, weights=g.n))
        row = {"county": county, "state_fips": county[:2], "region": REGION_OF.get(county[:2], "other"), "tracts": len(g),
               "households_core": float(g.n.sum()), "lower_income_households": float(g.units.sum()),
               "electric_heating_share": share,
               "electricity_cost_share_median": float(np.median(E / B)),
               "electricity_cost_share_spread": float(np.std(E / B, ddof=1)),
               "concentration": float(np.var(g.elec, ddof=1) / (share * (1 - share))) if 0 < share < 1 else np.nan,
               "baseline_spread": float(np.log(B).std(ddof=1)), "mean_burden": float(B.mean()),
               "corr_electric_multi_unit": float(np.corrcoef(g.elec, g.multi)[0, 1]) if g.elec.std() > 0 and g.multi.std() > 0 else np.nan,
               "corr_electric_low_income": float(np.corrcoef(g.elec, g.low_income)[0, 1]) if g.elec.std() > 0 else np.nan}
        for name, (mg, me) in STRESS.items():
            S = mg * G + me * E
            row[name] = replaced(B, S)
            row["rule_" + name] = rule(B, S)
            enter, stay = sorted(top(S) - top(B)), sorted(top(S) & top(B))
            for label, index in (("entering", enter), ("retained", stay)):
                for v in ("elec", "multi", "mobile", "rent", "low_income"):
                    row[f"{name}_{label}_{v}"] = float(g[v].iloc[index].mean()) if index else np.nan
        rows.append(row)
        curves.append([replaced(B, G + r * E) for r in RHO])
    return pd.DataFrame(rows), np.array(curves)


def grouped(s, column, edges, labels):
    s = s.assign(group=pd.cut(s[column], edges, labels=labels, include_lowest=True, right=False))
    q = lambda p: (lambda x: x.quantile(p))
    return s.groupby("group", observed=True).agg(
        systems=("county", "size"), share=(column, "mean"), electric_heating=("electric_heating_share", "mean"),
        electricity_cost_share=("electricity_cost_share_median", "mean"),
        gas_x3=("gas_x3", "mean"), gas_x3_q25=("gas_x3", q(.25)), gas_x3_q75=("gas_x3", q(.75)),
        electricity_x3=("electricity_x3", "mean"), electricity_x3_q25=("electricity_x3", q(.25)),
        electricity_x3_q75=("electricity_x3", q(.75)), rule_gas_x3=("rule_gas_x3", "mean"),
        rule_electricity_x3=("rule_electricity_x3", "mean"),
        gas_larger=("gas_x3", lambda x: float((x > s.loc[x.index, "electricity_x3"]).mean())),
        electricity_larger=("electricity_x3", lambda x: float((x > s.loc[x.index, "gas_x3"]).mean()))).reset_index()


def analyse(out, prices=None):
    out = Path(out)
    tracts = pd.read_parquet(out / "us_tract_table.parquet")
    reach = pd.read_csv(out / "us_reach_by_fuel_state.csv")
    mix = pd.read_csv(out / "us_heating_mix_state.csv")
    R = {"definition": {"threshold": TAU, "min_lower_income_households_per_tract": MIN_HOUSEHOLDS,
                        "min_tracts_per_county": MIN_TRACTS, "primary_band": PRIMARY}}
    national_mix = mix.groupby("hfl").households.sum().sort_values(ascending=False)
    R["households_all"] = float(national_mix.sum())
    R["heating_mix"] = (national_mix / national_mix.sum()).round(4).to_dict()
    R["core_share"] = float(national_mix[["ELECTRICITY", "UTILITY GAS"]].sum() / national_mix.sum())
    R["electric_share_of_core"] = float(national_mix["ELECTRICITY"] / national_mix[["ELECTRICITY", "UTILITY GAS"]].sum())
    by_state = mix.pivot_table(index="state", columns="hfl", values="households", aggfunc="sum").fillna(0)
    by_state["excluded_share"] = 1 - (by_state["ELECTRICITY"] + by_state["UTILITY GAS"]) / by_state.sum(axis=1)
    by_state["electric_share_of_core"] = by_state["ELECTRICITY"] / (by_state["ELECTRICITY"] + by_state["UTILITY GAS"])
    by_state[["excluded_share", "electric_share_of_core"]].to_csv(out / "us_state_scope.csv")

    for band in BANDS:
        t = tracts[tracts.band.eq(band)].copy()
        raw_tracts = len(t)
        t = t[t.units.ge(MIN_HOUSEHOLDS) & t.Y.gt(0) & (t.E + t.G).gt(0)].copy()
        t["Gb"], t["Eb"], t["low_income"] = t.G / t.Y, t.E / t.Y, t.Y / t.units
        t["county"] = t.FIP.str[:5]
        s, curves = county_systems(t)
        used = t[t.county.isin(s.county)]
        r = reach[reach.band.eq(band)].groupby("fuel")[["households", "baseline", "gas_x3", "electricity_x3"]].sum()
        block = {"tracts_with_lower_income_households": raw_tracts, "tracts_kept": len(t), "systems": len(s),
                 "tracts_in_systems": int(len(used)), "lower_income_households_in_systems": float(used.units.sum()),
                 "core_households_in_systems": float(used.n.sum()),
                 "electric_heating_share_systems": float(np.average(used.elec, weights=used.n)),
                 "median_electricity_cost_share_tracts": float((used.Eb / (used.Gb + used.Eb)).median()),
                 "mean_burden_tracts": float((used.Gb + used.Eb).mean()),
                 "households_at_high_burden_by_fuel": {f: {k: float(r.loc[f, k] / r.loc[f, "households"]) for k in ("baseline", "gas_x3", "electricity_x3")} for f in r.index},
                 "mean_replaced": {k: float(s[k].mean()) for k in ("gas_x3", "electricity_x3", "rule_gas_x3", "rule_electricity_x3")},
                 "pooled_replaced": {k: float((s[k] * np.ceil(s.tracts / 4)).sum() / np.ceil(s.tracts / 4).sum()) for k in STRESS},
                 "systems_with_50_neighbourhoods": {"systems": int(s.tracts.ge(50).sum()), **{k: float(s.loc[s.tracts.ge(50), k].mean()) for k in STRESS}},
                 "median_replaced": {k: float(s[k].median()) for k in ("gas_x3", "electricity_x3")},
                 "quartiles": {k: [float(s[k].quantile(.25)), float(s[k].quantile(.75))] for k in ("gas_x3", "electricity_x3")},
                 "gas_x3_larger_share_of_systems": float((s.gas_x3 > s.electricity_x3).mean()),
                 "electricity_x3_larger_share_of_systems": float((s.electricity_x3 > s.gas_x3).mean()),
                 "rule": {k: {"pearson": float(np.corrcoef(s["rule_" + k], s[k])[0, 1]),
                              "mean_abs_error": float((s["rule_" + k] - s[k]).abs().mean())} for k in STRESS},
                 "median_concentration": float(s.concentration.median()),
                 "median_corr_electric_multi_unit": float(s.corr_electric_multi_unit.median()),
                 "median_corr_electric_low_income": float(s.corr_electric_low_income.median()),
                 "entrant_profile_mean": {c: float(s[c].mean()) for c in s.columns if "_entering_" in c or "_retained_" in c},
                 "corr_turnover_with_heating_mix": {k: float(np.corrcoef(s.electric_heating_share, s[k])[0, 1]) for k in STRESS},
                 "corr_turnover_with_cost_share": {k: float(np.corrcoef(s.electricity_cost_share_median, s[k])[0, 1]) for k in STRESS},
                 "by_region": {reg: {"systems": int(len(g)), "electric_heating": float(g.electric_heating_share.mean()),
                                     "electricity_cost_share": float(g.electricity_cost_share_median.mean()),
                                     "gas_x3": float(g.gas_x3.mean()), "electricity_x3": float(g.electricity_x3.mean())}
                               for reg, g in s.groupby("region")}}
        mix_groups = grouped(s, "electric_heating_share", [0, .2, .35, .5, .65, .8, 1.0001],
                             ["<20%", "20-35%", "35-50%", "50-65%", "65-80%", "80%+"])
        cost_groups = grouped(s, "electricity_cost_share_median", [0, .5, .6, .7, .8, .9, 1.0001],
                              ["<50%", "50-60%", "60-70%", "70-80%", "80-90%", "90%+"])
        block["by_heating_mix"] = mix_groups.to_dict("records")
        block["by_electricity_cost_share"] = cost_groups.to_dict("records")
        # Reliability check: only tracts whose lower-income estimate rests on at least 30 survey responses.
        s30, _ = county_systems(t[t.frequency.ge(30)])
        block["tracts_with_30_survey_responses"] = {"tracts": int(t.frequency.ge(30).sum()), "systems": len(s30),
                                                    **{k: float(s30[k].mean()) for k in STRESS}}
        R[band] = block
        suffix = "" if band == PRIMARY else "_" + band
        s.to_csv(out / f"us_counties{suffix}.csv", index=False)
        mix_groups.to_csv(out / f"us_by_heating_mix{suffix}.csv", index=False)
        cost_groups.to_csv(out / f"us_by_cost_share{suffix}.csv", index=False)
        curve = pd.DataFrame({"rho": RHO, "mean": curves.mean(axis=0), "q25": np.percentile(curves, 25, axis=0),
                              "q75": np.percentile(curves, 75, axis=0)})
        for label, mask in (("heating_below_35", s.electric_heating_share.lt(.35)),
                            ("heating_35_65", s.electric_heating_share.between(.35, .65, inclusive="left")),
                            ("heating_65_plus", s.electric_heating_share.ge(.65))):
            curve[label] = curves[mask.to_numpy()].mean(axis=0) if mask.any() else np.nan
        curve.to_csv(out / f"us_turnover_curve{suffix}.csv", index=False)
        if band == PRIMARY:
            keep = ["FIP", "county", "state", "units", "n", "Gb", "Eb", "low_income", "elec", "multi", "mobile", "rent"]
            used[keep].to_csv(out / "us_tracts_in_systems.csv", index=False)
            if prices:
                p = pd.read_csv(prices, dtype={"state_fips": str})
                p["state_fips"] = p.state_fips.str.zfill(2)
                moves = []
                for county, g in used.groupby("county"):
                    m = p[p.state_fips.eq(county[:2])]
                    if m.empty:
                        continue
                    G, E = g.Gb.to_numpy(float), g.Eb.to_numpy(float)
                    row = {"county": county, "state_fips": county[:2]}
                    for column in [c for c in p.columns if c.startswith("rho_")]:
                        rho = float(m[column].iloc[0])
                        row[column] = rho
                        row["replaced_" + column[4:]] = replaced(G + E, G + rho * E) if np.isfinite(rho) else np.nan
                    moves.append(row)
                moves = pd.DataFrame(moves)
                moves.to_csv(out / "us_counties_own_price_moves.csv", index=False)
                R["own_price_moves"] = {c: {"mean": float(moves[c].mean()), "q25": float(moves[c].quantile(.25)),
                                            "q75": float(moves[c].quantile(.75))} for c in moves.columns if c.startswith(("rho_", "replaced_"))}
    (out / "us_summary.json").write_text(json.dumps(R, indent=1, default=float))
    show = {k: R[k] for k in ("households_all", "heating_mix", "core_share", "electric_share_of_core")}
    for band in BANDS:
        show[band] = {k: v for k, v in R[band].items() if k not in ("entrant_profile_mean", "by_heating_mix", "by_electricity_cost_share")}
    print(json.dumps(show, indent=1, default=float))
    print(pd.DataFrame(R[PRIMARY]["by_heating_mix"]).round(3).to_string(index=False))
    print(pd.DataFrame(R[PRIMARY]["by_electricity_cost_share"]).round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    else:
        analyse(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
