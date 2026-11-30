"""France at national scale, step 2: burdens, housing systems, turnover, rule and checks.

Usage:  python france_analysis.py HOMES_DIR FILOSOFI_IRIS_CSV PRICES_JSON GAS_LEVELS_CSV CENSUS_IRIS_CSV OUT_DIR

Construction, as in the England analysis and the Rhone pilot:
  home          a dwelling with a certificate, heated by mains gas or electricity and using no other fuel
  burden        yearly cost of the five certificate uses at April-September 2021 unit prices, divided by the first
                decile of disposable income per consumption unit of its IRIS (Filosofi 2021)
  neighbourhood an IRIS with income data and at least 30 homes
  system        a metropolitan departement with at least 20 neighbourhoods
  turnover      share of a system's most exposed quarter of neighbourhoods that a price change replaces, relative to its
                ranking at baseline prices
Gas uses the regulated B1 tariff at the price level of the commune; electricity the regulated base option.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

HOMES, FILO, PRICES, LEVELS, CENSUS, OUT = sys.argv[1:7]
OUT = Path(OUT); OUT.mkdir(parents=True, exist_ok=True)
TAU, MIN_HOMES, MIN_UNITS, APPLIANCE_KWH = 0.10, 30, 20, 2500.0
STRESS = {"gas_x3": (3.0, 1.0), "electricity_x3": (1.0, 3.0)}
RHO = np.unique(np.round(np.concatenate([np.geomspace(.25, 4, 41), [1 / 3, .5, 1.0, 2.0, 3.0]]), 5))
R = {"definition": {"threshold": TAU, "min_homes_per_neighbourhood": MIN_HOMES, "min_neighbourhoods_per_system": MIN_UNITS}}

# ------------------------------------------------------------------------------------------------ inputs
P = json.loads(Path(PRICES).read_text())
BASE = P["states"]["baseline_apr_sep_2021"]
PE = BASE["electricity"]
PG_LEVEL = {int(k): v for k, v in BASE["gas_by_level"].items()}
R["prices"] = {"electricity": PE, "gas_by_level": PG_LEVEL, "ratio_level_2": PE / PG_LEVEL[2],
               "states": {k: {x: v[x] for x in ("electricity_multiplier", "gas_multiplier", "rho")} for k, v in P["states"].items()}}
levels = pd.read_csv(LEVELS, sep=";", dtype=str, encoding="latin-1").drop_duplicates("CODE_INSEE").set_index("CODE_INSEE").NIVEAU_PRIX.astype(int)

homes = pd.concat([pd.read_parquet(f) for f in sorted(Path(HOMES).glob("homes_*.parquet"))], ignore_index=True)
R["homes_in_an_iris"] = len(homes)
attrition = pd.read_csv(Path(HOMES) / "attrition_by_departement.csv")
R["attrition"] = attrition.drop(columns=["departement"]).sum(numeric_only=True).astype(int).to_dict()

filo = pd.read_csv(FILO, sep=";", dtype=str)
for name, column in (("d1", "DISP_D121"), ("median", "DISP_MED21"), ("d9", "DISP_D921")):
    filo[name] = pd.to_numeric(filo[column].str.replace(",", "."), errors="coerce")
filo = filo[filo.d1.gt(0)].set_index("IRIS")[["d1", "median", "d9"]]

homes["level"] = homes.code_insee_ban.map(levels)
dep_level = homes.groupby("departement")["level"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else 2)
homes["level"] = homes.level.fillna(homes.departement.map(dep_level)).astype(int)
R["gas_price_level_matched_share_of_gas_homes"] = float(homes.loc[homes.core & homes.kwh_gas.gt(0), "code_insee_ban"].isin(levels.index).mean())
homes["pg"] = homes.level.map(PG_LEVEL)
homes["d1"] = homes.iris.map(filo.d1)
homes["electric"] = homes.main_heating.eq("electricity")

# ------------------------------------------------------------------------------------------------ sample check against the census
# Census 2023, main residences by main heating fuel. Its category 'TOWN_GAS' joins mains gas and district heating, so the
# comparable certificate share is electric / (electric + gas + district heat) among all certificated homes.
cache = OUT / "census_iris_heating.csv"
if cache.exists():
    cen = pd.read_csv(cache, dtype={"GEO": str})
else:
    parts = []
    for chunk in pd.read_csv(CENSUS, sep=";", dtype=str, usecols=["GEO", "GEO_OBJECT", "OCS", "NRG_SRC", "OBS_VALUE"], chunksize=2_000_000):
        parts.append(chunk[chunk.NRG_SRC.ne("_T") & chunk.OCS.eq("DW_MAIN") & chunk.GEO_OBJECT.isin(["IRIS", "COM"])])
    cen = pd.concat(parts)
    cen["OBS_VALUE"] = pd.to_numeric(cen.OBS_VALUE, errors="coerce")
    cen = cen.pivot_table(index=["GEO", "GEO_OBJECT"], columns="NRG_SRC", values="OBS_VALUE", aggfunc="sum").reset_index()
    cen.to_csv(cache, index=False)
ci = cen[cen.GEO_OBJECT.eq("IRIS")].set_index("GEO")
ci = ci.assign(census_electric=ci.ELC / (ci.ELC + ci.TOWN_GAS), census_homes=ci[["ELC", "TOWN_GAS", "OIL", "BOT_GAS", "OTH"]].sum(axis=1))
comp = homes[homes.main_heating.isin(["electricity", "gas", "district_heat"])].groupby("iris").agg(
    certificate_homes=("electric", "size"), certificate_electric=("electric", "mean"))
comp = comp.join(ci[["census_electric", "census_homes", "ELC", "TOWN_GAS"]], how="inner")
comp = comp[comp.certificate_homes.ge(MIN_HOMES) & comp.census_electric.notna()]
R["sample_check"] = {"neighbourhoods": len(comp),
                     "correlation_electric_share": float(np.corrcoef(comp.certificate_electric, comp.census_electric)[0, 1]),
                     "certificate_electric_share": float(np.average(comp.certificate_electric, weights=comp.certificate_homes)),
                     "census_electric_share": float(comp.ELC.sum() / (comp.ELC.sum() + comp.TOWN_GAS.sum())),
                     "mean_abs_difference": float((comp.certificate_electric - comp.census_electric).abs().mean()),
                     "certificates_per_census_home": float(homes.groupby("iris").size().reindex(comp.index).sum() / comp.census_homes.sum())}
all_fuels = homes.main_heating.value_counts(normalize=True)
R["main_heating_all_certificated_homes"] = all_fuels.round(4).to_dict()

core = homes[homes.core & homes.d1.notna()].copy()
R["core_homes_with_income"] = len(core)
R["core_share_of_homes_in_an_iris"] = float(homes.core.mean())
# Weights that bring the electric share of each neighbourhood to its census value (a check, not the primary analysis).
ratio = comp.assign(we=(comp.census_electric / comp.certificate_electric).clip(.2, 5),
                    wg=((1 - comp.census_electric) / (1 - comp.certificate_electric)).clip(.2, 5))
core["census_weight"] = np.where(core.electric, core.iris.map(ratio.we), core.iris.map(ratio.wg))
core["census_weight"] = core.census_weight.fillna(1.0)


# ------------------------------------------------------------------------------------------------ measures
def top(x):
    k = int(np.ceil(len(x) / 4))
    return set(np.argsort(-x, kind="stable")[:k])


def replaced(base, stress):
    a, c = top(base), top(stress)
    return 1 - len(a & c) / len(a)


def rule(base, stress):
    r = float(np.corrcoef(np.log(base), np.log(stress))[0, 1])
    r = min(max(r, -.999999), .999999)
    z = norm.ppf(.75)
    return float(1 - multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([-z, -z]) / .25)


def wmean(frame, column, weight):
    return (frame[column] * frame[weight]).groupby(frame.iris).sum() / frame[weight].groupby(frame.iris).sum()


def neighbourhoods(c, pe=PE, gas_scale=1.0, extra_kwh=0.0, weight=None, min_homes=MIN_HOMES):
    """Neighbourhood table: mean gas and electricity burden components of homes, and housing attributes."""
    c = c.assign(w=1.0 if weight is None else c[weight])
    c["bg"] = c.kwh_gas * c.pg * gas_scale / c.d1
    c["be"] = (c.kwh_electricity + extra_kwh) * pe / c.d1
    a = pd.DataFrame({"n": c.groupby("iris").size(), "G": wmean(c, "bg", "w"), "E": wmean(c, "be", "w")})
    for v in ("electric", "flat", "heat_pump", "storage_heater", "collective_heating", "built_after_1988", "label_efg",
              "surface_habitable_logement", "kwh_gas", "kwh_electricity"):
        a[v] = wmean(c.assign(**{v: c[v].astype(float)}), v, "w")
    a = a[a.n.ge(min_homes)].join(filo, how="inner")
    a["departement"] = c.groupby("iris").departement.first().reindex(a.index)
    return a, c


def systems(a, states=None):
    rows, curves = [], []
    for dep, g in a.groupby("departement"):
        if len(g) < MIN_UNITS:
            continue
        G, E = g.G.to_numpy(float), g.E.to_numpy(float)
        B = G + E
        share = float(np.average(g.electric, weights=g.n))
        row = {"departement": dep, "neighbourhoods": len(g), "homes": int(g.n.sum()), "electric_heating_share": share,
               "flat_share": float(np.average(g.flat, weights=g.n)),
               "electricity_cost_share_median": float(np.median(E / B)), "electricity_cost_share_spread": float(np.std(E / B, ddof=1)),
               "concentration": float(np.var(g.electric, ddof=1) / (share * (1 - share))) if 0 < share < 1 else np.nan,
               "baseline_spread": float(np.log(B).std(ddof=1)), "mean_burden": float(B.mean()),
               "corr_electric_flats": float(np.corrcoef(g.electric, g.flat)[0, 1]),
               "corr_electric_d1": float(np.corrcoef(g.electric, g.d1)[0, 1])}
        for name, (mg, me) in STRESS.items():
            S = mg * G + me * E
            row[name], row["rule_" + name] = replaced(B, S), rule(B, S)
            enter, stay, leave = sorted(top(S) - top(B)), sorted(top(S) & top(B)), sorted(top(B) - top(S))
            for label, index in (("entering", enter), ("retained", stay), ("exiting", leave)):
                for v in ("electric", "flat", "d1", "surface_habitable_logement", "built_after_1988", "label_efg"):
                    row[f"{name}_{label}_{v}"] = float(g[v].iloc[index].mean()) if index else np.nan
        for name, s in (states or {}).items():
            row["state_" + name] = replaced(B, s["gas_multiplier"] * G + s["electricity_multiplier"] * E)
        rows.append(row)
        curves.append([replaced(B, G + r * E) for r in RHO])
    return pd.DataFrame(rows), np.array(curves)


def reach_by_fuel(c):
    out = {}
    for label, g in (("gas", c[~c.electric]), ("electric", c[c.electric]), ("all", c)):
        if g.empty:
            continue
        w = g.w.to_numpy(float)
        out[label] = {"homes": int(len(g)), "baseline": float(np.average((g.bg + g.be) >= TAU, weights=w))}
        for name, (mg, me) in STRESS.items():
            out[label][name] = float(np.average((mg * g.bg + me * g.be) >= TAU, weights=w))
    return out


def grouped(s, column, edges, labels):
    s = s.assign(group=pd.cut(s[column], edges, labels=labels, include_lowest=True, right=False))
    q = lambda p: (lambda x: x.quantile(p))
    return s.groupby("group", observed=True).agg(
        systems=("departement", "size"), share=(column, "mean"), electric_heating=("electric_heating_share", "mean"),
        electricity_cost_share=("electricity_cost_share_median", "mean"),
        gas_x3=("gas_x3", "mean"), gas_x3_q25=("gas_x3", q(.25)), gas_x3_q75=("gas_x3", q(.75)),
        electricity_x3=("electricity_x3", "mean"), electricity_x3_q25=("electricity_x3", q(.25)),
        electricity_x3_q75=("electricity_x3", q(.75)), rule_gas_x3=("rule_gas_x3", "mean"),
        rule_electricity_x3=("rule_electricity_x3", "mean")).reset_index()


def summary(s):
    k = np.ceil(s.neighbourhoods / 4)
    large = s[s.neighbourhoods.ge(50)]
    return {"systems": len(s), "neighbourhoods": int(s.neighbourhoods.sum()), "homes": int(s.homes.sum()),
            "mean_replaced": {k: float(s[k].mean()) for k in ("gas_x3", "electricity_x3", "rule_gas_x3", "rule_electricity_x3")},
            "pooled_replaced": {name: float((s[name] * k).sum() / k.sum()) for name in STRESS},
            "systems_with_50_neighbourhoods": {"systems": len(large), **{name: float(large[name].mean()) for name in STRESS}},
            "median_replaced": {k: float(s[k].median()) for k in STRESS},
            "quartiles": {k: [float(s[k].quantile(.25)), float(s[k].quantile(.75))] for k in STRESS},
            "electricity_x3_larger_share_of_systems": float((s.electricity_x3 > s.gas_x3).mean()),
            "gas_x3_larger_share_of_systems": float((s.gas_x3 > s.electricity_x3).mean()),
            "rule": {k: {"pearson": float(np.corrcoef(s["rule_" + k], s[k])[0, 1]),
                         "mean_abs_error": float((s["rule_" + k] - s[k]).abs().mean())} for k in STRESS}}


# ------------------------------------------------------------------------------------------------ primary
a, c = neighbourhoods(core)
s, curves = systems(a, P["states"])
used = a[a.departement.isin(s.departement)]
cu = c[c.iris.isin(used.index)]
R["primary"] = summary(s)
R["primary"].update({
    "neighbourhoods_with_income_and_homes": len(a), "homes_in_neighbourhoods": int(a.n.sum()),
    "electric_heating_share": float(cu.electric.mean()), "flat_share": float(cu.flat.mean()),
    "heat_pump_share_of_electric": float(cu.loc[cu.electric, "heat_pump"].mean()),
    "storage_heater_share_of_electric": float(cu.loc[cu.electric, "storage_heater"].mean()),
    "collective_heating_share": float(cu.collective_heating.mean()),
    "median_electricity_cost_share": float((used.E / (used.G + used.E)).median()),
    "mean_burden": float((used.G + used.E).mean()),
    "homes_at_high_burden": reach_by_fuel(cu),
    "homes_at_high_burden_electric_systems": {k: reach_by_fuel(cu[cu.electric & m])["all"] for k, m in (
        ("heat_pump", cu.heat_pump), ("storage_heater", cu.storage_heater), ("direct_or_other", ~cu.heat_pump & ~cu.storage_heater))},
    "median_concentration": float(s.concentration.median()), "median_corr_electric_flats": float(s.corr_electric_flats.median()),
    "corr_electric_flats_negative_systems": int((s.corr_electric_flats < 0).sum()),
    "median_corr_electric_d1": float(s.corr_electric_d1.median()),
    "entrant_profile_mean": {col: float(s[col].mean()) for col in s.columns if any(t in col for t in ("_entering_", "_retained_", "_exiting_"))},
    "corr_turnover_with_heating_mix": {k: float(np.corrcoef(s.electric_heating_share, s[k])[0, 1]) for k in STRESS},
    "corr_turnover_with_cost_share": {k: float(np.corrcoef(s.electricity_cost_share_median, s[k])[0, 1]) for k in STRESS},
    "own_price_states": {k: {"rho": P["states"][k]["rho"], "mean_replaced": float(s["state_" + k].mean()),
                             "q25": float(s["state_" + k].quantile(.25)), "q75": float(s["state_" + k].quantile(.75))} for k in P["states"]}})
mix_groups = grouped(s, "electric_heating_share", [0, .2, .3, .4, .5, .6, 1.0001], ["<20%", "20-30%", "30-40%", "40-50%", "50-60%", "60%+"])
cost_groups = grouped(s, "electricity_cost_share_median", [0, .4, .5, .6, .7, .8, 1.0001], ["<40%", "40-50%", "50-60%", "60-70%", "70-80%", "80%+"])
R["primary"]["by_heating_mix"] = mix_groups.to_dict("records")
R["primary"]["by_electricity_cost_share"] = cost_groups.to_dict("records")
s.to_csv(OUT / "france_systems.csv", index=False)
used.reset_index().rename(columns={"index": "iris"}).to_csv(OUT / "france_neighbourhoods.csv", index=False)
mix_groups.to_csv(OUT / "france_by_heating_mix.csv", index=False)
cost_groups.to_csv(OUT / "france_by_cost_share.csv", index=False)
curve = pd.DataFrame({"rho": RHO, "mean": curves.mean(axis=0), "q25": np.percentile(curves, 25, axis=0), "q75": np.percentile(curves, 75, axis=0)})
for label, mask in (("heating_below_30", s.electric_heating_share.lt(.3)), ("heating_30_45", s.electric_heating_share.between(.3, .45, inclusive="left")),
                    ("heating_45_plus", s.electric_heating_share.ge(.45))):
    curve[label] = curves[mask.to_numpy()].mean(axis=0) if mask.any() else np.nan
curve.to_csv(OUT / "france_turnover_curve.csv", index=False)
by_year = cu.groupby("year").size()
R["primary"]["certificates_by_year"] = by_year.to_dict()

# ------------------------------------------------------------------------------------------------ checks
CHECKS = {
    "price_ratio_minus_20pct": dict(pe=PE * .8), "price_ratio_plus_20pct": dict(pe=PE * 1.2),
    "pilot_placeholder_ratio_2.02": dict(pe=PE, gas_scale=(PE / 2.023) / PG_LEVEL[2]),
    "appliance_load": dict(extra_kwh=APPLIANCE_KWH), "census_weights": dict(weight="census_weight"), "min_50_homes": dict(min_homes=50)}
SUBSETS = {"individual_heating_only": ~core.collective_heating, "geocoding_score_0.8": core.score_ban.ge(.8),
           "without_building_derived_certificates": ~core.from_building_certificate, "certificates_2023_onwards": core.year.ge("2023")}
R["checks"] = {}
for name, kwargs in CHECKS.items():
    aa, cc = neighbourhoods(core, **kwargs)
    ss, _ = systems(aa)
    block = summary(ss)
    block["median_electricity_cost_share"] = float((aa.E / (aa.G + aa.E)).median())
    block["homes_at_high_burden"] = reach_by_fuel(cc[cc.iris.isin(aa[aa.departement.isin(ss.departement)].index)])
    R["checks"][name] = block
for name, mask in SUBSETS.items():
    aa, cc = neighbourhoods(core[mask])
    ss, _ = systems(aa)
    block = summary(ss)
    block["median_electricity_cost_share"] = float((aa.E / (aa.G + aa.E)).median())
    block["homes_at_high_burden"] = reach_by_fuel(cc[cc.iris.isin(aa[aa.departement.isin(ss.departement)].index)])
    R["checks"][name] = block

(OUT / "france_summary.json").write_text(json.dumps(R, indent=1, default=float, ensure_ascii=False))
show = {k: v for k, v in R.items() if k not in ("primary", "checks")}
show["primary"] = {k: v for k, v in R["primary"].items() if k not in ("entrant_profile_mean", "by_heating_mix", "by_electricity_cost_share")}
show["checks"] = {k: {"systems": v["systems"], **v["mean_replaced"], "cost_share": v["median_electricity_cost_share"]} for k, v in R["checks"].items()}
print(json.dumps(show, indent=1, default=float, ensure_ascii=False))
print(mix_groups.round(3).to_string(index=False))
print(cost_groups.round(3).to_string(index=False))
