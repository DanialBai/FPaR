"""Numeric macros and Table 1 for the England manuscript, written from the verified aggregates.

    python scripts/england_fuel_risk/national_values.py --paper "<writing repo>/paper1_england"

Every number in the manuscript that derives from the analysis is defined here once. Macros that
need the CREATE extension aggregates are written only when those aggregates are present.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import national_analysis as na
from national_figures import bootstrap_means, profile_columns

REGION_TEXT = {"North East": "the North East", "North West": "the North West",
               "Yorkshire and The Humber": "Yorkshire and the Humber", "East Midlands": "the East Midlands",
               "West Midlands": "the West Midlands", "East of England": "the East of England", "London": "London",
               "South East": "the South East", "South West": "the South West"}
REGION_TABLE = {"North East": "North East", "North West": "North West", "Yorkshire and The Humber": "Yorkshire \\& Humber",
                "East Midlands": "East Midlands", "West Midlands": "West Midlands", "East of England": "East of England",
                "London": "London", "South East": "South East", "South West": "South West"}
REGION_MACRO = {"North East": "NorthEast", "North West": "NorthWest", "Yorkshire and The Humber": "Yorkshire",
                "East Midlands": "EastMidlands", "West Midlands": "WestMidlands", "East of England": "EastOfEngland",
                "London": "London", "South East": "SouthEast", "South West": "SouthWest"}
STATE_MACRO = {"S0": "Szero", "S1": "Sone", "S2": "Stwo", "S3": "Sthree", "S4": "Sfour", "S6a": "Ssixa", "S6b": "Ssixb",
               "S6c": "Ssixc", "gas_3x": "GasThree", "electricity_3x": "ElecThree"}


def count(value) -> str:
    return f"{int(round(value)):,}"


def pct(value, digits=1) -> str:
    return f"{100 * value:.{digits}f}"


def half_risk(frame: pd.DataFrame, state: str) -> pd.Series:
    """Neighbourhoods carrying half of each authority's modelled high-burden mass."""
    rows = {}
    for lad, g in frame[frame.core_properties.gt(0)].groupby("ladcd"):
        mass = g["mass_" + state]
        if mass.sum() <= 0:
            continue
        ordered = g.assign(intensity=mass / g.core_properties).sort_values(["intensity", "lsoa21cd"], ascending=[False, True])
        rows[lad] = int(np.searchsorted(ordered["mass_" + state].cumsum().to_numpy(), .5 * mass.sum()) + 1)
    return pd.Series(rows)


def single_state_hidden(a: pd.DataFrame, column: str) -> pd.Series:
    cut = a.groupby("ladcd")[column].transform("quantile", q=.75)
    return a[column].ge(cut) & ~a.official_high


def weight_sensitivity(a: pd.DataFrame) -> pd.DataFrame:
    schemes = {"S1": "p90_S1", "S2": "p90_S2", "S3": "p90_S3", **{k: "fpar90_" + k for k in
               ("S1S2", "S1S3", "S2S3", "S1_heavy", "S2_heavy", "S3_heavy")}}
    rows = []
    for name, column in schemes.items():
        hidden = single_state_hidden(a, column)
        high = a[column].ge(a.groupby("ladcd")[column].transform("quantile", q=.75))
        rows.append({"scheme": name, "rank_correlation": spearmanr(a.fpar90, a[column]).statistic,
                     "hidden": int(hidden.sum()),
                     "hidden_jaccard": (hidden & a.reference_hidden).sum() / (hidden | a.reference_hidden).sum(),
                     "high_jaccard": (high & a.reference_high).sum() / (high | a.reference_high).sum()})
    return pd.DataFrame(rows)


def region_table(frame: pd.DataFrame, extension: bool) -> pd.DataFrame:
    core = frame[frame.core_properties.gt(0)]
    a = frame[frame.assessable]
    halves = {s: half_risk(frame, s) for s in ("S0", "S3", "S7")}
    lad_region = frame.drop_duplicates("ladcd").set_index("ladcd").region
    if extension and na.PUBLIC_DATA:
        tabs = pd.read_csv(na.EXTENSION / "regional-tabulations.csv")
        counts = tabs[tabs.column.eq("properties") & tabs.table.str.startswith("category__")]
    rows = []
    for name in [*na.REGIONS, "England"]:
        g = core if name == "England" else core[core.region.eq(name)]
        ga = a if name == "England" else a[a.region.eq(name)]
        everywhere = frame if name == "England" else frame[frame.region.eq(name)]
        w = g.core_properties
        row = {"area": "England" if name == "England" else REGION_TABLE[name], "core": int(w.sum()),
               "flats": 100 * np.average(g.flat_share, weights=w),
               "income_p10": g.income_p10.median() / 1e3,
               "official": 100 * everywhere.fuel_poverty_households_in_fuel_poverty.sum() / everywhere.fuel_poverty_households.sum(),
               "lsoas": len(g), "high": int(ga.reference_high.sum()), "hidden": int(ga.reference_hidden.sum())}
        for s in ("S0", "S3", "S7"):
            row["p90_" + s] = 100 * np.average(g["p90_" + s], weights=w)
            row["reach_" + s] = 100 * g["above10_" + s].sum() / w.sum()
            lads = halves[s].index if name == "England" else halves[s].index[halves[s].index.map(lad_region).isin([name])]
            row["half_" + s] = int(halves[s].loc[lads].sum())
        if extension:
            def share(prefix, values):
                if na.PUBLIC_DATA:
                    group = counts if name == "England" else counts[counts.region.eq(name)]
                    category = group[group.table.eq("category__" + prefix)]
                    if category.value.sum() != w.sum():
                        raise ValueError(f"Category totals disagree with the core sample for {name} ({prefix})")
                    return 100 * category.loc[category.row.isin(values), "value"].sum() / w.sum()
                return 100 * sum(g[f"n__{prefix}__{v}"].sum() for v in values if f"n__{prefix}__{v}" in g) / w.sum()
            row.update({"private": share("tenure_proxy", ["private_rented"]), "social": share("tenure_proxy", ["social_rented"]),
                        "epc_eg": share("epc_band", ["E", "F", "G"]), "mains_gas": share("price_carrier", ["mains_gas"]),
                        "floor_area": np.average(g.floor_area, weights=w), "income_mean": g.income_mean.median() / 1e3})
        rows.append(row)
    return pd.DataFrame(rows)


def table_one(table: pd.DataFrame, assessable: int) -> str:
    def block(rows):
        body = rows[:-1] + ["\\midrule", rows[-1]]
        return "\n".join(body)
    a = [f"{r.area} & {r.flats:.1f} & {r.private:.1f} & {r.social:.1f} & {r.epc_eg:.1f} & {r.mains_gas:.1f} & {r.floor_area:.0f} & "
         f"{r.income_mean:.1f} & {r.income_p10:.1f} & {r.official:.1f} \\\\" for r in table.itertuples()]
    b = [f"{r.area} & {r.core:,} & {r.p90_S0:.1f} & {r.p90_S3:.1f} & {r.p90_S7:.1f} & {r.reach_S0:.1f} & {r.reach_S3:.1f} & "
         f"{r.reach_S7:.1f} & {r.high:,} & {r.hidden:,} ({100 * r.hidden / r.high:.1f}) \\\\" for r in table.itertuples()]
    c = [f"{r.area} & {r.lsoas:,} & {r.half_S0:,} & {r.half_S3:,} & {r.half_S7:,} \\\\" for r in table.itertuples()]
    return rf"""\begin{{table}}[htbp]
\centering\footnotesize\setlength{{\tabcolsep}}{{2.4pt}}
\caption{{Regional context, stress response and local divergence. S0 is the April--September 2021 baseline, S3 the unmitigated October--December 2022 underlying-cap counterfactual and S7 the cap set for January--March 2027.}}
\label{{tab:central-area-results}}
\textit{{a, Housing, tenure, fuel and income context of the core gas/electricity sample.}}\par\smallskip
\begin{{tabular}}{{@{{}}lrrrrrrrrr@{{}}}}
\toprule
Region & Flats & Private & Social & EPC & Mains & Floor & Income & Income & Official fuel \\
 & (\%) & rent (\%) & rent (\%) & E--G (\%) & gas (\%) & area (m$^2$) & mean (\pounds k) & P10 (\pounds k) & poverty (\%) \\
\midrule
{block(a)}
\bottomrule
\end{{tabular}}
\par\medskip
\textit{{b, P90 burden response and local divergence.}}\par\smallskip
\begin{{tabular}}{{@{{}}lrrrrrrrrr@{{}}}}
\toprule
Region & Core & \multicolumn{{3}}{{c}}{{\shortstack{{Mean P90\\burden (\%)}}}} & \multicolumn{{3}}{{c}}{{\shortstack{{Share with burden\\$\geq10\%$ (\%)}}}} & High-exposure & Hidden LSOAs \\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}
 & properties & S0 & S3 & S7 & S0 & S3 & S7 & LSOAs & $n$ (\% of high) \\
\midrule
{block(b)}
\bottomrule
\end{{tabular}}
\par\medskip
\textit{{c, Neighbourhoods carrying half of modelled high-burden risk.}}\par\smallskip
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
Region & LSOAs & S0 & S3 & S7 \\
\midrule
{block(c)}
\bottomrule
\end{{tabular}}
\medskip\begin{{minipage}}{{0.98\linewidth}}\footnotesize\textit{{Notes:}} Panel a shares are property-weighted within each region's core gas/electricity sample. Tenure proxies use the EPC tenure field, with owner-occupied and unrecorded tenure completing each row; the electricity carrier share is the complement of the mains-gas share. Floor area is the core-property mean. Income mean and P10 are medians across LSOAs of fitted income distributions calibrated at Middle layer Super Output Area (MSOA) level, in GBP thousands. Official fuel poverty is the household-weighted aggregate of the official 2024 estimates for all LSOAs of each area. Panel b means and high-burden shares refer to property P90 burden and are weighted over core-eligible properties; high-exposure LSOAs lie at or above the P75 of mean property reference FPaR within their own local authority among the {assessable:,} assessable LSOAs, and hidden LSOAs are the subset below the local fuel-poverty P75. Panel c counts neighbourhoods with core properties and those representing at least half of each authority's modelled high-burden risk, ordered by mean high-burden probability and summed over the authorities of each region.\end{{minipage}}
\end{{table}}
"""


def values() -> tuple[dict, pd.DataFrame]:
    if na.PUBLIC_DATA:
        raise ValueError("Generating all manuscript macros requires the full analysis tree. For public Table 1 run python england/reproduce.py.")
    frame = na.neighbourhoods()
    extension = "income_mean" in frame
    a = frame[frame.assessable]
    core = frame[frame.core_properties.gt(0)]
    numbers = na.summary_numbers()
    lad = na.authorities(frame)
    manifest = json.loads((na.RESULTS / "manifest.json").read_text())
    population = pd.read_csv(na.RESULTS / "population-summary.csv").set_index("scope")
    n = frame.core_properties.sum()
    m = {"CoreProperties": count(n), "AllNeighbourhoods": count(len(frame)), "AllMsoas": count(frame.msoa21cd.nunique()),
         "CoreNeighbourhoods": count(len(core)), "CoverageProperties": count(frame.coverage_properties.sum()),
         "CoverageOil": count(frame.coverage_heating_oil.sum()),
         "CoverageHeatNetwork": count(frame.coverage_heat_network_or_community.sum()),
         "CertificateEvents": count(manifest["common_window_source_certificates"]),
         "LatestProperties": count(manifest["cohort_accounting"]["primary_selected"]),
         "SourceFits": count(manifest["calibrated"]["source_fits"]),
         "CalibratedNeighbourhoods": count(manifest["calibrated"]["income_status"]["calibrated"])}
    for key, g in frame.groupby("rural_urban"):
        m[key + "OilShare"] = pct(g.coverage_heating_oil.sum() / g.coverage_properties.sum())
        m[key + "AssessableShare"] = pct(g.assessable.mean())
        m[key + "GasThree"] = pct(g.above10_gas_3x.sum() / g.core_properties.sum())
        m[key + "ElecThree"] = pct(g.above10_electricity_3x.sum() / g.core_properties.sum())
        ga = g[g.assessable]
        m[key + "HiddenShare"] = pct(ga.reference_hidden.sum() / ga.reference_high.sum())
    support = frame.support.value_counts()
    m.update({"HighSupport": count(support["high"]), "BoundedSupport": count(support["bounded"]),
              "NotAssessable": count(support["not_assessable"])})
    for state, name in STATE_MACRO.items():
        m["Reach" + name] = pct(numbers["reach_" + state])
        m["Prob" + name] = pct(numbers["probability_" + state])
    m.update({"CoreMillions": f"{n / 1e6:.1f}", "RoundGasThree": pct(numbers["reach_gas_3x"], 0),
              "RoundElecThree": pct(numbers["reach_electricity_3x"], 0),
              "RoundHiddenShare": pct(numbers["hidden"] / numbers["high"], 0),
              "RoundElecEntry": pct(numbers["electricity_3x"]["entering"] / (numbers["electricity_3x"]["entering"] + numbers["electricity_3x"]["retained"]), 0),
              "RoundGasEntry": pct(numbers["gas_3x"]["entering"] / (numbers["gas_3x"]["entering"] + numbers["gas_3x"]["retained"]), 0)})
    for state, name in (("S6d", "Ssixd"), ("S7", "Sseven")):
        m["Reach" + name] = pct(frame["above10_" + state].sum() / n)
        m["Prob" + name] = pct(frame["mass_" + state].sum() / n)
    m["RoundSseven"] = pct(frame.above10_S7.sum() / n, 0)
    m["RoundSfour"] = pct(numbers["reach_S4"], 0)
    crisis =[numbers["reach_" + s] for s in ("S0", "S1", "S2", "S3")]
    m["FirstSone"], m["FirstStwo"], m["FirstSthree"] = (pct(b - a_) for a_, b in zip(crisis[:-1], crisis[1:]))

    regional = []
    for name, g in core.groupby("region"):
        w = g.core_properties.sum()
        e = g.electricity_share_s0 * g.p90_S0
        gas = (1 - g.electricity_share_s0) * g.p90_S0
        ga = a[a.region.eq(name)]
        regional.append({"region": name, "gas": g.above10_gas_3x.sum() / w, "elec": g.above10_electricity_3x.sum() / w,
                         "seven": g.above10_S7.sum() / w,
                         "estar": (1 + (.1 - g.p90_S0) / e).median(), "gstar": (1 + (.1 - g.p90_S0) / gas).median(),
                         "hidden": ga.reference_hidden.sum() / ga.reference_high.sum(),
                         "e_entry": ga.electricity_3x_entering.sum() / ga.electricity_3x_hidden.sum(),
                         "g_entry": ga.gas_3x_entering.sum() / ga.gas_3x_hidden.sum()})
    regional = pd.DataFrame(regional).set_index("region")
    for column, name, fmt in (("gas", "RegionGas", pct), ("elec", "RegionElec", pct), ("seven", "RegionSeven", pct), ("hidden", "RegionHidden", pct),
                              ("estar", "RegionEStar", lambda v: f"{v:.2f}"), ("gstar", "RegionGStar", lambda v: f"{v:.2f}"),
                              ("e_entry", "RegionElecEntry", pct), ("g_entry", "RegionGasEntry", pct)):
        m[name + "Min"], m[name + "Max"] = fmt(regional[column].min()), fmt(regional[column].max())
        m[name + "MinName"], m[name + "MaxName"] = REGION_TEXT[regional[column].idxmin()], REGION_TEXT[regional[column].idxmax()]
    m["RegionsElecEntryLarger"] = str(int((regional.e_entry > regional.g_entry).sum()))
    for key in ("SouthEast", "SouthWest"):
        row = regional.loc["South East" if key == "SouthEast" else "South West"]
        m[key + "ElecEntry"], m[key + "GasEntry"] = pct(row.e_entry), pct(row.g_entry)

    for state, name in (("S0", "Szero"), ("S3", "Sthree"), ("S4", "Sfour"), ("S6c", "Ssixc"), ("S7", "Sseven")):
        m["Half" + name] = count(half_risk(frame, state).sum())
    m.update({"Assessable": count(numbers["assessable"]), "HighAreas": count(numbers["high"]), "HiddenAreas": count(numbers["hidden"]),
              "VisibleAreas": count(numbers["visible"]), "MirrorAreas": count(numbers["mirror"]),
              "ComparisonAreas": count(numbers["comparison"]), "HiddenShare": pct(numbers["hidden"] / numbers["high"]),
              "HiddenShareOfAssessable": pct(numbers["hidden"] / numbers["assessable"]),
              "ExpectedOverlap": count(numbers["expected_overlap"]), "KappaPooled": f"{numbers['kappa_pooled']:.2f}",
              "HiddenSpreadRho": f"{numbers['authority_rank_correlation_hidden_share_official_iqr']:.2f}".replace("-", "-"),
              "HiddenLevelRho": f"{numbers['authority_rank_correlation_hidden_share_official_rate']:.2f}",
              "LowOfficialSzero": pct(numbers["low_official_quarter_reach_S0"]),
              "LowOfficialSthree": pct(numbers["low_official_quarter_reach_S3"]),
              "HiddenAtSzero": pct(numbers["hidden_areas_at_10_S0"]), "VisibleAtSzero": pct(numbers["visible_areas_at_10_S0"]),
              "ComparisonAtSzero": pct(numbers["comparison_areas_at_10_S0"]),
              "HiddenAtStwo": pct(numbers["hidden_areas_at_10_S2"], 2), "VisibleAtStwo": pct(numbers["visible_areas_at_10_S2"], 2)})
    kappa = {}
    for region, g in lad.groupby("region"):
        ga = a[a.region.eq(region)]
        observed = (ga.visible.sum() + ga.comparison.sum()) / len(ga)
        expected = ((g.high * g.official_high + (g.assessable - g.high) * (g.assessable - g.official_high)) / g.assessable).sum() / len(ga)
        kappa[region] = (observed - expected) / (1 - expected)
    kappa = pd.Series(kappa)
    m.update({"KappaRegionMin": f"{kappa.min():.2f}", "KappaRegionMax": f"{kappa.max():.2f}",
              "KappaRegionMinName": REGION_TEXT[kappa.idxmin()], "KappaRegionMaxName": REGION_TEXT[kappa.idxmax()]})
    six = lad[lad.ladcd.isin(na.SIX)]
    m["SixHiddenMin"], m["SixHiddenMax"] = pct(six.hidden_share.min()), pct(six.hidden_share.max())
    m["SixHiddenAreas"], m["SixHighAreas"] = count(six.hidden.sum()), count(six.high.sum())
    m["AuthorityHiddenLow"], m["AuthorityHiddenHigh"] = pct(lad.hidden_share.quantile(.25), 0), pct(lad.hidden_share.quantile(.75), 0)
    moran = na.moran_by_authority()
    tested = moran[moran.moran_i.notna()]
    m.update({"MoranTested": count(len(tested)), "MoranSignificant": count((tested.p_adjusted < .05).sum()),
              "MoranSignificantShare": pct((tested.p_adjusted < .05).mean(), 0), "MoranMedian": f"{tested.moran_i.median():.2f}",
              "MoranLow": f"{tested.moran_i.quantile(.25):.2f}", "MoranHigh": f"{tested.moran_i.quantile(.75):.2f}",
              "MoranPositive": count((tested.moran_i > 0).sum()), "MoranIslands": count(tested.islands.sum())})
    six_moran = tested[tested.ladcd.isin(na.SIX)].moran_i
    m["SixMoranMin"], m["SixMoranMax"] = f"{six_moran.min():.3f}", f"{six_moran.max():.3f}"

    for state, name in (("gas_3x", "Gas"), ("electricity_3x", "Elec")):
        d = numbers[state]
        hidden = d["retained"] + d["entering"]
        m.update({name + "Hidden": count(hidden), name + "Retained": count(d["retained"]), name + "Entering": count(d["entering"]),
                  name + "Exiting": count(d["exiting"]), name + "EntryShare": pct(d["entering"] / hidden),
                  name + "Jaccard": f"{d['jaccard']:.3f}", name + "RankRho": f"{numbers['rank_agreement_reference_' + state]:.3f}"})
    m["ElecRemaining"] = count((a.electricity_3x_membership == "below_both").sum())
    m["GasRemaining"] = count((a.gas_3x_membership == "below_both").sum())
    current = single_state_hidden(a, "p90_S7")
    m.update({"CurrentHiddenCount": count(current.sum()), "CurrentRankRho": f"{spearmanr(a.fpar90, a.p90_S7).statistic:.3f}",
              "CurrentHiddenJaccard": f"{(current & a.reference_hidden).sum() / (current | a.reference_hidden).sum():.3f}",
              "CurrentEntryShare": pct((current & ~a.reference_hidden).sum() / current.sum()),
              "RoundCurrentEntry": pct((current & ~a.reference_hidden).sum() / current.sum(), 0)})
    difference = (lad.electricity_3x_entering / lad.electricity_3x_hidden - lad.gas_3x_entering / lad.gas_3x_hidden).dropna()
    m.update({"AuthoritiesElecEntryLarger": count((difference > 0).sum()), "AuthoritiesEntryDefined": count(len(difference)),
              "AuthoritiesGasEntryLarger": count((difference < 0).sum())})

    if extension:
        tabs = pd.read_csv(na.EXTENSION / "regional-tabulations.csv")
        receipt = json.loads((na.EXTENSION / "manifest.json").read_text())["reference"]
        # Illustrative delivered-heat arithmetic on the England reference tariff (heat pump SPF 2.8, boiler 90%).
        reference = pd.read_csv(na.EXTENSION / "england-reference-tariff.csv").set_index(["scenario_id", "fuel"])
        unit = reference["unit_rate_p_per_kwh_inc_vat"]
        for state, tag in (("S3", "Crisis"), ("S7", "Current")):
            m["HeatPump" + tag] = f"{(unit[(state, 'electricity')] - unit[('S0', 'electricity')]) / 2.8:.1f}"
            m["Boiler" + tag] = f"{(unit[(state, 'gas')] - unit[('S0', 'gas')]) / .9:.1f}"
        for state, tag in (("S0", "Szero"), ("S3", "Sthree"), ("S4", "Sfour"), ("S6c", "Ssixc"), ("S7", "Sseven")):
            m["GasRatio" + tag] = f"{unit[(state, 'gas')] / unit[('S0', 'gas')]:.1f}"
            m["ElecRatio" + tag] = f"{unit[(state, 'electricity')] / unit[('S0', 'electricity')]:.1f}"
            ratio = unit[(state, "electricity")] / unit[(state, "gas")]
            m["PriceRatio" + tag] = f"{ratio:.1f}"
            m["HeatCostRatio" + tag] = f"{ratio * .9 / 2.8:.2f}"
            m["ReferenceGas" + tag] = f"{unit[(state, 'gas')]:.2f}"
            m["ReferenceElec" + tag] = f"{unit[(state, 'electricity')]:.2f}"
        standing = reference["standing_p_per_day_inc_vat"]
        m["ReferenceStandingIncrement"] = f"{3.65 * np.mean([standing[(s, 'gas')] - standing[('S0', 'gas')] + standing[(s, 'electricity')] - standing[('S0', 'electricity')] for s in ('S1', 'S2', 'S3')]):.0f}"
        m["ElectricityCrisisRatio"] = f"{unit[('S3', 'electricity')] / unit[('S0', 'electricity')]:.1f}"
        for state, name in (("S7_gas_150", "CurrentGasHighShare"), ("S7_electricity_150", "CurrentElectricHighShare"),
                            ("S7_both_150", "CurrentCommonHighShare"), ("common_3x", "ReachCommonThree"), ("fixed_100", "ReachFixedCharge")):
            m[name] = pct(frame["above10_" + state].sum() / n)
        for state, name in (("S0", "Szero"), ("S3", "Sthree"), ("S4", "Sfour"), ("S6c", "Ssixc"), ("S7", "Sseven")):
            m["Twenty" + name] = pct(frame["above20_" + state].sum() / n)
        m["BelowReachedByStress"] = pct(receipt["share_of_below_at_S0_reaching_by_S3"])
        m["PropertyRankRho"] = f"{receipt['property_rank_correlation_S0_S3']:.3f}"
        m["TopFifthRetention"] = pct(receipt["top_fifth_retention"])
        m["TopTenthRetention"] = pct(receipt["top_tenth_retention"])
        for index, name in enumerate(("One", "Two", "Three", "Four")):
            m["FifthCut" + name] = pct(receipt["cuts"]["S0"][index], 2)
        fifth = tabs[tabs.table.eq("baseline_fifth")].groupby(["row", "column"]).value.sum().unstack()
        for q, name in ((1, "Low"), (5, "High")):
            for state, tag in (("S0", "Szero"), ("S3", "Sthree")):
                m[f"Fifth{name}{tag}"] = pct(fifth.at[f"Q{q}", "mass_" + state] / fifth.at[f"Q{q}", "properties"])
        m.update(reordering_macros(frame))
        m.update(other_system_macros(frame))
        m.update(official_rule_macros(numbers["kappa_pooled"]))
        m["MeanBurdenSseven"] = pct(np.average(core.p90_S7, weights=core.core_properties))
        m["MeanBurdenSfour"] = pct(np.average(core.p90_S4, weights=core.core_properties))
        if not frame.above10_S7.sum() > frame.above10_S4.sum():
            raise ValueError("The January-March 2027 tariff no longer exceeds the late-2022 guarantee in reach")
        weights = weight_sensitivity(a)
        m.update({"WeightRhoMin": f"{weights.rank_correlation.min():.3f}", "WeightRhoMax": f"{weights.rank_correlation.max():.3f}",
                  "WeightHiddenMin": count(weights.hidden.min()), "WeightHiddenMax": count(weights.hidden.max()),
                  "WeightJaccardMin": f"{weights.hidden_jaccard.min():.3f}", "WeightJaccardMax": f"{weights.hidden_jaccard.max():.3f}"})
        blocks = na.mechanism_blocks()
        m.update({"ModelNeighbourhoods": count(blocks["neighbourhoods"]), "ModelMsoas": count(blocks["msoas"]),
                  "ModelLeftOut": count(blocks["neighbourhoods_left_out"]), "ModelFullRsq": pct(blocks["full_cv_r2"]),
                  "ModelControlRsq": pct(blocks["control_cv_r2"])})
        for key, name in (("income_tail", "Income"), ("housing_need_fabric", "Housing"), ("fuel_price_transmission", "Fuel"),
                          ("tenure_limited_control_proxy", "Tenure")):
            m["Block" + name] = pct(blocks["block_share"][key])
        hidden = a[a.reference_hidden]
        benchmark = 34500
        m["HiddenAboveBenchmark"] = count((hidden.income_mean > benchmark).sum())
        m["HiddenAboveBenchmarkShare"] = pct((hidden.income_mean > benchmark).mean())
        by_region = hidden.groupby("region").income_mean.apply(lambda s: (s > benchmark).mean())
        m["BenchmarkRegionMax"], m["BenchmarkRegionMaxName"] = pct(by_region.max()), REGION_TEXT[by_region.idxmax()]
        m["BenchmarkRegionMin"], m["BenchmarkRegionMinName"] = pct(by_region.min()), REGION_TEXT[by_region.idxmin()]
        m["ComparisonAboveBenchmarkShare"] = pct((a[a.comparison].income_mean > benchmark).mean())
        m["VisibleAboveBenchmarkShare"] = pct((a[a.visible].income_mean > benchmark).mean())
        for region, share in by_region.items():
            m["Benchmark" + REGION_MACRO[region]] = pct(share)
        m.update(profile_macros(a))
        below = a[~a.official_high].copy()
        below = below.assign(**profile_columns(below))
        electric = below.price_carrier_electric = below["n__price_carrier__electricity"].where(below["n__price_carrier__electricity"].gt(0))
        below["heat_pump_of_homes"] = below.get("n__electric_system__heat_pump", 0) / below.core_properties
        below["heat_pump_of_electric"] = below.get("n__electric_system__heat_pump", 0) / electric
        below["p90_electricity_state"] = below.p90_electricity_3x
        variables = ["electric_heating", "flats", "built_after_1990", "low_efficiency", "private_renting", "social_renting",
                     "owner_occupied", "income_p10", "increment_gas_common", "increment_electricity_common", "heat_pump_of_homes",
                     "p90_electricity_state", "income_mean", "floor_area"]
        stats = bootstrap_means(below, "electricity_3x_membership", variables).set_index(["group", "variable"])
        mean = lambda group, variable: stats.at[(group, variable), "mean"]
        others = ("retained", "exiting", "below_both")
        claims = {"entering areas have the most electric heating": all(mean("entering", "electric_heating") > mean(g, "electric_heating") for g in others),
                  "entering areas have the most flats": all(mean("entering", "flats") > mean(g, "flats") for g in others),
                  "entering areas have the most post-1990 homes": all(mean("entering", "built_after_1990") > mean(g, "built_after_1990") for g in others),
                  "entering areas have fewer EPC E-G homes than retained and exiting": all(
                      mean("entering", "low_efficiency") < mean(g, "low_efficiency") for g in ("retained", "exiting")),
                  "entering areas rent more and own less than retained": (
                      mean("entering", "private_renting") > mean("retained", "private_renting")
                      and mean("entering", "social_renting") > mean("retained", "social_renting")
                      and mean("entering", "owner_occupied") < mean("retained", "owner_occupied")),
                  "entering areas have the largest electricity increment": all(
                      mean("entering", "increment_electricity_common") > mean(g, "increment_electricity_common") for g in others),
                  "exiting areas stay below ten per cent on average": mean("exiting", "p90_electricity_state") < .10}
        failed = [name for name, ok in claims.items() if not ok]
        if failed:
            raise ValueError("Membership profile statements no longer hold: " + ", ".join(failed))
        tags = {"entering": "Enter", "retained": "Retain", "exiting": "Exit", "below_both": "Remain"}
        names = {"electric_heating": ("ElectricShare", 100, 1), "flats": ("FlatShare", 100, 1), "built_after_1990": ("NewShare", 100, 1),
                 "low_efficiency": ("EpcEG", 100, 1), "private_renting": ("PrivateShare", 100, 1), "social_renting": ("SocialShare", 100, 1),
                 "owner_occupied": ("OwnerShare", 100, 1), "income_p10": ("LowerIncome", 1, 0), "increment_gas_common": ("GasIncrement", 1, 0),
                 "increment_electricity_common": ("ElecIncrement", 1, 0), "heat_pump_of_homes": ("HeatPumpShare", 100, 1),
                 "p90_electricity_state": ("MeanPninetyState", 100, 1), "income_mean": ("MeanIncome", 1, 0), "floor_area": ("FloorArea", 1, 0)}
        for group, tag in tags.items():
            for variable, (name, scale, digits) in names.items():
                value = scale * stats.at[(group, variable), "mean"]
                m[tag + name] = f"{value:,.{digits}f}"
        # Paired bootstrap contrast: exiting minus retained lower-end income.
        contrast = bootstrap_contrast(below, "electricity_3x_membership", "income_p10", "exiting", "retained")
        m["ExitMinusRetainLowerIncome"] = count(contrast[0])
        m["ExitMinusRetainLowerIncomeLow"], m["ExitMinusRetainLowerIncomeHigh"] = count(contrast[1]), count(contrast[2])
        contrast = bootstrap_contrast(below, "electricity_3x_membership", "income_p10", "entering", "retained")
        m["EnterMinusRetainLowerIncome"] = f"{contrast[0]:,.0f}".replace("-", "$-$")
        m["EnterMinusRetainLowerIncomeLow"] = f"{contrast[1]:,.0f}".replace("-", "$-$")
        m["EnterMinusRetainLowerIncomeHigh"] = f"{contrast[2]:,.0f}".replace("-", "$-$")
    return m, region_table(frame, extension)


def crossing_share(centre: pd.DataFrame) -> float:
    """Share of electric main heating at which gas-led reordering first equals electricity-led reordering."""
    gap = centre.replaced_electricity - centre.replaced_gas
    later = gap.index[(gap.to_numpy() <= 0) & (gap.index > .09)][0]
    earlier = gap.index[gap.index.get_loc(later) - 1]
    return float(earlier + (later - earlier) * gap[earlier] / (gap[earlier] - gap[later]))


def reordering_macros(frame: pd.DataFrame) -> dict:
    """Fig. 7b: reordering of the most exposed quarter in observed authorities and in assembled housing systems."""
    observed = na.authority_reordering(frame)
    systems = na.assembled_systems("matched")
    case = lambda name: systems[systems.case.eq(name)].set_index("target_share")
    centre, low, high = case("median"), case("low"), case("high")
    unconstrained = na.assembled_systems("unconstrained")
    unconstrained = unconstrained[unconstrained.case.eq("median")].set_index("target_share")
    names = {"electricity": "Elec", "gas": "Gas", "current": "Current"}
    m = {"ReorderAuthorities": count(len(observed)), "ReorderMinimum": str(na.SYSTEM_MINIMUM),
         "ReorderSystemSize": str(int(centre.neighbourhoods.iloc[0])), "ReorderDraws": count(na.SYSTEM_DRAWS),
         "ReorderShareMin": pct(observed.electric_heating_share.min(), 0), "ReorderShareMax": pct(observed.electric_heating_share.max(), 0),
         "ReorderScaleNarrow": f"{case('narrow').spread_scale.iloc[0]:.2f}", "ReorderScaleWide": f"{case('wide').spread_scale.iloc[0]:.2f}",
         "ReorderConcentration": f"{centre.concentration.iloc[0]:.2f}", "ReorderConcentrationLow": f"{low.concentration.iloc[0]:.2f}",
         "ReorderConcentrationHigh": f"{high.concentration.iloc[0]:.2f}",
         "ReorderConcentrationUnconstrained": f"{unconstrained.at[.36, 'share_sd_between_neighbourhoods'] ** 2 / (.36 * .64):.2f}",
         "ReorderElecLargerAuthorities": count((observed.replaced_electricity > observed.replaced_gas).sum()),
         "ReorderCrossing": pct(crossing_share(centre), 0), "ReorderCrossingUnconstrained": pct(crossing_share(unconstrained), 0)}
    for key, name in names.items():
        m[f"Reorder{name}Observed"] = pct(observed["replaced_" + key].mean(), 0)
        m[f"Reorder{name}AssembledAtAuthorities"] = pct(
            np.interp(observed.electric_heating_share, centre.index, centre["replaced_" + key]).mean(), 0)
        for system, value in na.NATIONAL_ELECTRIC_HEATING:
            if system in ("England", "France", "United States", "Norway"):
                m[f"Reorder{name}{system.replace(' ', '')}"] = pct(centre.at[round(value / 100, 3), "replaced_" + key], 0)
    for key, name in (("electricity", "Elec"), ("gas", "Gas")):
        for tag, table in (("Low", low), ("High", high), ("Dispersed", case("dispersed")), ("Concentrated", case("concentrated")),
                           ("Narrow", case("narrow")), ("Wide", case("wide")), ("Unconstrained", unconstrained)):
            m[f"Reorder{name}France{tag}"] = pct(table.at[.36, "replaced_" + key], 0)
    # Exact separation of log baseline burden (mean required cost over fitted tenth-percentile income) within authorities.
    a = frame[frame.assessable]
    within = lambda s: s - s.groupby(a.ladcd).transform("mean")
    total = within(np.log(a.p90_S0))
    parts = {"Income": -np.log(a.income_p10), "Size": np.log(a.floor_area), "Intensity": np.log(a.c0 / a.floor_area)}
    shares = {name: float((within(values) * total).sum() / (total ** 2).sum()) for name, values in parts.items()}
    if abs(sum(shares.values()) - 1) > 1e-9:
        raise ValueError("Baseline burden no longer separates exactly into income, floor area and cost per square metre")
    for name, value in shares.items():
        m["Baseline" + name + "Share"] = pct(value, 0)
    m["BaselineHousingShare"] = pct(shares["Size"] + shares["Intensity"], 0)
    # Statements made in the text.
    at = lambda value, key: centre.at[value, "replaced_" + key]
    claims = {"electricity-led reordering exceeds gas-led reordering in observed authorities":
                  observed.replaced_electricity.mean() > observed.replaced_gas.mean() > observed.replaced_current.mean(),
              "electricity-led reordering exceeds gas-led reordering at the English, French and United States mixes":
                  all(at(v, "electricity") > at(v, "gas") for v in (.09, .36, .42)),
              "the order reverses at the Norwegian mix": at(.73, "gas") > at(.73, "electricity"),
              "the two stresses meet between 40% and 65% electric heating": .40 < crossing_share(centre) < .65 and .40 < crossing_share(unconstrained) < .65,
              "reordering is greater where baseline burdens differ less": bool(
                  (case("narrow").replaced_electricity > case("wide").replaced_electricity).all()
                  and (case("narrow").replaced_gas > case("wide").replaced_gas).all()),
              "reordering is greater where electric heating is more concentrated, beyond the English mix": bool(
                  (case("concentrated").replaced_electricity > case("dispersed").replaced_electricity)[case("dispersed").index >= .13].all()
                  and (case("concentrated").replaced_gas > case("dispersed").replaced_gas)[case("dispersed").index >= .13].all()),
              "the range of authority conditions brackets the central case": bool(
                  ((low.replaced_electricity < centre.replaced_electricity) & (centre.replaced_electricity < high.replaced_electricity)).all()),
              "assembled systems reproduce observed authority means within two points": all(
                  abs(np.interp(observed.electric_heating_share, centre.index, centre["replaced_" + key]).mean()
                      - observed["replaced_" + key].mean()) < .02 for key in names)}
    failed = [name for name, ok in claims.items() if not ok]
    if failed:
        raise ValueError("Reordering statements no longer hold: " + ", ".join(failed))
    observed.to_csv(na.DERIVED / "authority-reordering.csv", index=False)
    return m


def other_system_macros(frame: pd.DataFrame) -> dict:
    """Fig. 7b: United States counties and French departements given English burdens by electric-heating share."""
    import other_systems
    table, units = other_systems.load()
    assembled = na.assembled_systems("matched")
    low, high = (assembled[assembled.case.eq(name)].set_index("target_share") for name in ("low", "high"))
    m, claims = {}, {}
    for country, tag in (("united_states", "UnitedStates"), ("france", "France")):
        t, u = table[table.country.eq(country)], units[units.country.eq(country)]
        g = other_systems.groups(table, country)
        m.update({f"Other{tag}Systems": count(len(t)), f"Other{tag}Units": count(len(u)), f"Other{tag}Homes": f"{u.homes.sum() / 1e6:.1f}",
                  f"Other{tag}ShareMin": pct(t.electric_heating_share.min(), 0), f"Other{tag}ShareMax": pct(t.electric_heating_share.max(), 0),
                  f"Other{tag}Concentration": f"{t.concentration.median():.2f}",
                  f"Other{tag}ElectricShare": pct(np.average(u.electric, weights=u.homes), 0),
                  f"Other{tag}OtherFuels": pct(1 - np.average(u.electric + u.gas, weights=u.homes), 0),
                  f"Other{tag}ElectricFlatCorr": f"{t.correlation_electric_multi_unit.median():.2f}".replace("-", "$-$"),
                  f"Other{tag}ElectricIncomeCorr": f"{t.correlation_electric_low_income.median():.2f}".replace("-", "$-$"),
                  f"Other{tag}ElecMean": pct(np.average(t.replaced_electricity, weights=t.homes), 0),
                  f"Other{tag}GasMean": pct(np.average(t.replaced_gas, weights=t.homes), 0)})
        for edge, name in {"united_states": ((.10, "Low"), (.34, "Mid"), (.65, "High")), "france": ((.25, "Low"), (.35, "Mid"))}[country]:
            row = g[np.isclose(g.low, edge)].iloc[0]
            m[f"Other{tag}Elec{name}"], m[f"Other{tag}Gas{name}"] = pct(row.electricity, 0), pct(row.gas, 0)
        for key in ("electricity", "gas"):
            floor = np.interp(g.share, low.index, low["replaced_" + key])
            ceiling = np.interp(g.share, high.index, high["replaced_" + key])
            claims[f"{tag} group means under {key}-led stress lie within the range of English authority conditions"] = bool(
                ((g[key] > floor) & (g[key] < ceiling)).all())
    a = frame[frame.assessable]
    by_authority = a.groupby("ladcd").filter(lambda g: len(g) >= na.SYSTEM_MINIMUM).groupby("ladcd")
    m["EnglandElectricFlatCorr"] = f"{by_authority.apply(lambda g: np.corrcoef(g.electric_heating_share, g.flat_share)[0, 1]).median():.2f}"
    m["EnglandElectricIncomeCorr"] = f"{by_authority.apply(lambda g: np.corrcoef(g.electric_heating_share, np.log(g.income_p10))[0, 1]).median():.2f}".replace("-", "$-$")
    us, fr = table[table.country.eq("united_states")], table[table.country.eq("france")]
    m["OtherFranceElectricFlatNegative"] = count((fr.correlation_electric_multi_unit < 0).sum())
    m["OtherUnitedStatesElectricFlatPositive"] = count((us.correlation_electric_multi_unit > 0).sum())
    claims.update({"electric heating goes with houses in most French departements": fr.correlation_electric_multi_unit.median() < 0,
                   "electric heating goes with multi-unit buildings and lower incomes in most United States counties":
                       us.correlation_electric_multi_unit.median() > 0 and us.correlation_electric_low_income.median() < 0,
                   "electricity-led exceeds gas-led reordering in United States counties below a 50% electric share and not above 65%":
                       float(m["OtherUnitedStatesElecLow"]) > float(m["OtherUnitedStatesGasLow"]) and float(m["OtherUnitedStatesElecHigh"]) < float(m["OtherUnitedStatesGasHigh"]),
                   "electricity-led exceeds gas-led reordering in French departements at the national mix":
                       float(m["OtherFranceElecMid"]) > float(m["OtherFranceGasMid"])})
    failed = [name for name, ok in claims.items() if not ok]
    if failed:
        raise ValueError("Statements on other housing systems no longer hold: " + ", ".join(failed))
    m["OtherMatchPool"] = str(2 * other_systems.MATCH_WINDOW + 1)
    m["OtherDraws"] = str(other_systems.DRAWS)
    m["OtherUnitMinimum"] = str(other_systems.UNIT_MINIMUM)
    return m


def official_rule_macros(kappa_pooled: float) -> dict:
    """Official fuel-poverty rule applied to the exposure inputs (Results and Supplementary Fig. S5)."""
    table, numbers = na.official_rule()
    claims = {"the official England rate is the published 9.9%": abs(100 * numbers["official_rate"] - 9.9) < .06,
              "the rule gives an England rate within two points of the official rate": abs(numbers["rule_rate"] - numbers["official_rate"]) < .02,
              "the rule rate follows official rates across neighbourhoods": numbers["pearson"] > .7,
              "the agreement of exposure with official rates is reproduced": abs(numbers["kappa_exposure_official"] - kappa_pooled) < 1e-9}
    failed = [name for name, ok in claims.items() if not ok]
    if failed:
        raise ValueError("Official-rule statements no longer hold: " + ", ".join(failed))
    na.DERIVED.mkdir(parents=True, exist_ok=True)
    table.to_csv(na.DERIVED / "official-rule-neighbourhoods.csv", index=False)
    return {"OfficialRuleRate": pct(numbers["rule_rate"]), "OfficialRate": pct(numbers["official_rate"]),
            "OfficialRuleCorrelation": f"{numbers['pearson']:.2f}"}


def regional_profiles(a: pd.DataFrame) -> pd.DataFrame:
    """Equal-neighbourhood means of the Fig. 5 variables by region and reference group."""
    use = a[a.group.isin(["hidden", "visible", "comparison"])].copy()
    profile = profile_columns(use)
    profile["regional_price_effect"] = (
        use[["increment_gas_actual", "increment_electricity_actual", "increment_standing_actual"]].sum(axis=1)
        - use[["increment_gas_common", "increment_electricity_common", "increment_standing_common"]].sum(axis=1))
    use = use.assign(**profile)
    variables = ["income_mean", "income_p10", "floor_area", "low_efficiency", "private_renting", "social_renting", "owner_occupied",
                 "flats", "electric_heating", "built_after_1990", "increment_gas_common", "increment_electricity_common",
                 "regional_price_effect"]
    return use, variables


def profile_macros(a: pd.DataFrame) -> dict:
    use, variables = regional_profiles(a)
    t = use.groupby(["region", "group"])[variables].mean().unstack("group")
    hidden = lambda v: t[v]["hidden"]
    comparison = lambda v: t[v]["comparison"]
    visible = lambda v: t[v]["visible"]
    tens = lambda v: f"{round(float(v), -1):,.0f}"
    hundreds = lambda v: f"{round(float(v), -2):,.0f}"
    m = {}
    # Statements that the text makes for every region are asserted here.
    claims = {"lower-end income below comparison": (hidden("income_p10") < comparison("income_p10")).all(),
              "homes larger than comparison": (hidden("floor_area") > comparison("floor_area")).all(),
              "low efficiency above comparison": (hidden("low_efficiency") > comparison("low_efficiency")).all(),
              "fewer post-1990 homes than comparison": (hidden("built_after_1990") < comparison("built_after_1990")).all(),
              "mean income above visible": (hidden("income_mean") > visible("income_mean")).all(),
              "lower-end income above visible": (hidden("income_p10") > visible("income_p10")).all(),
              "homes larger than visible": (hidden("floor_area") > visible("floor_area")).all(),
              "private renting below visible": (hidden("private_renting") < visible("private_renting")).all(),
              "gas increment above both": ((hidden("increment_gas_common") > comparison("increment_gas_common"))
                                           & (hidden("increment_gas_common") > visible("increment_gas_common"))).all()}
    failed = [name for name, ok in claims.items() if not ok]
    if failed:
        raise ValueError("Regional profile statements no longer hold: " + ", ".join(failed))
    higher = hidden("income_mean") > 1.02 * comparison("income_mean")
    lower = hidden("income_mean") < .98 * comparison("income_mean")
    if (set(higher.index[higher]) != {"London", "South East", "East of England", "South West", "East Midlands"}
            or set(lower.index[lower]) != {"North East", "Yorkshire and The Humber"}):
        raise ValueError("Regions named for higher or lower average income in hidden areas have changed")
    m["RegionsHiddenMeanHigher"] = str(int(higher.sum()))
    m["RegionsHiddenMeanLower"] = str(int(lower.sum()))
    m["RegionsHiddenMeanHigherNames"] = ", ".join(sorted(higher.index[higher]))
    m["RegionsHiddenMeanLowerNames"] = ", ".join(sorted(lower.index[lower]))
    for variable, tag in (("income_mean", "Mean"), ("income_p10", "Lower")):
        m["LondonHidden" + tag] = hundreds(t[variable]["hidden"]["London"])
        m["LondonComparison" + tag] = hundreds(t[variable]["comparison"]["London"])
    for region, tag in (("North East", "NorthEast"), ("South East", "SouthEast")):
        m["Floor" + tag + "Hidden"] = f"{t['floor_area']['hidden'][region]:.0f}"
        m["Floor" + tag + "Comparison"] = f"{t['floor_area']['comparison'][region]:.0f}"
    if hidden("floor_area").idxmin() != "North East" or hidden("floor_area").idxmax() != "South East":
        raise ValueError("Home-size extremes moved to other regions")
    for variable, tag in (("low_efficiency", "Epc"), ("private_renting", "Private"), ("built_after_1990", "New")):
        for group in ("hidden", "comparison", "visible"):
            series = 100 * t[variable][group]
            m[f"{tag}{group.capitalize()}Min"], m[f"{tag}{group.capitalize()}Max"] = f"{series.min():.1f}", f"{series.max():.1f}"
    gas, electricity, effect = hidden("increment_gas_common"), hidden("increment_electricity_common"), hidden("regional_price_effect")
    gap = gas - comparison("increment_gas_common")
    m.update({"GasIncrementHiddenMin": tens(gas.min()), "GasIncrementHiddenMax": tens(gas.max()),
              "GasIncrementHiddenMinName": REGION_TEXT[gas.idxmin()], "GasIncrementHiddenMaxName": REGION_TEXT[gas.idxmax()],
              "GasIncrementGapMin": tens(gap.min()), "GasIncrementGapMax": tens(gap.max()),
              "ElecIncrementHiddenMin": f"{electricity.min():.0f}", "ElecIncrementHiddenMax": f"{electricity.max():.0f}",
              "ElecIncrementHiddenMinName": REGION_TEXT[electricity.idxmin()], "ElecIncrementHiddenMaxName": REGION_TEXT[electricity.idxmax()],
              "ElecIncrementVisibleMax": f"{visible('increment_electricity_common').max():.0f}",
              "ElecIncrementVisibleMaxName": REGION_TEXT[visible("increment_electricity_common").idxmax()],
              "RegionalEffectMin": f"{abs(effect.min()):.0f}", "RegionalEffectMax": f"{effect.max():.0f}",
              "RegionalEffectMinName": REGION_TEXT[effect.idxmin()], "RegionalEffectMaxName": REGION_TEXT[effect.idxmax()]})
    exceptions = electricity.index[electricity <= comparison("increment_electricity_common")]
    m["ElecIncrementExceptions"] = ", ".join(REGION_TEXT[r] for r in exceptions)
    by_authority = use.groupby(["ladcd", "group"])[["income_mean", "income_p10", "floor_area"]].mean().unstack("group").dropna()
    m.update({"ProfileAuthorities": count(len(by_authority)),
              "AuthoritiesHiddenLowerEndBelow": count((by_authority["income_p10"]["hidden"] < by_authority["income_p10"]["comparison"]).sum()),
              "AuthoritiesHiddenMeanAbove": count((by_authority["income_mean"]["hidden"] > by_authority["income_mean"]["comparison"]).sum()),
              "AuthoritiesHiddenLarger": count((by_authority["floor_area"]["hidden"] > by_authority["floor_area"]["comparison"]).sum())})
    na.DERIVED.mkdir(parents=True, exist_ok=True)
    stats = bootstrap_means(use.assign(cell=use.region + "|" + use.group), "cell", variables)
    stats[["region", "group"]] = stats.group.str.split("|", expand=True)
    stats.to_csv(na.DERIVED / "regional-profiles.csv", index=False)
    return m


def bootstrap_contrast(table, group, variable, first, second, draws=1000, seed=na.SEED):
    """Difference in equal-neighbourhood means with a whole-MSOA bootstrap stratified by authority."""
    use = table[table[group].isin([first, second])]
    sums = use.groupby(["ladcd", "msoa21cd", group])[variable].sum().unstack(group).fillna(0)
    counts = use.groupby(["ladcd", "msoa21cd", group]).size().unstack(group).reindex(sums.index).fillna(0)
    s, c = sums[[first, second]].to_numpy(float), counts[[first, second]].to_numpy(float)
    point = s[:, 0].sum() / c[:, 0].sum() - s[:, 1].sum() / c[:, 1].sum()
    strata = sums.index.get_level_values(0).to_numpy()
    blocks = [np.flatnonzero(strata == value) for value in pd.unique(strata)]
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(draws):
        pick = np.concatenate([rng.choice(b, len(b)) for b in blocks])
        total = c[pick].sum(axis=0)
        if (total > 0).all():
            sims.append(s[pick, 0].sum() / total[0] - s[pick, 1].sum() / total[1])
    low, high = np.percentile(sims, [2.5, 97.5])
    return point, low, high


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", type=Path, required=True)
    args = parser.parse_args()
    macros, table = values()
    sections = args.paper / "sections"
    (sections / "tables").mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by scripts/england_fuel_risk/national_values.py from the verified England aggregates."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(macros.items())]
    (sections / "values.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if "private" in table:
        (sections / "tables" / "area_context_response.tex").write_text(
            table_one(table, int(na.neighbourhoods().assessable.sum())), encoding="utf-8")
    na.DERIVED.mkdir(parents=True, exist_ok=True)
    table.to_csv(na.DERIVED / "table-1-regions.csv", index=False)
    print(len(macros), "macros;", "Table 1 written" if "private" in table else "Table 1 awaits the extension aggregates")
