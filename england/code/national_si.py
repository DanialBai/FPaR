"""Supplementary figures and tables for the England manuscript, written from the verified aggregates.

    python scripts/england_fuel_risk/national_si.py --paper "<writing repo>/paper1_england"

Figures go to `<paper>/figures_rebuild/fig_s0N_*.pdf`; tables and their numeric macros go to
`<paper>/si/generated/`. The narrative of the Supplementary Information lives in `<paper>/si/`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

import national_analysis as na
import national_figures as nf
import national_values as nv

ALL_STATES = ["S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c", "S6d", "S7", "gas_3x", "electricity_3x", "common_3x", "fixed_100",
              "S7_gas_150", "S7_electricity_150", "S7_both_150"]
TARIFFS = 10  # complete tariff states at the head of ALL_STATES
STATE_LABEL = {**{s: s for s in ALL_STATES[:TARIFFS]},
               "gas_3x": r"Gas $\times3$", "electricity_3x": r"Electricity $\times3$", "common_3x": r"Both $\times3$",
               "fixed_100": r"Standing +\pounds100", "S7_gas_150": r"S7, gas $\times1.5$",
               "S7_electricity_150": r"S7, electricity $\times1.5$", "S7_both_150": r"S7, both $\times1.5$"}
STATE_PLOT = {**{s: s for s in ALL_STATES}, "gas_3x": "Gas ×3", "electricity_3x": "Elec. ×3", "common_3x": "Both ×3",
              "fixed_100": "Standing +£100", "S7_gas_150": "S7 gas ×1.5", "S7_electricity_150": "S7 elec. ×1.5",
              "S7_both_150": "S7 both ×1.5"}
STATE_NOTE = {"S0": "April--September 2021 cap", "S1": "October 2021--March 2022 cap", "S2": "April--September 2022 cap",
              "S3": "Unmitigated October--December 2022 underlying cap",
              "S4": "Energy Price Guarantee unit rates with S3 standing charges", "S6a": "January--March 2026 cap",
              "S6b": "April--June 2026 cap", "S6c": "July--September 2026 cap", "S6d": "October--December 2026 cap",
              "S7": "January--March 2027 cap, set on 25 November 2026",
              "gas_3x": "S0 with gas unit price tripled", "electricity_3x": "S0 with electricity unit price tripled",
              "common_3x": "S0 with both unit prices tripled", "fixed_100": "S0 plus \\pounds100 a year per active meter",
              "S7_gas_150": "S7 with gas unit price raised by 50\\%",
              "S7_electricity_150": "S7 with electricity unit price raised by 50\\%",
              "S7_both_150": "S7 with both unit prices raised by 50\\%"}
RULE_AXIS = 40  # upper limit of both axes of the official-rule figure (%)
REGION_COLOURS = dict(zip(na.REGIONS, ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499"]))


def split_header(header):
    """Turn stacked header cells into two real table rows, so that every text line has one baseline."""
    if "\\shortstack" not in header or "\n" in header:
        return header
    cells = header.rstrip().removesuffix("\\\\").strip().split(" & ")
    top, bottom = [], []
    for cell in cells:
        match = re.fullmatch(r"\\shortstack\{(.*?)\\\\(.*)\}", cell.strip())
        top.append(match.group(1) if match else "")
        bottom.append(match.group(2) if match else cell.strip())
    return row(*top) + "\n" + row(*bottom)


def table(caption, label, colspec, header, rows, notes=None, size="footnotesize", sep="3pt", placement="htbp"):
    header = split_header(header)
    lines = [rf"\begin{{table}}[{placement}]", rf"\centering\{size}\setlength{{\tabcolsep}}{{{sep}}}", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             rf"\begin{{tabular}}{{@{{}}{colspec}@{{}}}}", r"\toprule", header, r"\midrule", *rows, r"\bottomrule",
             r"\end{tabular}}"]
    if notes:
        lines += [r"\medskip", r"\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} " + notes + r"\end{minipage}"]
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def row(*cells):
    return " & ".join(str(c) for c in cells) + r" \\"


def c(value):
    return f"{int(round(value)):,}"


def p(value, digits=1):
    return f"{100 * value:.{digits}f}"


def single_state(a, column):
    cut = a.groupby("ladcd")[column].transform("quantile", q=.75)
    high = a[column].ge(cut)
    return high, high & ~a.official_high


def jaccard(x, y):
    return (x & y).sum() / (x | y).sum()


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------

def build_tables(out: Path) -> dict:
    if na.PUBLIC_DATA:
        raise ValueError("Generating all supplementary tables requires the full analysis tree. For the public figures run python england/reproduce.py.")
    frame = na.neighbourhoods()
    a = frame[frame.assessable].copy()
    core = frame[frame.core_properties.gt(0)]
    lad = na.authorities(frame)
    manifest = json.loads((na.RESULTS / "manifest.json").read_text())
    tabs = pd.read_csv(na.EXTENSION / "regional-tabulations.csv")
    n = frame.core_properties.sum()
    macros = {}
    scopes = [("England", frame)] + [(nv.REGION_TABLE[r], frame[frame.region.eq(r)]) for r in na.REGIONS] + [
        ("Urban", frame[frame.rural_urban.eq("Urban")]), ("Rural", frame[frame.rural_urban.eq("Rural")])]

    # S2 sample accounting
    acc = manifest["cohort_accounting"]
    years = manifest["certificate_years"]
    rows = [row("English certificate events in the release, to 30 June 2026", c(sum(y["retained"] for y in years)), "--"),
            row("Certificate events in the analysis window", c(manifest["common_window_source_certificates"]), c(sum(y["retained"] for y in years))),
            row("Latest properties selected", c(acc["primary_selected"]), c(acc["archive_selected"])),
            row("Coverage sample", c(acc["primary_coverage_properties"]), c(acc["archive_coverage_properties"])),
            row("Cost-eligible gas/electricity properties", c(acc["primary_cost_eligible"]), c(acc["archive_cost_eligible"])),
            row("Core properties with a calibrated income distribution", c(n), c(frame.core_properties_full_archive.sum()))]
    (out / "table_sample.tex").write_text(table(
        "Certificate events, latest selected properties and analytical samples in England.", "tab:supp-sample", "lrr",
        row("Stage", "From 1 April 2012 (primary)", "From 2008 (sensitivity)"), rows,
        "Both windows close on 30 June 2026 and use the November 2026 bulk release. The coverage sample retains the latest certificate of each property after exclusion and geography checks. Cost-eligible properties have every positive-cost service supplied by mains gas or electricity and a regional tariff. Six LSOAs with complex boundary changes and twenty others in their calibration MSOAs have no calibrated income distribution."), encoding="utf-8")

    # S3 coverage by region
    rows = []
    for name, g in scopes:
        cov = g.coverage_properties.sum()
        rows.append(row(name, c(len(g)), c(g.assessable.sum()), p(g.assessable.mean()), c(cov), c(g.core_properties.sum()),
                        p(g.core_properties.sum() / cov), p(g.coverage_heating_oil.sum() / cov),
                        p(g.coverage_heat_network_or_community.sum() / cov)))
    rows.insert(1, r"\midrule"); rows.insert(11, r"\midrule")
    (out / "table_coverage.tex").write_text(table(
        "Neighbourhood support and fuel coverage by region and by rural or urban class.", "tab:supp-coverage", "lrrrrrrrr",
        row("Scope", "LSOAs", "Assessable", "(\\%)", "Coverage", "Core", "Core (\\%)", "Oil (\\%)", "Heat network (\\%)"), rows,
        "Assessable LSOAs have at least half of their coverage properties in the core and lie in an authority where both measures vary. Core, oil and heat-network columns are shares of coverage properties; the remainder comprises other fuels and properties with partial or unsupported service mappings. Rural and urban classes follow the ONS 2021 classification of each LSOA."), encoding="utf-8")

    # S4 scenarios and reference tariff
    ref = pd.read_csv(na.EXTENSION / "england-reference-tariff.csv").set_index(["scenario_id", "fuel"])
    rows = []
    for s in ALL_STATES[:TARIFFS]:
        rows.append(row(s, STATE_NOTE[s], f"{ref.at[(s, 'gas'), nf_unit()]:.2f}", f"{ref.at[(s, 'electricity'), nf_unit()]:.2f}",
                        f"{ref.at[(s, 'gas'), nf_standing()]:.1f}", f"{ref.at[(s, 'electricity'), nf_standing()]:.1f}",
                        f"{ref.at[(s, 'gas'), nf_unit()] / ref.at[('S0', 'gas'), nf_unit()]:.2f}",
                        f"{ref.at[(s, 'electricity'), nf_unit()] / ref.at[('S0', 'electricity'), nf_unit()]:.2f}"))
    (out / "table_tariffs.tex").write_text(table(
        "Complete tariff states and the England reference tariff.", "tab:supp-tariffs",
        "l>{\\raggedright\\arraybackslash}p{0.36\\linewidth}rrrrrr",
        row("State", "Definition", "\\shortstack{Gas\\\\(p/kWh)}", "\\shortstack{Electricity\\\\(p/kWh)}", "\\shortstack{Gas standing\\\\(p/day)}",
            "\\shortstack{Electricity\\\\standing (p/day)}", "\\shortstack{Gas\\\\ratio}", "\\shortstack{Electricity\\\\ratio}"), rows,
        "Direct Debit, single-register electricity, including value-added tax at 5\\%, except that electricity carries none in S6d and S7. The reference tariff is the mean of the regional components weighted by each Ofgem region's core properties; the primary analysis applies each property's own regional tariff. Ratios are to the matching S0 component.", sep="2.6pt"), encoding="utf-8")

    # S5 method composition and electric systems by region
    rows = []
    for name, g in scopes[:10]:
        w = g.core_properties.sum()
        s = lambda col: p(g[col].sum() / w) if col in g else "0.0"
        electric = g["n__price_carrier__electricity"].sum()
        rows.append(row(name, s("n__method__rdsap_2012_inferred"), s("n__method__rdsap_10_inferred"), s("n__method__sap_2012_inferred"),
                        s("n__method__sap_10_inferred"), s("n__transition_flag__True"), p(electric / w),
                        p(g["n__electric_system__storage"].sum() / electric), p(g["n__electric_system__direct_or_other"].sum() / electric),
                        p(g["n__electric_system__heat_pump"].sum() / electric)))
    rows.insert(1, r"\midrule")
    (out / "table_methods.tex").write_text(table(
        "Inferred assessment method and electric heating systems in the core sample (\\% of core properties unless stated).",
        "tab:supp-methods", "lrrrrrrrrr",
        row("Scope", "\\shortstack{RdSAP\\\\2012}", "\\shortstack{RdSAP\\\\10}", "\\shortstack{SAP\\\\2012}", "\\shortstack{SAP\\\\10.2}",
            "\\shortstack{Transition\\\\window}", "\\shortstack{Electric\\\\main fuel}", "\\shortstack{Storage\\\\(\\% of electric)}",
            "\\shortstack{Direct or other\\\\(\\% of electric)}", "\\shortstack{Heat pump\\\\(\\% of electric)}"), rows,
        "Method families are inferred from report type and lodgement date. The transition window contains Full SAP certificates lodged from 15 June 2022 to 15 June 2023. Electric systems are classified from the main-heating description of properties whose main fuel is electricity."), encoding="utf-8")
    macros["CoreHeatPumps"] = c(frame["n__electric_system__heat_pump"].sum())
    macros["CoreHeatPumpShare"] = p(frame["n__electric_system__heat_pump"].sum() / n)
    macros["CoreElectricShare"] = p(frame["n__price_carrier__electricity"].sum() / n)
    macros["ElectricHeatPumpShare"] = p(frame["n__electric_system__heat_pump"].sum() / frame["n__price_carrier__electricity"].sum())
    macros["TransitionWindowProperties"] = c(frame["n__transition_flag__True"].sum())

    # price states
    rows = []
    for s in ALL_STATES:
        rows.append(row(STATE_LABEL[s], STATE_NOTE[s], p(frame["above10_" + s].sum() / n), p(frame["above20_" + s].sum() / n),
                        p(frame["mass_" + s].sum() / n), p(np.average(core["p90_" + s], weights=core.core_properties)),
                        c(nv.half_risk(frame, s).sum())))
    rows.insert(TARIFFS, r"\midrule")
    (out / "table_states.tex").write_text(table(
        "Seventeen price states on the fixed England baseline.", "tab:supp-states", "l>{\\raggedright\\arraybackslash}p{0.36\\linewidth}rrrrr",
        row("State", "Definition", "\\shortstack{P90 burden\\\\$\\geq10\\%$ (\\%)}", "\\shortstack{P90 burden\\\\$\\geq20\\%$ (\\%)}",
            "\\shortstack{Mean\\\\probability (\\%)}", "\\shortstack{Mean P90\\\\burden (\\%)}", "\\shortstack{Half-risk\\\\LSOAs}"), rows,
        f"Shares and means are over the {c(n)} core properties under actual-region Direct Debit tariffs. Mean probability integrates over the fitted local income distributions. Half-risk LSOAs sum, over authorities, the neighbourhoods carrying half of each authority's modelled exceedance mass, of {c(len(core))} with core properties.", sep="2.6pt"), encoding="utf-8")

    # S9 critical multipliers by region
    rows = []
    for name, g in [("England", core)] + [(nv.REGION_TABLE[r], core[core.region.eq(r)]) for r in na.REGIONS]:
        e = 1 + (.1 - g.p90_S0) / (g.electricity_share_s0 * g.p90_S0)
        gas = 1 + (.1 - g.p90_S0) / ((1 - g.electricity_share_s0) * g.p90_S0)
        common = .1 / g.p90_S0
        q = lambda s: f"{s.median():.2f} ({s.quantile(.25):.2f}--{s.quantile(.75):.2f})"
        rows.append(row(name, c(len(g)), p((g.p90_S0 >= .1).mean()), q(gas), q(e), q(common), p(g.electricity_share_s0.median())))
    rows.insert(1, r"\midrule")
    (out / "table_multipliers.tex").write_text(table(
        "Structural critical unit-price multipliers of neighbourhoods.", "tab:supp-multipliers", "lrrrrrr",
        row("Scope", "LSOAs", "\\shortstack{At 10\\%\\\\at S0 (\\%)}", "Gas only", "Electricity only", "Common", "\\shortstack{Electricity\\\\cost share (\\%)}"), rows,
        "Medians with interquartile ranges across LSOAs with core properties. A multiplier is the factor by which the stated unit price, with the other price and standing charges at S0, brings mean LSOA P90 burden to 10\\%; values at or below one denote neighbourhoods already at 10\\% under S0. The last column is the median electricity share of S0 required cost."), encoding="utf-8")

    # S10 hidden counts and agreement
    rows = []
    for name, g in [("England", lad)] + [(nv.REGION_TABLE[r], lad[lad.region.eq(r)]) for r in na.REGIONS]:
        ga = a if name == "England" else a[a.ladcd.isin(g.ladcd)]
        nn = len(ga)
        observed = (ga.visible.sum() + ga.comparison.sum()) / nn
        expected = ((g.high * g.official_high + (g.assessable - g.high) * (g.assessable - g.official_high)) / g.assessable).sum() / nn
        rows.append(row(name, c(len(g)), c(nn), c(g.high.sum()), c(g.hidden.sum()), p(g.hidden.sum() / g.high.sum()), c(g.visible.sum()),
                        c(g.expected_overlap.sum()), f"{(observed - expected) / (1 - expected):.2f}", c(ga.mirror.sum()), c(ga.comparison.sum())))
    rows.insert(1, r"\midrule")
    for key in ("Urban", "Rural"):
        ga = a[a.rural_urban.eq(key)]
        rows.append(row(key, "--", c(len(ga)), c(ga.reference_high.sum()), c(ga.reference_hidden.sum()),
                        p(ga.reference_hidden.sum() / ga.reference_high.sum()), c(ga.visible.sum()), "--", "--", c(ga.mirror.sum()), c(ga.comparison.sum())))
    rows.insert(11, r"\midrule")
    macros["LondonHiddenShare"] = p(lad[lad.region.eq("London")].hidden.sum() / lad[lad.region.eq("London")].high.sum())
    (out / "table_hidden.tex").write_text(table(
        "Reference groups and agreement between the two local upper quarters.", "tab:supp-hidden", "lrrrrrrrrrr",
        row("Scope", "LADs", "Assessable", "High", "Hidden", "(\\%)", "Visible", "\\shortstack{Expected\\\\overlap}", "$\\kappa$", "Mirror", "Comparison"), rows,
        "High areas are in the upper quarter of mean reference FPaR within their authority; hidden areas are the subset below the authority's upper quarter of official fuel poverty, and visible areas the subset within it. Expected overlap sums $r_ah_a/n_a$ over authorities. Cohen's $\\kappa$ uses within-authority expected agreement. Rural and urban rows classify neighbourhoods within their own, usually mixed, authorities."), encoding="utf-8")

    # S11 fixed-group reach
    rows = []
    for s in ALL_STATES:
        rows.append(row(STATE_LABEL[s], *[p(a.loc[a.group.eq(g), "p90_" + s].ge(.1).mean()) for g in ("hidden", "visible", "comparison", "mirror")],
                        *[p(a.loc[a.group.eq(g), "p90_" + s].mean()) for g in ("hidden", "visible", "comparison", "mirror")]))
    rows.insert(TARIFFS, r"\midrule")
    (out / "table_fixed_groups.tex").write_text(table(
        "Response of the fixed reference groups across the seventeen states.", "tab:supp-fixed-groups", "lrrrrrrrr",
        row("State", "\\multicolumn{4}{c}{LSOAs with mean P90 burden $\\geq10\\%$ (\\%)}", "\\multicolumn{4}{c}{Mean of LSOA mean P90 burden (\\%)}") + "\n"
        + r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" + "\n" + row("", "Hidden", "Visible", "Comparison", "Mirror", "Hidden", "Visible", "Comparison", "Mirror"), rows,
        f"Groups are fixed by the equal-weight S1--S3 reference: hidden ({c(a.reference_hidden.sum())}), visible ({c(a.visible.sum())}), comparison ({c(a.comparison.sum())}) and mirror ({c(a.mirror.sum())}) areas."), encoding="utf-8")

    # S12 block model
    blocks = na.mechanism_blocks()
    names = {"income_tail": "Lower-income tail", "housing_need_fabric": "Housing need and fabric",
             "fuel_price_transmission": "Fuel-price transmission", "tenure_limited_control_proxy": "Tenure or limited-control proxies"}
    orders = pd.read_csv(na.DERIVED / "mechanism-block-orders.csv")
    rows = []
    for key in sorted(names, key=lambda k: -blocks["block_share"][k]):
        inc = orders[orders.block_id.eq(key)].cv_r2_increment
        rows.append(row(names[key], len(blocks["predictors"][key]), f"{blocks['block_cv_r2'][key]:.3f}", p(blocks["block_share"][key]),
                        f"{inc.min():.3f}--{inc.max():.3f}"))
    rows += [r"\midrule", row("Controls and authority effects alone", len(blocks["controls"]), f"{blocks['control_cv_r2']:.3f}", "--", "--"),
             row("All blocks", "", f"{blocks['full_cv_r2']:.3f}", "100.0", "--")]
    (out / "table_blocks.tex").write_text(table(
        "Cross-validated contribution of four predictor blocks to the exposure--visibility gap.", "tab:supp-blocks", "lrrrr",
        row("Block", "Predictors", "\\shortstack{Out-of-sample\\\\$R^2$ increment}", "\\shortstack{Share of added\\\\information (\\%)}", "\\shortstack{Range over\\\\entry orders}"), rows,
        f"Ordinary least squares on {c(blocks['neighbourhoods'])} assessable LSOAs in {c(blocks['msoas'])} MSOAs with local-authority effects; five folds keep MSOAs intact and are stratified by authority. Increments are averaged over the 24 entry orders. Controls are core support and the composition of inferred assessment methods. The in-sample $R^2$ is {blocks['in_sample_r2']:.3f}. Cost increments in the fuel block are expressed relative to fitted mean income. The shares partition predictive information among correlated blocks and carry no causal interpretation."), encoding="utf-8")

    # S13-S14 regional profiles
    stats = pd.read_csv(na.DERIVED / "regional-profiles.csv")
    def cell(region, group, variable, scale, digits):
        s = stats[(stats.region.eq(region)) & (stats.group.eq(group)) & (stats.variable.eq(variable))].iloc[0]
        return f"{scale * s['mean']:,.{digits}f} ({scale * s['low']:,.{digits}f}--{scale * s['high']:,.{digits}f})"
    def profile_table(variables, name, caption, label, notes):
        rows = []
        for region in na.REGIONS:
            for i, group in enumerate(("hidden", "visible", "comparison")):
                rows.append(row(nv.REGION_TABLE[region] if i == 0 else "", group.capitalize(),
                                c(stats[(stats.region.eq(region)) & (stats.group.eq(group))].n.iloc[0]),
                                *[cell(region, group, v, s, d) for v, _, s, d in variables]))
            rows.append(r"\addlinespace[2pt]")
        text = table(caption, label, "ll" + "r" * (len(variables) + 1), row("Region", "Group", "LSOAs", *[h for _, h, _, _ in variables]), rows[:-1], notes,
                     size="scriptsize", sep="2.4pt")
        (out / name).write_text(text, encoding="utf-8")
    profile_table([("income_mean", "Mean income (\\pounds k)", 1e-3, 1), ("income_p10", "P10 income (\\pounds k)", 1e-3, 1), ("floor_area", "Floor area (m$^2$)", 1, 0),
                   ("low_efficiency", "EPC E--G (\\%)", 100, 1), ("built_after_1990", "Post-1990 (\\%)", 100, 1), ("private_renting", "Private rent (\\%)", 100, 1)],
                  "table_profiles_housing.tex", "Income and housing profiles of the reference groups by region.", "tab:supp-profiles-housing",
                  "Equal-LSOA means with 95\\% intervals from 1,000 whole-MSOA bootstrap draws within local authorities. Groups are assigned within each neighbourhood's own authority. Article Fig.~5b gives the cost increments of the same groups.")

    # S15 income benchmark
    rows = []
    for name, g in [("England", a)] + [(nv.REGION_TABLE[r], a[a.region.eq(r)]) for r in na.REGIONS]:
        cells = []
        for group in ("hidden", "visible", "comparison"):
            sub = g[g.group.eq(group)]
            cells += [c(len(sub)), p((sub.income_mean > 34500).mean())]
        rows.append(row(name, *cells, p((g.income_mean > 34500).mean())))
    rows.insert(1, r"\midrule")
    (out / "table_benchmark.tex").write_text(table(
        "Neighbourhoods with fitted mean income above the national benchmark of \\pounds34,500.", "tab:supp-benchmark", "lrrrrrrr",
        row("Scope", "Hidden", "(\\%)", "Visible", "(\\%)", "Comparison", "(\\%)", "All assessable (\\%)"), rows,
        "The benchmark is the ONS median of MSOA mean equivalised disposable household income after housing costs in England and Wales, FYE 2023. Percentages give the share of each group's LSOAs whose fitted mean exceeds it; this is an equally weighted area-level comparison."), encoding="utf-8")

    # S16 state composition
    high0, hidden0 = single_state(a, "p90_S0")
    rows, composition = [], []
    for s in ALL_STATES:
        high, hidden = single_state(a, "p90_" + s)
        record = {"state": s, "rho_reference": spearmanr(a.fpar90, a["p90_" + s]).statistic, "rho_s0": spearmanr(a.p90_S0, a["p90_" + s]).statistic,
                  "hidden": int(hidden.sum()), "entering": int((hidden & ~a.reference_hidden).sum()),
                  "jaccard_reference": jaccard(hidden, a.reference_hidden), "jaccard_s0": jaccard(hidden, hidden0)}
        composition.append(record)
        rows.append(row(STATE_LABEL[s], f"{record['rho_reference']:.3f}", f"{record['rho_s0']:.3f}", c(record["hidden"]), c(record["entering"]),
                        p(record["entering"] / record["hidden"]), f"{record['jaccard_reference']:.3f}", f"{record['jaccard_s0']:.3f}"))
    rows.insert(TARIFFS, r"\midrule")
    composition = pd.DataFrame(composition)
    composition.to_csv(na.DERIVED / "state-composition.csv", index=False)
    (out / "table_composition.tex").write_text(table(
        "Neighbourhood rank agreement and single-state hidden groups across the seventeen states.", "tab:supp-composition", "lrrrrrrr",
        row("State", "\\shortstack{$\\rho$ with\\\\reference}", "\\shortstack{$\\rho$ with\\\\S0}", "Hidden", "Entering", "(\\%)", "\\shortstack{Jaccard with\\\\reference}", "\\shortstack{Jaccard\\\\with S0}"), rows,
        f"Spearman correlations compare assessable-LSOA mean P90 burden under each state with mean reference FPaR and with S0 burden. Single-state hidden groups reapply the within-authority upper-quarter rule to each state's mean P90 burden, with the official boundary unchanged; entering areas are absent from the reference hidden group of {c(a.reference_hidden.sum())}."), encoding="utf-8")
    tariffs = composition.set_index("state").loc[ALL_STATES[1:TARIFFS]]
    macros["TariffRhoMin"] = f"{tariffs.rho_reference.min():.2f}"
    macros["TariffJaccardMin"] = f"{tariffs.jaccard_reference.min():.2f}"
    macros["TariffJaccardMax"] = f"{tariffs.jaccard_reference.max():.2f}"
    macros["SzeroHiddenJaccard"] = f"{composition.set_index('state').at['S0', 'jaccard_reference']:.3f}"
    macros["CommonThreeJaccardSzero"] = f"{composition.set_index('state').at['common_3x', 'jaccard_s0']:.3f}"

    # S17 membership counts by region
    rows = []
    for name, g in [("England", a)] + [(nv.REGION_TABLE[r], a[a.region.eq(r)]) for r in na.REGIONS]:
        cells = [c(g.reference_hidden.sum())]
        for s in ("electricity_3x", "gas_3x"):
            m = g[s + "_membership"]
            hidden = (m.eq("retained") | m.eq("entering")).sum()
            cells += [c(hidden), c(m.eq("retained").sum()), c(m.eq("entering").sum()), c(m.eq("exiting").sum()), p(m.eq("entering").sum() / hidden)]
        rows.append(row(name, *cells))
    rows.insert(1, r"\midrule")
    (out / "table_membership.tex").write_text(table(
        "Retained, entering and exiting neighbourhoods under single-fuel threefold prices.", "tab:supp-membership", "lrrrrrrrrrrr",
        row("", "", "\\multicolumn{5}{c}{Electricity $\\times3$}", "\\multicolumn{5}{c}{Gas $\\times3$}") + "\n" + r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}" + "\n"
        + row("Scope", "Reference", "Hidden", "Retained", "Entering", "Exiting", "Entry (\\%)", "Hidden", "Retained", "Entering", "Exiting", "Entry (\\%)"), rows,
        "Entry is the share of the single-state hidden group absent from the reference hidden group. Every entering area lies below both reference cut-offs, and no exiting area remains in its authority's upper quarter of single-state burden.", sep="2.6pt"), encoding="utf-8")

    # S18 membership profiles
    below = a[~a.official_high].copy()
    below = below.assign(**nf.profile_columns(below))
    below["heat_pump"] = below["n__electric_system__heat_pump"] / below.core_properties
    below["state_burden"] = below.p90_electricity_3x
    below["reference_exposure"] = below.fpar90
    variables = [("electric_heating", "Electric main heating (\\%)", 100, 1), ("heat_pump", "Heat pumps (\\%)", 100, 1), ("flats", "Flats (\\%)", 100, 1),
                 ("built_after_1990", "Built after 1990 (\\%)", 100, 1), ("low_efficiency", "EPC E--G (\\%)", 100, 1),
                 ("private_renting", "Private renting (\\%)", 100, 1), ("social_renting", "Social renting (\\%)", 100, 1),
                 ("owner_occupied", "Owner-occupied (\\%)", 100, 1), ("floor_area", "Floor area (m$^2$)", 1, 0), ("income_mean", "Mean income (\\pounds)", 1, 0),
                 ("income_p10", "Lower-end income (\\pounds)", 1, 0), ("increment_gas_common", "Gas increment (\\pounds/year)", 1, 0),
                 ("increment_electricity_common", "Electricity increment (\\pounds/year)", 1, 0),
                 ("reference_exposure", "Mean reference FPaR (\\%)", 100, 1), ("state_burden", "Mean P90 burden, electricity $\\times3$ (\\%)", 100, 1)]
    stats = nf.bootstrap_means(below, "electricity_3x_membership", [v for v, *_ in variables]).set_index(["variable", "group"])
    order = ["retained", "entering", "exiting", "below_both"]
    rows = [row(label, *[f"{scale * stats.at[(v, g), 'mean']:,.{d}f} ({scale * stats.at[(v, g), 'low']:,.{d}f}--{scale * stats.at[(v, g), 'high']:,.{d}f})" for g in order])
            for v, label, scale, d in variables]
    counts = below.electricity_3x_membership.value_counts()
    (out / "table_membership_profiles.tex").write_text(table(
        "Profiles of the electricity-only transition groups.", "tab:supp-membership-profiles", "lrrrr",
        row("Variable", *[f"\\shortstack{{{n_}\\\\($n=$~{c(counts[g])})}}" for g, n_ in zip(order, ("Retained", "Entering", "Exiting", "Comparison"))]), rows,
        "Equal-LSOA means across England with 95\\% intervals from 1,000 whole-MSOA bootstrap draws stratified by local authority. The comparison group lies below both reference cut-offs and does not enter. Increments use the England reference tariff, averaged over S1--S3 relative to S0.", size="scriptsize"), encoding="utf-8")

    # S19 classification sensitivity
    rows = []
    for quantile, name in ((2 / 3, "Upper third"), (.75, "Upper quarter (primary)"), (.8, "Upper fifth")):
        g = a.groupby("ladcd")
        cut = lambda col: g[col].transform("quantile", q=quantile)
        below_official = a.official_fuel_poverty_rate.lt(cut("official_fuel_poverty_rate"))
        high = a.fpar90.ge(cut("fpar90"))
        hidden = high & below_official
        entry = {}
        for s in ("gas_3x", "electricity_3x"):
            state_hidden = a["p90_" + s].ge(cut("p90_" + s)) & below_official
            entry[s] = (state_hidden & ~hidden).sum() / state_hidden.sum()
        rows.append(row("Local cut-off", name, c(len(a)), c(high.sum()), c(hidden.sum()), p(hidden.sum() / high.sum()), p(entry["gas_3x"]), p(entry["electricity_3x"])))
        macros["HiddenShare" + {"Upper third": "Third", "Upper quarter (primary)": "Quarter", "Upper fifth": "Fifth"}[name]] = p(hidden.sum() / high.sum())
    rows.append(r"\midrule")
    floors = pd.read_csv(na.RESULTS / "support-threshold-sensitivity.csv")
    for _, r_ in floors[floors.scope.eq("England")].iterrows():
        rows.append(row("Minimum core support", f"{100 * r_.minimum_core_share:.0f}\\%" + (" (primary)" if r_.minimum_core_share == .5 else ""), c(r_.assessable),
                        c(r_.reference_high), c(r_.reference_hidden), p(r_.hidden_fraction_of_high), p(r_.gas_3x_entrant_fraction_of_stress_hidden),
                        p(r_.electricity_3x_entrant_fraction_of_stress_hidden)))
    rows.append(r"\midrule")
    history = pd.read_csv(na.RESULTS / "history-window-sensitivity.csv")
    for _, r_ in history[history.scope.eq("England")].iterrows():
        rows.append(row("Certificate window", "From 1 April 2012 (primary)" if r_.start_window.startswith("2012") else "From 2008", c(r_.assessable),
                        c(r_.reference_high), c(r_.reference_hidden), p(r_.hidden_fraction_of_high), p(r_.gas_3x_entrant_fraction_of_stress_hidden),
                        p(r_.electricity_3x_entrant_fraction_of_stress_hidden)))
    (out / "table_classification.tex").write_text(table(
        "Sensitivity of the hidden share and of single-fuel entry to classification choices.", "tab:supp-classification", "llrrrrrr",
        row("Choice", "Setting", "Assessable", "High", "Hidden", "Hidden (\\%)", "\\shortstack{Gas $\\times3$\\\\entry (\\%)}", "\\shortstack{Electricity $\\times3$\\\\entry (\\%)}"), rows,
        "Cut-offs apply to both measures within each authority. Support floors change which LSOAs are assessable before cut-offs are recomputed. The 2008 window repeats property selection, eligibility, repricing and exposure with the full register history."), encoding="utf-8")

    # S20 one-factor sensitivities
    def alt(column_values, label, setting):
        work = a.assign(alt=column_values)
        high, hidden = single_state(work, "alt")
        return row(label, setting, f"{spearmanr(a.fpar90, work.alt).statistic:.3f}", c(hidden.sum()), f"{jaccard(high, a.reference_high):.3f}",
                   f"{jaccard(hidden, a.reference_hidden):.3f}")
    rows = [alt(a.p90_S1, "Reference weights", "S1 only"), alt(a.p90_S2, "", "S2 only"), alt(a.p90_S3, "", "S3 only"),
            alt(a.fpar90_S1S2, "", "S1 and S2 equally"), alt(a.fpar90_S1S3, "", "S1 and S3 equally"), alt(a.fpar90_S2S3, "", "S2 and S3 equally"),
            alt(a.fpar90_S1_heavy, "", "0.8 on S1"), alt(a.fpar90_S2_heavy, "", "0.8 on S2"), alt(a.fpar90_S3_heavy, "", "0.8 on S3"), r"\midrule",
            alt(a.fpar90 * a.msoa_income_mean / a.msoa_income_upper, "Income anchor", "Upper MSOA confidence limit"),
            alt(a.fpar90 * a.msoa_income_mean / a.msoa_income_lower, "", "Lower MSOA confidence limit"), r"\midrule",
            alt(a.fpar90_common, "Price geography", "England reference tariff"), r"\midrule",
            alt(a.fpar90_sample_valid10.fillna(a.fpar90), "EPC validity", "Certificates within ten years"),
            alt(a.fpar90_sample_strict_uprn.fillna(a.fpar90), "Property identity", "Strict UPRN sample")]
    (out / "table_one_factor.tex").write_text(table(
        "One-factor sensitivities of neighbourhood exposure ranks and hidden membership.", "tab:supp-one-factor", "llrrrr",
        row("Factor", "Alternative", "\\shortstack{$\\rho$ with\\\\primary}", "Hidden", "\\shortstack{High-quarter\\\\Jaccard}", "\\shortstack{Hidden\\\\Jaccard}"), rows,
        f"Each row recomputes mean reference exposure for the {c(len(a))} assessable LSOAs, reapplies the within-authority comparison and compares it with the primary specification ({c(a.reference_hidden.sum())} hidden areas). Income-anchor rows rescale every fitted distribution in an MSOA to the published confidence limit. Ten-year validity retains {p(frame.count_sample_valid10.sum() / n)}\\% of core properties and the strict-UPRN sample {p(frame.count_sample_strict_uprn.sum() / n)}\\%."), encoding="utf-8")
    weights = nv.weight_sensitivity(a)
    macros["ValidityJaccard"] = f"{jaccard(single_state(a.assign(alt=a.fpar90_sample_valid10.fillna(a.fpar90)), 'alt')[1], a.reference_hidden):.3f}"
    macros["CommonPriceJaccard"] = f"{jaccard(single_state(a.assign(alt=a.fpar90_common), 'alt')[1], a.reference_hidden):.3f}"
    macros["IncomeAnchorJaccard"] = f"{min(jaccard(single_state(a.assign(alt=a.fpar90 * a.msoa_income_mean / a[col]), 'alt')[1], a.reference_hidden) for col in ('msoa_income_upper', 'msoa_income_lower')):.3f}"
    macros["StrictUprnJaccard"] = f"{jaccard(single_state(a.assign(alt=a.fpar90_sample_strict_uprn.fillna(a.fpar90)), 'alt')[1], a.reference_hidden):.3f}"

    # S23 authority gradients
    validation = pd.read_csv(na.RESULTS / "authority-validation.csv").set_index("scope").loc["England"]
    lad["entry_difference"] = lad.electricity_3x_entering / lad.electricity_3x_hidden - lad.gas_3x_entering / lad.gas_3x_hidden
    lad_extra = a.groupby("ladcd").agg(income_mean=("income_mean", "median"), electric_iqr=("electricity_share_s0", lambda s: s.quantile(.75) - s.quantile(.25)),
                                       reach_s0=("above10_S0", "sum"), core=("core_properties", "sum"))
    lad = lad.join(lad_extra, on="ladcd")
    lad["reach_s0"] = lad.reach_s0 / lad.core
    lad.to_csv(na.DERIVED / "authority-gradients.csv", index=False)
    macros["EntrySpreadRho"] = f"{spearmanr(lad.dropna(subset=['entry_difference']).electric_iqr, lad.dropna(subset=['entry_difference']).entry_difference).statistic:.2f}"
    macros["HiddenIncomeRho"] = f"{spearmanr(lad.dropna(subset=['hidden_share']).income_mean, lad.dropna(subset=['hidden_share']).hidden_share).statistic:.2f}"
    macros["WithinAuthorityRankMedian"] = f"{validation.baseline_crisis_rank_median:.2f}"

    # official rule applied to the exposure inputs (Fig. S5)
    rule_table, rule = na.official_rule()
    macros["OfficialRuleAxisLimit"] = str(RULE_AXIS)
    macros["OfficialRuleBeyondAxis"] = c((100 * rule_table.rule_rate).gt(RULE_AXIS).sum())
    macros.update({"OfficialRuleNeighbourhoods": c(rule["neighbourhoods"]), "OfficialRuleProperties": c(rule["properties"]),
                   "OfficialRuleLine": c(rule["income_line"]), "OfficialRuleMedianIncome": c(rule["median_income"]),
                   "OfficialRuleSpearman": f"{rule['spearman']:.2f}", "OfficialRuleAuthorities": c(rule["authorities"]),
                   "OfficialRuleAuthorityCorrelation": f"{rule['authority_pearson']:.2f}",
                   "OfficialRuleAuthorityDifference": f"{100 * rule['authority_mean_absolute_difference']:.1f}",
                   "OfficialRuleHidden": c(rule["rule_hidden"]), "OfficialRuleHiddenShare": p(rule["rule_hidden_share"]),
                   "OfficialRuleKappa": f"{rule['kappa_exposure_rule']:.2f}"})
    (out / "si_values.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())) + "\n", encoding="utf-8")
    return {"frame": frame, "a": a, "lad": lad, "tabs": tabs, "weights": weights, "composition": composition}


def nf_unit():
    return "unit_rate_p_per_kwh_inc_vat"


def nf_standing():
    return "standing_p_per_day_inc_vat"


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

def figures(output: Path, data: dict) -> None:
    frame, a, lad, tabs = data["frame"], data["a"], data["lad"], data["tabs"]
    core = frame[frame.core_properties.gt(0)]
    shapes, outline = nf._shapes()
    short = na.REGION_SHORT

    # S3 exposure distributions and categories
    fig = plt.figure(figsize=(7.2, 4.6))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.05, 1, 1], left=.13, right=.985, top=.93, bottom=.12, wspace=.62)
    ax = fig.add_subplot(grid[0])
    order = a.groupby("region").fpar90.median().sort_values().index.tolist()
    ax.boxplot([100 * a.loc[a.region.eq(r), "fpar90"] for r in order], vert=False, widths=.6, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=nf.PALE_ORANGE, edgecolor=nf.HIDDEN_OUTLINE, linewidth=.7), medianprops=dict(color=nf.DARK, linewidth=1.1),
               whiskerprops=dict(color=nf.HIDDEN_OUTLINE, linewidth=.7), capprops=dict(color=nf.HIDDEN_OUTLINE, linewidth=.7))
    ax.set_yticks(range(1, len(order) + 1), [short[r] for r in order]); ax.set_xlabel("Mean reference FPaR of LSOAs (%)")
    ax.tick_params(axis="y", length=0); nf.clean_axes(ax, "x"); nf.panel_label(ax, "a", x=-.62, y=1.01)
    groups = [("property_type", "Dwelling type", {"house": "House", "bungalow": "Bungalow", "flat": "Flat", "maisonette": "Maisonette"}),
              ("epc_band", "EPC band", {k: k for k in "BCDEFG"}),
              ("tenure_proxy", "Tenure proxy", {"owner_occupied": "Owner-occupied", "private_rented": "Private rent", "social_rented": "Social rent"}),
              ("electric_system", "Main heating", {"not_electric": "Mains gas", "storage": "Electric storage", "direct_or_other": "Electric direct/other", "heat_pump": "Heat pump"})]
    labels, fpar, s0, s3, breaks = [], [], [], [], []
    for dimension, title, mapping in groups:
        t = tabs[tabs.table.eq("category__" + dimension)].groupby(["row", "column"]).value.sum().unstack()
        breaks.append((len(labels), title))
        for key, label in mapping.items():
            labels.append(label); fpar.append(100 * t.at[key, "fpar90_sum"] / t.at[key, "properties"])
            s0.append(100 * t.at[key, "above10_S0"] / t.at[key, "properties"]); s3.append(100 * t.at[key, "above10_S3"] / t.at[key, "properties"])
    y = np.arange(len(labels))
    ax = fig.add_subplot(grid[1])
    ax.scatter(fpar, y, s=16, color=nf.ORANGE, edgecolor=nf.HIDDEN_OUTLINE, linewidths=.5, zorder=3)
    ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlabel("Mean property reference FPaR (%)"); ax.set_xlim(left=0)
    for start, title in breaks:
        if start:
            ax.axhline(start - .5, color="#BBBBBB", lw=.5)
    ax.tick_params(axis="y", length=0); nf.clean_axes(ax, "x"); nf.panel_label(ax, "b", x=-.72, y=1.01)
    ax = fig.add_subplot(grid[2])
    ax.hlines(y, s0, s3, color="#BBBBBB", lw=1.0, zorder=1)
    ax.scatter(s0, y, s=14, color="#7A7A7A", zorder=3, label="S0"); ax.scatter(s3, y, s=14, color="#D55E00", zorder=3, label="S3")
    ax.set_yticks(y, [""] * len(y)); ax.invert_yaxis(); ax.set_xlim(0, 102); ax.set_xlabel("Share with P90 burden at/above 10% (%)")
    for start, title in breaks:
        if start:
            ax.axhline(start - .5, color="#BBBBBB", lw=.5)
    ax.tick_params(axis="y", length=0); nf.clean_axes(ax, "x"); ax.legend(loc="lower left", frameon=False, fontsize=6.4, handletextpad=.2)
    nf.panel_label(ax, "c", x=-.12, y=1.01)
    nf.export(fig, output, "fig_s02_exposure_distributions")

    # S4 critical multipliers and weighting schemes
    fig = plt.figure(figsize=(7.2, 5.2))
    grid = fig.add_gridspec(2, 2, left=.16, right=.985, top=.94, bottom=.09, wspace=.50, hspace=.42)
    e_star = 1 + (.1 - core.p90_S0) / (core.electricity_share_s0 * core.p90_S0)
    g_star = 1 + (.1 - core.p90_S0) / ((1 - core.electricity_share_s0) * core.p90_S0)
    order = na.REGIONS
    for index, (values, title, letter, limit) in enumerate(((g_star, "Gas-only critical multiplier", "a", (.8, 5)), (e_star, "Electricity-only critical multiplier", "b", (.8, 30)))):
        ax = fig.add_subplot(grid[0, index])
        ax.boxplot([values[core.region.eq(r)].clip(*limit) for r in order], vert=False, widths=.6, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=nf.PALE_BLUE, edgecolor=nf.BLUE, linewidth=.7), medianprops=dict(color=nf.DARK, linewidth=1.1),
                   whiskerprops=dict(color=nf.BLUE, linewidth=.7), capprops=dict(color=nf.BLUE, linewidth=.7))
        ax.axvline(3, color="#555555", lw=.7, ls=(0, (3, 2)))
        ax.set_xscale("log"); ticks = [1, 2, 3, 5] if index == 0 else [1, 3, 10, 30]
        ax.set_xticks(ticks, [str(t) for t in ticks]); ax.minorticks_off(); ax.invert_yaxis()
        ax.set_yticks(range(1, len(order) + 1), [short[r] for r in order] if index == 0 else [""] * len(order))
        ax.set_xlabel(title); ax.tick_params(axis="y", length=0); nf.clean_axes(ax, "x"); nf.panel_label(ax, letter, x=-.42 if index == 0 else -.10, y=1.02)
    weights = data["weights"]
    names = {"S1": "S1 only", "S2": "S2 only", "S3": "S3 only", "S1S2": "S1 + S2", "S1S3": "S1 + S3", "S2S3": "S2 + S3",
             "S1_heavy": "0.8 on S1", "S2_heavy": "0.8 on S2", "S3_heavy": "0.8 on S3"}
    yy = np.arange(len(weights))
    ax = fig.add_subplot(grid[1, 0])
    ax.scatter(weights.rank_correlation, yy, s=18, color=nf.BLUE, zorder=3)
    ax.set_yticks(yy, [names[s] for s in weights.scheme]); ax.invert_yaxis(); ax.set_xlim(.96, 1.002)
    ax.set_xlabel("Spearman correlation with equal-weight exposure"); ax.tick_params(axis="y", length=0); nf.clean_axes(ax, "x"); nf.panel_label(ax, "c", x=-.42, y=1.02)
    ax = fig.add_subplot(grid[1, 1])
    ax.hlines(yy, weights.hidden_jaccard, weights.high_jaccard, color="#BBBBBB", lw=1)
    ax.scatter(weights.hidden_jaccard, yy, s=18, color=nf.ORANGE, edgecolor=nf.HIDDEN_OUTLINE, linewidths=.5, zorder=3, label="Hidden group")
    ax.scatter(weights.high_jaccard, yy, s=18, color="#7A7A7A", zorder=3, label="High-exposure quarter")
    ax.set_yticks(yy, [""] * len(yy)); ax.invert_yaxis(); ax.set_xlim(.8, 1.005); ax.set_xlabel("Jaccard overlap with equal-weight membership")
    ax.tick_params(axis="y", length=0); nf.clean_axes(ax, "x"); ax.legend(loc="lower left", frameon=False, fontsize=6.4, handletextpad=.2)
    nf.panel_label(ax, "d", x=-.10, y=1.02)
    nf.export(fig, output, "fig_s01_multipliers_weights")

    # S5 continuous gap in the six case authorities
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
    fig.subplots_adjust(left=.01, right=.90, top=.94, bottom=.02, wspace=.03, hspace=.12)
    cmap = mpl.colormaps["PuOr_r"]; norm = mpl.colors.TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
    gap = shapes.merge(frame[["lsoa21cd", "gap"]], on="lsoa21cd")
    for ax, (code, letter) in zip(axes.flat, zip(na.SIX, "abcdef")):
        city = gap[gap.ladcd.eq(code)]
        city[city.gap.notna()].plot(ax=ax, column="gap", cmap=cmap, norm=norm, edgecolor="white", linewidth=.1)
        missing = city[city.gap.isna()]
        if len(missing):
            missing.plot(ax=ax, color=nf.NOT_ASSESSABLE, edgecolor="#999999", hatch="///", linewidth=.12)
        hidden = city[city.group.eq("hidden")]
        hidden.boundary.plot(ax=ax, color=nf.DARK, linewidth=.35)
        ax.set_axis_off(); ax.set_aspect("equal")
        ax.text(0, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
        ax.text(.14, 1.03, na.SIX[code], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    cax = fig.add_axes([.92, .25, .015, .5])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both", ticks=[-3, -2, -1, 0, 1, 2, 3])
    bar.set_label("Exposure–visibility gap, $D_l$", fontsize=7); bar.outline.set_linewidth(.4)
    nf.export(fig, output, "fig_s03_continuous_gap")

    # price states
    composition = data["composition"].set_index("state")
    fig = plt.figure(figsize=(7.2, 6.9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.12, 1], left=.17, right=.985, top=.95, bottom=.08, wspace=.42, hspace=.46)
    yy = np.arange(len(ALL_STATES)); n = frame.core_properties.sum()
    ax = fig.add_subplot(grid[0, 0])
    ax.barh(yy - .19, [100 * frame["above10_" + s].sum() / n for s in ALL_STATES], height=.36, color=nf.BLUE, label="P90 burden at/above 10%")
    ax.barh(yy + .19, [100 * frame["mass_" + s].sum() / n for s in ALL_STATES], height=.36, color="#D55E00", label="Mean probability")
    ax.set_yticks(yy, [STATE_PLOT[s] for s in ALL_STATES]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Core properties (%)")
    ax.axhline(TARIFFS - .5, color="#888888", lw=.5); ax.tick_params(axis="y", length=0); nf.clean_axes(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(.42, -.16), ncol=2, frameon=False, fontsize=6.2, columnspacing=1.0); nf.panel_label(ax, "a", x=-.50, y=1.01)
    ax = fig.add_subplot(grid[0, 1])
    ax.scatter(composition.rho_reference.reindex(ALL_STATES), yy, s=18, color=nf.BLUE, zorder=3, label="Rank correlation with reference")
    ax.scatter(composition.jaccard_reference.reindex(ALL_STATES), yy, s=18, color=nf.ORANGE, edgecolor=nf.HIDDEN_OUTLINE, linewidths=.5, zorder=3, label="Hidden-group Jaccard")
    ax.set_yticks(yy, [""] * len(yy)); ax.invert_yaxis(); ax.set_xlim(.4, 1.02); ax.axhline(TARIFFS - .5, color="#888888", lw=.5)
    ax.set_xlabel("Agreement with the S1–S3 reference"); ax.tick_params(axis="y", length=0); nf.clean_axes(ax, "x")
    ax.legend(loc="lower left", frameon=False, fontsize=6.2, handletextpad=.2); nf.panel_label(ax, "b", x=-.10, y=1.01)
    ax = fig.add_subplot(grid[1, :])
    xx = np.arange(len(ALL_STATES))
    for group, colour, marker, label in (("hidden", nf.ORANGE, "o", "Hidden"), ("visible", nf.BLUE, "s", "Visible"), ("comparison", "#7A7A7A", "D", "Comparison"),
                                         ("mirror", "#B8C7D1", "v", "Mirror")):
        ax.plot(xx, [100 * a.loc[a.group.eq(group), "p90_" + s].ge(.1).mean() for s in ALL_STATES], color=colour, marker=marker, ms=4, lw=0, label=label)
    ax.set_xticks(xx, [STATE_PLOT[s] for s in ALL_STATES], rotation=40, ha="right"); ax.axvline(TARIFFS - .5, color="#888888", lw=.5)
    ax.set_ylabel("LSOAs with mean P90 burden\nat/above 10% (%)"); ax.set_ylim(-3, 103); nf.clean_axes(ax, "y")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, .5), frameon=False, fontsize=6.6); nf.panel_label(ax, "c", x=-.16, y=1.01)
    fig.subplots_adjust(right=.88)
    nf.export(fig, output, "fig_s04_price_states")

    # official rule applied to the exposure inputs: one square panel with equal axes, so the equality line is the diagonal
    table, _ = na.official_rule()
    have = table[table.rule_rate.notna()]
    x, y, limit = 100 * have.official_fuel_poverty_rate, 100 * have.rule_rate, RULE_AXIS
    if x.max() > limit:
        raise ValueError("An official rate lies outside the axes of the official-rule figure")
    fig = plt.figure(figsize=(3.6, 3.45))
    ax = fig.add_axes([.16, .13, .80, .835])
    inside = y.le(limit)
    ax.hexbin(x[inside], y[inside], gridsize=56, extent=(0, limit, 0, limit), cmap="Greys", mincnt=1, linewidths=0, rasterized=True,
              norm=mpl.colors.PowerNorm(.5))
    ax.plot([0, limit], [0, limit], color="#555555", lw=.7, ls=(0, (3, 2)), zorder=2)
    ax.plot(x[~inside], np.full(int((~inside).sum()), limit), ls="none", marker="|", ms=3.6, mew=.45, color="#777777", clip_on=False, zorder=4)
    tenth = pd.qcut(x, 10, labels=False)
    centre, middle = x.groupby(tenth).median(), y.groupby(tenth).median()
    lower, upper = y.groupby(tenth).quantile(.25), y.groupby(tenth).quantile(.75)
    ax.errorbar(centre, middle, yerr=[middle - lower, upper - middle], fmt="o", ms=3.6, color=nf.ORANGE, mec=nf.HIDDEN_OUTLINE, mew=.5,
                ecolor=nf.HIDDEN_OUTLINE, elinewidth=.9, capsize=0, zorder=5)
    ax.set_xlim(0, limit); ax.set_ylim(0, limit); ax.set_aspect("equal")
    ax.set_xticks(range(0, limit + 1, 10)); ax.set_yticks(range(0, limit + 1, 10))
    ax.set_xlabel("Official fuel-poverty rate, 2024 (%)"); ax.set_ylabel("Official rule applied to the\nexposure inputs (%)")
    nf.clean_axes(ax)
    nf.export(fig, output, "fig_s05_official_rule")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    nf.configure_style()
    generated = args.paper / "si" / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    data = build_tables(generated)
    if not args.tables_only:
        figures(args.paper / "figures_rebuild", data)
    print("supplementary tables" + ("" if args.tables_only else " and figures") + " written")
