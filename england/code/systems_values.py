"""LaTeX values and Supplementary tables for the housing systems of England, France and the United States.

Usage:  python systems_values.py out ../LaTeX/paper1_england/sections/values_systems.tex ../LaTeX/paper1_england/si/generated_v1

Reads out/england_systems.csv, france/results/france_summary.json with france/results/*.csv and us/results/us_summary.json with
us/results/*.csv. Every number in the text on France and the United States is one of the macros written here.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT, VALUES, TABLES = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TABLES.mkdir(parents=True, exist_ok=True)
M = {}


def put(name, value, digits=0, scale=1.0, thousands=False):
    v = value * scale
    if thousands:
        M[name] = f"{int(round(v)):,}"
    elif digits == 0:
        M[name] = f"{int(round(v))}"
    else:
        M[name] = f"{v:.{digits}f}"


eng = pd.read_csv(OUT / "england_systems.csv")
eh, ea = eng[eng.basis.eq("heating")], eng[eng.basis.eq("with_appliances")]
put("SysEnglandSystems", len(eh))
put("SysEnglandCostShare", eh.electricity_cost_share_median.median(), scale=100)
put("SysEnglandApplianceCostShare", ea.electricity_cost_share_median.median(), scale=100)
put("SysEnglandGas", eh.gas_x3.mean(), scale=100); put("SysEnglandElec", eh.electricity_x3.mean(), scale=100)
put("SysEnglandApplianceGas", ea.gas_x3.mean(), scale=100); put("SysEnglandApplianceElec", ea.electricity_x3.mean(), scale=100)
put("SysEnglandElecLarger", (eh.electricity_x3 > eh.gas_x3).mean(), scale=100)
put("SysEnglandRuleGasR", np.corrcoef(eh.rule_gas_x3, eh.gas_x3)[0, 1], 2); put("SysEnglandRuleElecR", np.corrcoef(eh.rule_electricity_x3, eh.electricity_x3)[0, 1], 2)

rows_overview, rows_groups, rows_checks = [], [], []


def overview(label, basis, systems, units, homes, electric, cost, s, rule_r):
    rows_overview.append([label, basis, f"{systems:,}", f"{units:,}", homes, f"{electric * 100:.0f}", f"{cost * 100:.0f}",
                          f"{s.gas_x3.mean() * 100:.1f} ({s.gas_x3.quantile(.25) * 100:.0f}--{s.gas_x3.quantile(.75) * 100:.0f})",
                          f"{s.electricity_x3.mean() * 100:.1f} ({s.electricity_x3.quantile(.25) * 100:.0f}--{s.electricity_x3.quantile(.75) * 100:.0f})",
                          f"{s.rule_gas_x3.mean() * 100:.1f} / {s.rule_electricity_x3.mean() * 100:.1f}", f"{rule_r[0]:.2f} / {rule_r[1]:.2f}",
                          f"{(s.gas_x3 > s.electricity_x3).mean() * 100:.0f} / {(s.electricity_x3 > s.gas_x3).mean() * 100:.0f}"])


r = lambda s: (np.corrcoef(s.rule_gas_x3, s.gas_x3)[0, 1], np.corrcoef(s.rule_electricity_x3, s.electricity_x3)[0, 1])
A = pd.read_csv(OUT / "area_classes.csv") if (OUT / "area_classes.csv").exists() else None
overview("England", "Heating, hot water and lighting; required", len(eh), int(eh.neighbourhoods.sum()), f"{eh.homes.sum() / 1e6:.1f}", np.average(eh.electric_heating_share, weights=eh.homes),
         eh.electricity_cost_share_median.median(), eh, r(eh))
overview("England", "With appliance load; required", len(ea), int(ea.neighbourhoods.sum()), f"{ea.homes.sum() / 1e6:.1f}", np.average(ea.electric_heating_share, weights=ea.homes),
         ea.electricity_cost_share_median.median(), ea, r(ea))

# ------------------------------------------------------------------------------------------------ France
fj = Path("france/results/france_summary.json")
if fj.exists():
    F = json.loads(fj.read_text(encoding="utf-8")); P = F["primary"]
    fs = pd.read_csv("france/results/france_systems.csv", dtype={"departement": str})
    put("SysFranceCertificates", F["attrition"]["certificates"] / 1e6, 1)
    put("SysFranceDwellings", F["attrition"]["latest_per_home"] / 1e6, 1)
    put("SysFranceCoreHomes", F["core_homes_with_income"] / 1e6, 1)
    put("SysFranceHomes", P["homes"] / 1e6, 1); put("SysFranceNeighbourhoods", P["neighbourhoods"], thousands=True); put("SysFranceSystems", P["systems"])
    put("SysFranceElectricShare", P["electric_heating_share"], scale=100); put("SysFranceFlatShare", P["flat_share"], scale=100)
    put("SysFranceCostShare", P["median_electricity_cost_share"], scale=100)
    put("SysFrancePriceRatio", F["prices"]["ratio_level_2"], 1)
    put("SysFranceElectricityPrice", F["prices"]["electricity"] * 100, 1); put("SysFranceGasPrice", F["prices"]["gas_by_level"]["2"] * 100, 1)
    put("SysFranceGas", P["mean_replaced"]["gas_x3"], scale=100); put("SysFranceElec", P["mean_replaced"]["electricity_x3"], scale=100)
    put("SysFranceGasOne", P["mean_replaced"]["gas_x3"], 1, scale=100); put("SysFranceElecOne", P["mean_replaced"]["electricity_x3"], 1, scale=100)
    put("SysFranceGasPooled", P["pooled_replaced"]["gas_x3"], scale=100); put("SysFranceElecPooled", P["pooled_replaced"]["electricity_x3"], scale=100)
    put("SysFranceRuleGas", P["mean_replaced"]["rule_gas_x3"], scale=100); put("SysFranceRuleElec", P["mean_replaced"]["rule_electricity_x3"], scale=100)
    put("SysFranceRuleGasR", P["rule"]["gas_x3"]["pearson"], 2); put("SysFranceRuleElecR", P["rule"]["electricity_x3"]["pearson"], 2)
    put("SysFranceElecLarger", P["electricity_x3_larger_share_of_systems"], scale=100); put("SysFranceGasLarger", P["gas_x3_larger_share_of_systems"], scale=100)
    h = P["homes_at_high_burden"]
    for fuel, tag in (("gas", "Gas"), ("electric", "Elec")):
        put(f"SysFranceReach{tag}HomesBase", h[fuel]["baseline"], scale=100); put(f"SysFranceReach{tag}HomesGasThree", h[fuel]["gas_x3"], scale=100)
        put(f"SysFranceReach{tag}HomesElecThree", h[fuel]["electricity_x3"], scale=100)
    e = P["entrant_profile_mean"]
    put("SysFranceEnterElectric", e["electricity_x3_entering_electric"], scale=100); put("SysFranceRetainElectric", e["electricity_x3_retained_electric"], scale=100)
    put("SysFranceEnterFlat", e["electricity_x3_entering_flat"], scale=100); put("SysFranceRetainFlat", e["electricity_x3_retained_flat"], scale=100)
    put("SysFranceEnterIncome", round(e["electricity_x3_entering_d1"], -2), thousands=True); put("SysFranceRetainIncome", round(e["electricity_x3_retained_d1"], -2), thousands=True)
    put("SysFranceElectricFlatCorr", P["median_corr_electric_flats"], 2); put("SysFranceElectricIncomeCorr", P["median_corr_electric_d1"], 2)
    put("SysFranceConcentration", P["median_concentration"], 2)
    put("SysFranceCensusCorr", F["sample_check"]["correlation_electric_share"], 2)
    put("SysFranceCertificateElectric", F["sample_check"]["certificate_electric_share"], scale=100); put("SysFranceCensusElectric", F["sample_check"]["census_electric_share"], scale=100)
    put("SysFranceCoverage", F["sample_check"]["certificates_per_census_home"], scale=100)
    for key, tag in (("oct_dec_2022", "LateTwentyTwo"), ("jan_jun_2023", "TwentyThree"), ("calendar_2024", "TwentyFour"),
                     ("calendar_2025", "TwentyFive"), ("november_2026", "NovTwentySix")):
        if key in P["own_price_states"]:
            put(f"SysFranceRho{tag}", P["own_price_states"][key]["rho"], 2); put(f"SysFranceReplaced{tag}", P["own_price_states"][key]["mean_replaced"], scale=100)
            put(f"SysFranceElecMult{tag}", F["prices"]["states"][key]["electricity_multiplier"], 2); put(f"SysFranceGasMult{tag}", F["prices"]["states"][key]["gas_multiplier"], 2)
    # Departements below and above an electricity share of cost of one half.
    low, high = fs[fs.electricity_cost_share_median.lt(.5)], fs[fs.electricity_cost_share_median.ge(.5)]
    put("SysFranceBelowHalfSystems", len(low)); put("SysFranceBelowHalfGas", low.gas_x3.mean(), scale=100); put("SysFranceBelowHalfElec", low.electricity_x3.mean(), scale=100)
    put("SysFranceAboveHalfSystems", len(high)); put("SysFranceAboveHalfGas", high.gas_x3.mean(), scale=100); put("SysFranceAboveHalfElec", high.electricity_x3.mean(), scale=100)
    # From the prices of late 2022 to those of November 2026: does the map of the first shock hold in the second?
    nb = pd.read_csv("france/results/france_neighbourhoods.csv", dtype={"iris": str, "departement": str})
    st = json.loads(Path("france/france_prices.json").read_text(encoding="utf-8"))["states"]
    def _top(v):
        k = int(np.ceil(len(v) / 4)); return set(np.argsort(-v, kind="stable")[:k])
    def _state(g, name):
        return st[name]["gas_multiplier"] * g.G.to_numpy(float) + st[name]["electricity_multiplier"] * g.E.to_numpy(float)
    moved = [1 - len(_top(_state(g, "oct_dec_2022")) & _top(_state(g, "november_2026"))) / len(_top(_state(g, "oct_dec_2022")))
             for _, g in nb.groupby("departement") if len(g) >= 20]
    put("SysFranceCrisisToNov", float(np.mean(moved)), scale=100)
    put("SysEnglandCrisisToCap", eh.late_2022_to_2027_cap.mean(), scale=100)
    c = F["checks"]
    other = [v["mean_replaced"] for k, v in c.items() if not k.startswith(("price_ratio", "pilot_placeholder"))]
    put("SysFranceCheckLow", min(min(o["gas_x3"], o["electricity_x3"]) for o in other), scale=100)
    put("SysFranceCheckHigh", max(max(o["gas_x3"], o["electricity_x3"]) for o in other), scale=100)
    put("SysFranceCheckGap", max(abs(o["gas_x3"] - o["electricity_x3"]) for o in other), scale=100)
    put("SysFranceLowPriceGas", c["price_ratio_minus_20pct"]["mean_replaced"]["gas_x3"], scale=100); put("SysFranceLowPriceElec", c["price_ratio_minus_20pct"]["mean_replaced"]["electricity_x3"], scale=100)
    put("SysFranceHighPriceGas", c["price_ratio_plus_20pct"]["mean_replaced"]["gas_x3"], scale=100); put("SysFranceHighPriceElec", c["price_ratio_plus_20pct"]["mean_replaced"]["electricity_x3"], scale=100)
    put("SysFranceApplianceGas", c["appliance_load"]["mean_replaced"]["gas_x3"], scale=100); put("SysFranceApplianceElec", c["appliance_load"]["mean_replaced"]["electricity_x3"], scale=100)
    put("SysFranceApplianceCostShare", c["appliance_load"]["median_electricity_cost_share"], scale=100)
    a = F["attrition"]
    sample = [("Certificates in force, 96 metropolitan d\\'epartements", a["certificates"]), ("Certificates of houses and flats", a["dwelling_certificates"]),
              ("With valid floor area and energy", a["valid_area_and_energy"]), ("Latest certificate of each dwelling", a["latest_per_home"]),
              ("Address match score of 0.5 or more", a["geocoded"]), ("Located in an IRIS of the d\\'epartement", a["in_an_iris_of_the_departement"]),
              ("Core: mains gas or electricity, no other fuel", a["core_in_an_iris"]), ("Core homes in an IRIS with income data", F["core_homes_with_income"]),
              ("In neighbourhoods of at least 30 core homes", P["homes_in_neighbourhoods"]), ("In systems of at least 20 neighbourhoods", P["homes"])]
    rows_sample = [[label, f"{n:,}", f"{100 * n / a['certificates']:.0f}"] for label, n in sample]
    put("SysFranceLatestShare", a["latest_per_home"] / a["valid_area_and_energy"], scale=100)
    put("SysFranceGeocodedShare", a["geocoded"] / a["latest_per_home"], scale=100)
    put("SysFranceCoreShare", a["core_in_an_iris"] / a["in_an_iris_of_the_departement"], scale=100)
    overview("France", "Five certificate uses; required", P["systems"], P["neighbourhoods"], f"{P['homes'] / 1e6:.1f}", P["electric_heating_share"],
             P["median_electricity_cost_share"], fs, r(fs))
    for g in P["by_electricity_cost_share"]:
        rows_groups.append(["France", g["group"].replace("%", r"\%").replace("<", "Below "), g["systems"], f"{g['electric_heating'] * 100:.0f}", f"{g['gas_x3'] * 100:.1f}", f"{g['electricity_x3'] * 100:.1f}"])
    names = {"price_ratio_minus_20pct": "Electricity price 20\\% lower", "price_ratio_plus_20pct": "Electricity price 20\\% higher",
             "appliance_load": "Appliance load of 2,500\\,kWh added", "census_weights": "Homes weighted to census heating mix",
             "min_50_homes": "At least 50 homes in a neighbourhood", "individual_heating_only": "Individual heating systems only",
             "geocoding_score_0.8": "Address match score of 0.8 or more", "without_building_derived_certificates": "Without certificates derived from a building",
             "certificates_2023_onwards": "Certificates from 2023 onwards"}
    rows_checks.append(["France", "Primary", P["systems"], f"{P['median_electricity_cost_share'] * 100:.0f}", f"{P['mean_replaced']['gas_x3'] * 100:.1f}", f"{P['mean_replaced']['electricity_x3'] * 100:.1f}"])
    rows_checks.append(["", "Systems of 50 or more neighbourhoods", P["systems_with_50_neighbourhoods"]["systems"], "", f"{P['systems_with_50_neighbourhoods']['gas_x3'] * 100:.1f}", f"{P['systems_with_50_neighbourhoods']['electricity_x3'] * 100:.1f}"])
    rows_checks.append(["", "Pooled over neighbourhoods", P["systems"], "", f"{P['pooled_replaced']['gas_x3'] * 100:.1f}", f"{P['pooled_replaced']['electricity_x3'] * 100:.1f}"])
    for key, label in names.items():
        if key in c:
            rows_checks.append(["", label, c[key]["systems"], f"{c[key]['median_electricity_cost_share'] * 100:.0f}", f"{c[key]['mean_replaced']['gas_x3'] * 100:.1f}", f"{c[key]['mean_replaced']['electricity_x3'] * 100:.1f}"])

# ------------------------------------------------------------------------------------------------ United States
uj = Path("us/results/us_summary.json")
if uj.exists():
    U = json.loads(uj.read_text(encoding="utf-8")); B = U["below_30pct_ami"]
    us = pd.read_csv("us/results/us_counties.csv", dtype={"county": str})
    put("SysUSHouseholds", U["households_all"] / 1e6, 1); put("SysUSCoreShare", U["core_share"], scale=100)
    put("SysUSSystems", B["systems"]); put("SysUSTracts", B["tracts_in_systems"], thousands=True); put("SysUSLowerIncome", B["lower_income_households_in_systems"] / 1e6, 1)
    put("SysUSElectricShare", B["electric_heating_share_systems"], scale=100); put("SysUSCostShare", B["median_electricity_cost_share_tracts"], scale=100)
    put("SysUSGas", B["mean_replaced"]["gas_x3"], scale=100); put("SysUSElec", B["mean_replaced"]["electricity_x3"], scale=100)
    put("SysUSRuleGas", B["mean_replaced"]["rule_gas_x3"], scale=100); put("SysUSRuleElec", B["mean_replaced"]["rule_electricity_x3"], scale=100)
    put("SysUSRuleGasR", B["rule"]["gas_x3"]["pearson"], 2); put("SysUSRuleElecR", B["rule"]["electricity_x3"]["pearson"], 2)
    put("SysUSGasLarger", B["gas_x3_larger_share_of_systems"], scale=100); put("SysUSElecLarger", B["electricity_x3_larger_share_of_systems"], scale=100)
    h = B["households_at_high_burden_by_fuel"]
    for fuel, tag in (("gas", "Gas"), ("electric", "Elec")):
        put(f"SysUSReach{tag}Base", h[fuel]["baseline"], scale=100); put(f"SysUSReach{tag}GasThree", h[fuel]["gas_x3"], scale=100); put(f"SysUSReach{tag}ElecThree", h[fuel]["electricity_x3"], scale=100)
    g = pd.DataFrame(B["by_electricity_cost_share"]).set_index("group"); m = pd.DataFrame(B["by_heating_mix"]).set_index("group")
    put("SysUSLowHeatingGas", m.loc["<20%", "gas_x3"], scale=100); put("SysUSLowHeatingElec", m.loc["<20%", "electricity_x3"], scale=100)
    put("SysUSHighShareGas", g.loc["80-90%", "gas_x3"], scale=100); put("SysUSHighShareElec", g.loc["80-90%", "electricity_x3"], scale=100)
    half = us[us.electricity_cost_share_median.lt(.6)]
    put("SysUSHalfSystems", len(half)); put("SysUSHalfGas", half.gas_x3.mean(), scale=100); put("SysUSHalfElec", half.electricity_x3.mean(), scale=100)
    mv = U["own_price_moves"]
    put("SysUSRhoTwentyTwo", mv["rho_2022"]["mean"], 2); put("SysUSRhoLatest", mv["rho_latest12"]["mean"], 2)
    put("SysUSRhoLatestLow", mv["rho_latest12"]["q25"], 2); put("SysUSRhoLatestHigh", mv["rho_latest12"]["q75"], 2)
    put("SysUSReplacedLatest", mv["replaced_latest12"]["mean"], 1, scale=100); put("SysUSReplacedLatestRound", mv["replaced_latest12"]["mean"], scale=100)
    e = B["entrant_profile_mean"]
    put("SysUSEnterElectric", e["electricity_x3_entering_elec"], scale=100); put("SysUSRetainElectric", e["electricity_x3_retained_elec"], scale=100)
    put("SysUSEnterMulti", e["electricity_x3_entering_multi"], scale=100); put("SysUSRetainMulti", e["electricity_x3_retained_multi"], scale=100)
    overview("United States", "Whole bill; reported spending", B["systems"], B["tracts_in_systems"], f"{B['lower_income_households_in_systems'] / 1e6:.1f}",
             B["electric_heating_share_systems"], B["median_electricity_cost_share_tracts"], us, r(us))
    for gg in B["by_electricity_cost_share"]:
        rows_groups.append(["United States", gg["group"].replace("%", r"\%").replace("<", "Below "), gg["systems"], f"{gg['electric_heating'] * 100:.0f}", f"{gg['gas_x3'] * 100:.1f}", f"{gg['electricity_x3'] * 100:.1f}"])
    rows_checks.append(["United States", "Primary: households below 30\\% of area median income", B["systems"], f"{B['median_electricity_cost_share_tracts'] * 100:.0f}", f"{B['mean_replaced']['gas_x3'] * 100:.1f}", f"{B['mean_replaced']['electricity_x3'] * 100:.1f}"])
    rows_checks.append(["", "Systems of 50 or more neighbourhoods", B["systems_with_50_neighbourhoods"]["systems"], "", f"{B['systems_with_50_neighbourhoods']['gas_x3'] * 100:.1f}", f"{B['systems_with_50_neighbourhoods']['electricity_x3'] * 100:.1f}"])
    rows_checks.append(["", "Pooled over neighbourhoods", B["systems"], "", f"{B['pooled_replaced']['gas_x3'] * 100:.1f}", f"{B['pooled_replaced']['electricity_x3'] * 100:.1f}"])
    rows_checks.append(["", "Tracts with 30 or more survey responses", B["tracts_with_30_survey_responses"]["systems"], "", f"{B['tracts_with_30_survey_responses']['gas_x3'] * 100:.1f}", f"{B['tracts_with_30_survey_responses']['electricity_x3'] * 100:.1f}"])
    for key, label in (("below_60pct_ami", "Households below 60\\% of area median income"), ("below_poverty_line", "Households below the federal poverty line")):
        X = U[key]
        rows_checks.append(["", label, X["systems"], f"{X['median_electricity_cost_share_tracts'] * 100:.0f}", f"{X['mean_replaced']['gas_x3'] * 100:.1f}", f"{X['mean_replaced']['electricity_x3'] * 100:.1f}"])

VALUES.write_text("% Generated by v1/analysis/systems_values.py from the national runs for France and the United States.\n"
                  + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()), encoding="utf-8")


def table(name, caption, label, header, rows, spec, notes):
    body = " \\\\\n".join(" & ".join(str(c) for c in row) for row in rows)
    (TABLES / f"{name}.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{%\n"
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}}}\n\\medskip\n"
        f"\\begin{{minipage}}{{0.98\\linewidth}}\\footnotesize\\textit{{Notes:}} {notes}\\end{{minipage}}\n\\end{{table}}\n", encoding="utf-8")


# Transpose the four cost specifications to match the final SI layout.
columns = list(zip(*rows_overview))
overview_rows = [[name, *columns[i]] for i, name in enumerate(
    ("Systems", "Neighbourhoods", "Homes (million)", r"Electric heating (\%)", r"Electricity share of cost (\%)"), start=2)]
for stress, other, index in (("Gas", "electricity", 0), ("Electricity", "gas", 1)):
    overview_rows.append([rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{{stress}-only tripling}}}}"])
    overview_rows.append([r"Turnover from reranking (\%)", *columns[7 + index]])
    for key, label in ((9, r"Mean predicted turnover (\%)"), (10, r"Pearson $r$"),
                       (11, rf"Systems with more turnover than under {other} (\%)")):
        overview_rows.append([label, *(cell.split(" / ")[index] for cell in columns[key])])
table("table_sys_overview", "Housing systems under threefold single-fuel price stress.",
      "tab:sys-overview", "Measure & England & England, appliances & France & United States",
      overview_rows, "@{}lrrrr@{}", "See the published table for cost bases and definitions.")
table("table_sys_groups", "Turnover by the electricity share of cost in French and United States housing systems.", "tab:sys-groups",
      "Country & Electricity share of cost & Systems & Electric heating (\\%) & Gas $\\times3$ (\\%) & Electricity $\\times3$ (\\%)", rows_groups, "@{}llrrrr@{}",
      "Means across systems grouped by the median electricity share of cost of their neighbourhoods.")
