"""Macros and Supplementary tables for the detail of the heat-pump conversion.

    python -I electrification_detail_values.py <analysis output folder> <values_electrification_detail.tex> <table folder>

Every number comes from electrification_results.json and detail_results.json. Macros carry the prefix Hpd. Tables:
table_conversion_groups.tex, table_conversion_orders.tex and table_conversion_performance.tex.
"""
import json
import sys
from pathlib import Path

OUT, TEX, TABLES = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
R = json.loads((OUT / "electrification_results.json").read_text())
D = json.loads((OUT / "detail_results.json").read_text())
SPF = R["manifest"]["spf_central"]
C = f"{SPF:.1f}"
reach = R["reach_pct"]
ALL, HALF, BASE = f"1.00|{C}", f"0.50|{C}", f"0.00|{C}"
E = D["effect"][C]
ST = {"Now": "S6d", "Cap": "S7", "Gas": "gas_3x", "Elec": "electricity_3x", "Calm": "S0", "Mid": "S6b", "Back": "gas_S0_electricity_S7"}
BANDS = {"AB": "AB", "C": "C", "D": "D", "EFG": "EFG"}
RULES = {"Least": "least_efficient", "Most": "most_efficient", "Poor": "low_income", "Rich": "high_income", "Owner": "owner",
         "Social": "social", "Burden": "high_burden"}
f0 = lambda v: f"{v:.0f}"
f1 = lambda v: f"{v:.1f}"
M = {}

# the tariff in force and the low point between the crises, random order
eff_all = R["effect_all"][C]
M.update({
    "HpHeatCostRatioSsixd": f"{R['reference_tariff']['S6d']['heat_cost_ratio']:.2f}",
    "HpdReachNowHalf": f1(reach[HALF]["S6d"]), "HpdReachNowAll": f1(reach[ALL]["S6d"]),
    "HpdReachNowAllHigh": f1(reach["1.00|2.5"]["S6d"]), "HpdReachNowAllLow": f1(reach["1.00|3.5"]["S6d"]),
    "HpdCheaperNow": f0(eff_all["S6d"]["cheaper_pct"]), "HpdCheaperCap": f0(eff_all["S7"]["cheaper_pct"]),
    "HpdCheaperCalm": f0(eff_all["S0"]["cheaper_pct"]),
    "HpdCostChangeNow": f"{abs(eff_all['S6d']['delta_mean']):,.0f}",
    "HpdCostChangeNowSign": "less" if eff_all["S6d"]["delta_mean"] < 0 else "more",
    "HpdHouseReachNowBase": f1(eff_all["S6d"]["base_reach"]), "HpdHouseReachNowConv": f1(eff_all["S6d"]["conv_reach"]),
})
mid = D["orders"][f"random|1.00|{C}"]["reach"]["S6b"]
M["HpdReachMidAll"] = f1(mid)
M["HpdReachMidToday"] = f1(D["orders"][f"random|0.00|{C}"]["reach"]["S6b"])

# by efficiency band: share of gas-heated houses at high burden with the boiler and with the heat pump
for b in BANDS:
    M[f"HpdBand{b}Share"] = f0(100 * D["group_share_of_houses"]["epc"][b])
    M["HpdBandCDShare"] = f0(100 * (D["group_share_of_houses"]["epc"]["C"] + D["group_share_of_houses"]["epc"]["D"]))
    for n, s in ST.items():
        if n in ("Now", "Cap", "Gas", "Elec", "Calm"):
            M[f"HpdBand{b}{n}Base"] = f0(E["epc"][b][s]["base_reach"])
            M[f"HpdBand{b}{n}Conv"] = f0(E["epc"][b][s]["conv_reach"])
# by neighbourhood income fifth: change in the mean probability of high burden per converted house (points)
for q, n in (("Q1", "Low"), ("Q5", "High")):
    for k, s in (("Gas", "gas_3x"), ("Elec", "electricity_3x"), ("Cap", "S7"), ("Now", "S6d")):
        d = E["income"][q][s]["conv_prob"] - E["income"][q][s]["base_prob"]
        M[f"HpdIncome{n}{k}"] = f0(abs(d))
        M[f"HpdIncome{n}{k}Base"] = f0(E["income"][q][s]["base_prob"])
        M[f"HpdIncome{n}{k}Conv"] = f0(E["income"][q][s]["conv_prob"])
# construction period and built form
for key, n in (("pre_1930", "Old"), ("2012_plus", "New")):
    if key in E["age"]:
        for k, s in (("Gas", "gas_3x"), ("Elec", "electricity_3x"), ("Cap", "S7")):
            M[f"HpdAge{n}{k}Base"] = f0(E["age"][key][s]["base_reach"])
            M[f"HpdAge{n}{k}Conv"] = f0(E["age"][key][s]["conv_reach"])
# order of conversion, half of the houses converted
ref = D["orders"][f"random|0.50|{C}"]
for k, s in (("Gas", "gas_3x"), ("Elec", "electricity_3x"), ("Cap", "S7"), ("Now", "S6d")):
    M[f"HpdOrderRandom{k}"] = f1(ref["reach"][s])
    M[f"HpdOrderRandom{k}Prob"] = f1(ref["probability"][s])
    M[f"HpdToday{k}Prob"] = f1(D["orders"][f"random|0.00|{C}"]["probability"][s])
    vals, probs = [], []
    for n, rule in RULES.items():
        o = D["orders"][f"{rule}|0.50|{C}"]
        M[f"HpdOrder{n}{k}"] = f1(o["reach"][s])
        M[f"HpdOrder{n}{k}Prob"] = f1(o["probability"][s])
        vals.append(o["reach"][s])
        probs.append(o["probability"][s])
    M[f"HpdOrderMin{k}"], M[f"HpdOrderMax{k}"] = f0(min(vals)), f0(max(vals))
    M[f"HpdOrderSpread{k}"] = f0(max(vals) - min(vals))
    M[f"HpdOrderMin{k}Prob"], M[f"HpdOrderMax{k}Prob"] = f0(min(probs)), f0(max(probs))
for n, rule in RULES.items():
    lst = D["list"][f"{rule}|0.50|{C}"]
    M[f"HpdList{n}Converted"] = f0(100 * lst["converted_share_on_today_list"])
    M[f"HpdList{n}Cap"] = f0(100 * lst["cap_2027"]["mean"])
    M[f"HpdList{n}Elec"] = f0(100 * lst["electricity_3x"]["mean"])
    M[f"HpdList{n}Gas"] = f0(100 * lst["gas_3x"]["mean"])
    M[f"HpdList{n}Moved"] = f0(100 * lst["conversion_at_2021_prices"]["mean"])
lst = D["list"][f"random|0.50|{C}"]
M["HpdListRandomMoved"] = f0(100 * lst["conversion_at_2021_prices"]["mean"])
M.update({"HpdListRandomConverted": f0(100 * lst["converted_share_on_today_list"]), "HpdListRandomCap": f0(100 * lst["cap_2027"]["mean"]),
          "HpdListRandomElec": f0(100 * lst["electricity_3x"]["mean"]), "HpdListRandomGas": f0(100 * lst["gas_3x"]["mean"])})
for share, n in (("0.00", "Today"), ("1.00", "All")):
    lst = D["list"][f"random|{share}|{C}"]
    for k, key in (("Cap", "cap_2027"), ("Gas", "gas_3x"), ("Elec", "electricity_3x"), ("Back", "gas_2021_electricity_2027")):
        M[f"HpdMap{k}{n}"] = f0(100 * lst[key]["mean"])
# graded performance, every house converted
g = D["orders"]["random|1.00|graded"]["reach"]
for n, s in ST.items():
    M[f"HpdGraded{n}All"] = f1(g[s])
spf = D["graded_spf"]
M["HpdGradedAB"], M["HpdGradedC"], M["HpdGradedD"], M["HpdGradedEFG"] = (f"{spf[k]:.1f}" for k in ("AB", "C", "D", "EFG"))
gas = {b: (E["epc"][b]["S0"]["conv_cost"] - E["epc"][b]["S0"]["base_cost"]) * E["epc"][b]["S0"]["homes"] for b in BANDS}  # proportional to gas heat
heat = {b: D["group_share_of_houses"]["epc"][b] for b in BANDS}
Eg = D["effect"]["graded"]["all"]["all"]["S0"]
Ec = E["all"]["all"]["S0"]
# heat-weighted harmonic mean performance of the graded case: added electricity cost is proportional to 1 / SPF
M["HpdGradedMean"] = f"{SPF * (Ec['conv_cost'] - Ec['base_cost'] + R['manifest']['mean_gas_standing_s0'] + R['manifest']['mean_gas_cost_s0']) / (Eg['conv_cost'] - Eg['base_cost'] + R['manifest']['mean_gas_standing_s0'] + R['manifest']['mean_gas_cost_s0']):.1f}"
# break-even of each house
be = D["break_even"]
M.update({"HpdBeLow": f0(be[C]["all"]["p5"]), "HpdBeMedian": f0(be[C]["all"]["p50"]), "HpdBeHigh": f0(be[C]["all"]["p95"]),
          "HpdBeSpfLow": f0(be["2.5"]["all"]["p50"]), "HpdBeSpfHigh": f0(be["3.5"]["all"]["p50"]),
          "HpdBeGradedLow": f0(be["graded"]["all"]["p5"]), "HpdBeGradedHigh": f0(be["graded"]["all"]["p95"]),
          "HpdBeGradedEFG": f0(be["graded"]["EFG"]["p50"]), "HpdBeGradedAB": f0(be["graded"]["AB"]["p50"]),
          "HpdBeAboveCap": f0(100 * D["houses_break_even_above_cap_2027"]),
          "HpdBeAboveCrisis": f0(100 * D["houses_break_even_above_unmitigated_2022"])})

TEX.write_text("% Generated by analysis/england_property/electrification/electrification_detail_values.py. Do not edit by hand.\n"
               + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()), encoding="utf-8")

# ---------------------------------------------------------------- Supplementary tables
TABLES.mkdir(parents=True, exist_ok=True)
cols = [("S6d", "In force"), ("S7", "2027 cap"), ("gas_3x", "Gas $\\times3$"), ("electricity_3x", "Electricity $\\times3$")]
LABELS = {
    "age": ("Construction period", [("pre_1930", "Before 1930"), ("1930_1966", "1930--1966"), ("1967_1990", "1967--1990"),
                                    ("1991_2011", "1991--2011"), ("2012_plus", "2012 or later")]),
    "built_form": ("Built form", [("detached", "Detached"), ("semi_detached", "Semi-detached"), ("terrace", "Terrace")]),
    "wall": ("Wall efficiency", [("good", "Good"), ("average", "Average"), ("poor", "Poor")]),
    "tenure": ("Tenure", [("owner_occupied", "Owner-occupied"), ("private_rented", "Private rented"), ("social_rented", "Social rented")]),
    "floor_area": ("Floor area", [("lt60", "Under 60 m$^2$"), ("60to90", "60--90 m$^2$"), ("90to120", "90--120 m$^2$"), ("ge120", "120 m$^2$ or more")]),
}
def group_row(label, values):
    houses = f"{values['S0']['homes'] / 1e6:.1f}"
    reach = [f"{values[s]['base_reach']:.0f} / {values[s]['conv_reach']:.0f}" for s, _ in cols]
    change = []
    for state, _ in cols:
        points = round(values[state]["conv_prob"] - values[state]["base_prob"])
        change.append(f"{points:+d}" if points else "0")
    return " & ".join([label, houses, *reach, *change]) + r" \\"

body = [group_row("All gas-heated houses", E["all"]["all"])]
# Main Fig. 6b,c presents the EPC-band and income-fifth breakdowns.
for dimension, (heading, categories) in LABELS.items():
    body.append(r"\addlinespace[2pt]" + "\n" + r"\multicolumn{10}{@{}l}{\textit{" + heading + r"}} \\")
    for key, label in categories:
        if key in E[dimension]:
            body.append(group_row(r"\quad " + label, E[dimension][key]))

periods = [r"\shortstack[r]{Oct--Dec\\2026}", r"\shortstack[r]{2027\\cap}",
           r"\shortstack[r]{Gas\\$\times3$}", r"\shortstack[r]{Elec.\\$\times3$}"]
header = " & ".join(["Group", r"\shortstack[r]{Houses\\(million)}", *periods, *periods]) + r" \\"
(TABLES / "table_conversion_groups.tex").write_text(r"""\begin{table}[htbp]
\centering\footnotesize\setlength{\tabcolsep}{2pt}
\caption{Burden with a gas boiler and with a heat pump, by housing characteristic and tenure.}
\label{tab:conversion-groups}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}
\toprule
 & & \multicolumn{4}{c}{\shortstack{Houses at high burden (\%)\\Boiler / heat pump}} & \multicolumn{4}{c}{\shortstack{Change in probability\\(percentage points)}} \\
\cmidrule(lr){3-6}\cmidrule(l){7-10}
""" + header + "\n" + r"\midrule" + "\n" + "\n".join(body) + r"""
\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
Each pair gives the share of houses at high burden at the local tenth-percentile income, first with a boiler and then with a heat pump. Probability changes are averaged across local incomes. Construction period, built form and tenure use houses with a recorded value. Seasonal performance is """ + C + r""".
\end{minipage}
\end{table}
""", encoding="utf-8")

states = [("S0", "2021"), ("S6d", "\\shortstack{In\\\\force}"), ("S7", "\\shortstack{2027\\\\cap}"), ("gas_3x", "\\shortstack{Gas\\\\$\\times3$}"),
          ("electricity_3x", "\\shortstack{Elec.\\\\$\\times3$}")]
names = [("random", "Random (main analysis)"), ("least_efficient", "Least efficient houses first"), ("most_efficient", "Most efficient houses first"),
         ("low_income", "Lower-income neighbourhoods first"), ("high_income", "Higher-income neighbourhoods first"),
         ("owner", "Owner-occupied houses first"), ("social", "Social rented houses first"), ("high_burden", "Highest burden first")]
def conversion_row(label, scenario):
    outcomes = D["orders"][scenario]
    ranking = D["list"][scenario]
    levels = [f"{outcomes['reach'][state]:.1f} / {outcomes['probability'][state]:.1f}" for state, _ in states]
    converted = 100 * ranking["converted_share_on_today_list"]
    turnover = [100 * ranking[state]["mean"] for state in ("cap_2027", "gas_3x", "electricity_3x")]
    return (" & ".join([label, *levels]) + r" \\",
            " & ".join([label, f"{converted:.0f}", *(f"{x:.0f}" for x in turnover)]) + r" \\")

scenarios = [("Original gas heating", f"random|0.00|{C}"),
             *((label, f"{rule}|0.50|{C}") for rule, label in names),
             ("All houses converted", f"random|1.00|{C}")]
levels, rankings = [], []
for label, scenario in scenarios:
    if label == names[0][1] or label == "All houses converted":
        levels.append(r"\midrule")
        rankings.append(r"\midrule")
    first, second = conversion_row(label, scenario)
    levels.append(first)
    rankings.append(second)

(TABLES / "table_conversion_orders.tex").write_text(r"""\begin{table}[htbp]
\centering\small\setlength{\tabcolsep}{3pt}
\caption{Household burden and neighbourhood turnover when half the gas-heated houses convert, by conversion order.}
\label{tab:conversion-orders}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
\multicolumn{6}{@{}l}{\textbf{a\quad Homes at high burden / mean probability of high burden (\%)}} \\
Conversion order & 2021 & \shortstack[r]{Oct--Dec\\2026} & \shortstack[r]{2027\\cap} & \shortstack[r]{Gas\\$\times3$} & \shortstack[r]{Electricity\\$\times3$} \\
\midrule
""" + "\n".join(levels) + r"""
\bottomrule
\end{tabular*}
\par\medskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
\multicolumn{5}{@{}l}{\textbf{b\quad Conversion and turnover in the most exposed quarter (\%)}} \\
 & & \multicolumn{3}{c}{Most exposed quarter replaced} \\
\cmidrule(l){3-5}
Conversion order & \shortstack[r]{Houses\\converted} & 2027 cap & Gas $\times3$ & Electricity $\times3$ \\
\midrule
""" + "\n".join(rankings) + r"""
\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
Each order converts half the gas-heated houses in each authority. The first and last rows give the endpoints. Panel a pairs the share of all homes at high burden at the local tenth-percentile income with mean probability across local incomes. In panel b, conversion is the share of gas-heated houses converted in the original 2021 top quarter. Turnover is the mean share of each authority's top quarter replaced under each set of unit rates, relative to the same stock at 2021 prices.
\end{minipage}
\end{table}
""", encoding="utf-8")

cases = [("2.5", "2.5 in every house"), ("2.8", "2.8 in every house (main analysis)"),
         ("graded", f"Graded, {spf['AB']:.1f}, {spf['C']:.1f}, {spf['D']:.1f}, {spf['EFG']:.1f} in bands A--B, C, D, E--G"),
         ("3.5", "3.5 in every house")]
body = []
for c, label in cases:
    o = D["orders"][f"random|1.00|{c}"]["reach"]
    b = be[c]["all"]
    body.append(f"{label} & " + " & ".join(f"{o[s]:.1f}" for s, _ in states) + f" & {b['p50']:.0f} & {b['p5']:.0f}--{b['p95']:.0f} \\\\")
head = " & ".join(label for _, label in states).replace(r"\shortstack{In\\force}", r"\shortstack{Oct--Dec\\2026}")
(TABLES / "table_conversion_performance.tex").write_text(r"""\begin{table}[htbp]
\centering\small\setlength{\tabcolsep}{3pt}
\caption{High burden and break-even prices after conversion of all gas-heated houses, by seasonal performance.}
\label{tab:conversion-performance}
\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}Xrrrrrrr@{}}
\toprule
 & \multicolumn{5}{c}{Homes at high burden (\%)} & \multicolumn{2}{c}{\shortstack{Break-even rise\\(\% of gas rise)}} \\
\cmidrule(lr){2-6}\cmidrule(l){7-8}
Seasonal performance & """ + head + r""" & Median & \shortstack{5th--95th\\percentile} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabularx}
\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
High burden is calculated over all homes. Break-even percentiles describe the converted houses. At break-even, running costs for a heat pump and a gas boiler are equal when the gas unit price triples.
\end{minipage}
\end{table}
""", encoding="utf-8")
for k, v in M.items():
    print(f"{k:28s} {v}")
