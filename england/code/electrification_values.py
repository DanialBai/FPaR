"""Macros and the Supplementary table for the heat-pump conversion of gas-heated houses.

    python -I electrification_values.py <analysis output folder> <values_electrification.tex> <table folder>

Every number comes from electrification_results.json. The table is written to <table folder>/table_electrification.tex.
"""
import json
import sys
from pathlib import Path

OUT, TEX, TABLES = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
R = json.loads((OUT / "electrification_results.json").read_text())
SPF = R["manifest"]["spf_central"]


def name(share, spf=SPF):
    return f"{share:.2f}|{spf:.1f}"


reach = R["reach_pct"]
ALL, HALF, BASE = name(1), name(.5), name(0)
effect = R["effect_all"][f"{SPF:.1f}"]
stock = R["stock"]
nb = R["neighbourhood"]
group = R["group_reach_pct"]
macros = {
    # stock
    "HpSpf": f"{SPF:.1f}",
    "HpBoilerEfficiency": f"{100 * R['manifest']['eta']:.0f}",
    "HpHousesMillions": f"{stock['house_gas']['homes'] / 1e6:.1f}",
    "HpHouses": f"{stock['house_gas']['homes']:,}",
    "HpFlatsMillions": f"{stock['flat_gas']['homes'] / 1e6:.1f}",
    "HpHousesShareOfGas": f"{100 * stock['house_gas']['homes'] / R['manifest']['gas_heated']:.0f}",
    "HpHousesShareOfCore": f"{100 * stock['house_gas']['share_of_core']:.0f}",
    "HpElectricShareToday": f"{100 * R['electric_heating_share_of_core'][BASE]:.0f}",
    "HpElectricShareAll": f"{100 * R['electric_heating_share_of_core'][ALL]:.0f}",
    "HpFlatsRentedShare": f"{100 * stock['flat_gas']['rented_share_known']:.0f}",
    "HpHousesRentedShare": f"{100 * stock['house_gas']['rented_share_known']:.0f}",
    "HpFlatsLowerIncome": f"{stock['flat_gas']['mean_income_p10']:,.0f}",
    "HpHousesLowerIncome": f"{stock['house_gas']['mean_income_p10']:,.0f}",
    "HpMeanGasKwh": f"{round(R['manifest']['mean_gas_kwh'], -2):,.0f}",
    # reach of all homes, every house converted and half converted
    "HpReachSzeroAll": f"{reach[ALL]['S0']:.1f}",
    "HpReachSthreeAll": f"{reach[ALL]['S3']:.1f}",
    "HpReachSsevenAll": f"{reach[ALL]['S7']:.1f}",
    "HpReachSsevenHalf": f"{reach[HALF]['S7']:.1f}",
    "HpReachGasThreeAll": f"{reach[ALL]['gas_3x']:.1f}",
    "HpReachGasThreeToday": f"{reach[BASE]['gas_3x']:.1f}",
    "HpReachElecThreeAll": f"{reach[ALL]['electricity_3x']:.1f}",
    "HpReachElecThreeToday": f"{reach[BASE]['electricity_3x']:.1f}",
    "HpReachGasBackAll": f"{reach[ALL]['gas_S0_electricity_S7']:.1f}",
    "HpReachGasBackToday": f"{reach[BASE]['gas_S0_electricity_S7']:.1f}",
    "HpReachSsevenAllLow": f"{reach[name(1, 3.5)]['S7']:.1f}",
    "HpReachSsevenAllHigh": f"{reach[name(1, 2.5)]['S7']:.1f}",
    "HpReachSzeroAllLow": f"{reach[name(1, 3.5)]['S0']:.1f}",
    "HpReachSzeroAllHigh": f"{reach[name(1, 2.5)]['S0']:.1f}",
    # whole numbers for the abstract
    "HpRoundSsevenAll": f"{reach[ALL]['S7']:.0f}",
    "HpRoundElecThreeToday": f"{reach[BASE]['electricity_3x']:.0f}",
    "HpRoundElecThreeAll": f"{reach[ALL]['electricity_3x']:.0f}",
    # converted houses
    "HpHouseReachSsevenBase": f"{effect['S7']['base_reach']:.1f}",
    "HpHouseReachSsevenConv": f"{effect['S7']['conv_reach']:.1f}",
    "HpHouseCostSzeroBase": f"{effect['S0']['base_mean']:,.0f}",
    "HpHouseCostSzeroConv": f"{effect['S0']['conv_mean']:,.0f}",
    "HpHouseCostChangeSzero": f"{effect['S0']['delta_mean']:,.0f}",
    "HpHouseCostChangeSzeroPct": f"{100 * effect['S0']['delta_mean'] / effect['S0']['base_mean']:.0f}",
    "HpHouseCostSsevenBase": f"{effect['S7']['base_mean']:,.0f}",
    "HpHouseCostSavingSseven": f"{-effect['S7']['delta_mean']:,.0f}",
    "HpHouseCostSavingSsevenPct": f"{-100 * effect['S7']['delta_mean'] / effect['S7']['base_mean']:.0f}",
    "HpFlatReachSseven": f"{group[ALL]['flat_gas']['S7']:.1f}",
    "HpFlatReachGasThree": f"{group[ALL]['flat_gas']['gas_3x']:.1f}",
    # pass-through
    "HpParityPriceRatio": f"{R['parity_price_ratio']:.1f}",
    "HpPassCap": f"{100 * R['pass_through_observed']['cap_2027']:.0f}",
    "HpPassCrisis": f"{100 * R['pass_through_observed']['unmitigated_2022']:.0f}",
    "HpPassCostParity": f"{100 * R['pass_through_cost_parity']:.0f}",
    "HpPassReachParity": f"{100 * R['pass_through_reach_parity']:.0f}",
    # maps: share of today's most exposed quarter under the 2027 cap that is replaced
    # (pooled across authorities, 2027 unit rates: the definition of \VoneMoveCapToElecThree)
    "HpMapCapAll": f"{100 * nb[ALL]['map_pooled_cap_2027']:.0f}",
    "HpMapElecThreeToday": f"{100 * nb[BASE]['map_pooled_electricity_3x']:.0f}",
    "HpMapElecThreeHalf": f"{100 * nb[HALF]['map_pooled_electricity_3x']:.0f}",
    "HpMapElecThreeAll": f"{100 * nb[ALL]['map_pooled_electricity_3x']:.0f}",
    "HpMapGasThreeToday": f"{100 * nb[BASE]['map_pooled_gas_3x']:.0f}",
    "HpMapGasThreeAll": f"{100 * nb[ALL]['map_pooled_gas_3x']:.0f}",
    "HpMapGasBackToday": f"{100 * nb[BASE]['map_pooled_gas_2021_electricity_2027']:.0f}",
    "HpMapGasBackAll": f"{100 * nb[ALL]['map_pooled_gas_2021_electricity_2027']:.0f}",
    "HpTopFlatShareElecToday": f"{100 * nb[BASE]['top_flat_share_electricity_3x']:.0f}",
    "HpTopFlatShareElecAll": f"{100 * nb[ALL]['top_flat_share_electricity_3x']:.0f}",
    "HpTopFlatShareGasToday": f"{100 * nb[BASE]['top_flat_share_gas_3x']:.0f}",
    "HpTopFlatShareGasAll": f"{100 * nb[ALL]['top_flat_share_gas_3x']:.0f}",
    "HpAuthorities": f"{R['authorities']}",
}
lines = ["% Generated by electrification_values.py. Do not edit by hand."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")

# Supplementary table: share of homes at high burden by conversion share, seasonal performance and price state.
states = [("S0", "2021"), ("S3", "Late\\\\2022"), ("S4", "Guarantee"), ("S7", "2027\\\\cap"), ("gas_3x", "Gas\\\\$\\times3$"),
          ("electricity_3x", "Electricity\\\\$\\times3$"), ("gas_S0_electricity_S7", "Gas 2021,\\\\electricity\\\\2027")]
rows = [(0, SPF), (.25, SPF), (.5, SPF), (.75, SPF), (1, SPF), (.5, 2.5), (1, 2.5), (.5, 3.5), (1, 3.5)]
body = []
for share, spf in rows:
    sc = name(share, spf)
    cells = " & ".join(f"{reach[sc][s]:.1f}" for s, _ in states)
    electric = 100 * R["electric_heating_share_of_core"][sc]
    label = "--" if share == 0 else f"{spf:.1f}"
    body.append(f"{100 * share:.0f} & {label} & {electric:.0f} & {cells} \\\\")
    if (share, spf) == (1, SPF):
        body.append("\\midrule")
header = " & ".join(f"\\shortstack{{{label}}}" for _, label in states)
table = f"""\\begin{{table}}[htbp]
\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}
\\caption{{Homes at high burden after gas-heated houses convert to heat pumps.}}
\\label{{tab:electrification}}
\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{%
\\begin{{tabular}}{{@{{}}rrrrrrrrrr@{{}}}}
\\toprule
 & & & \\multicolumn{{7}}{{c}}{{Homes at high burden (\\%)}} \\\\
\\cmidrule(l){{4-10}}
\\shortstack{{Houses\\\\converted\\\\(\\%)}} & \\shortstack{{Seasonal\\\\performance}} & \\shortstack{{Electric\\\\heating\\\\(\\%)}} & {header} \\\\
\\midrule
{chr(10).join(body)}
\\bottomrule
\\end{{tabular}}}}
\\medskip
\\begin{{minipage}}{{0.98\\linewidth}}\\footnotesize\\textit{{Notes:}} Share of the {R['manifest']['core']:,} core homes with a burden of at least 10\\% at the local income tenth percentile. Houses are the {stock['house_gas']['homes']:,} gas-heated houses and bungalows; flats and maisonettes keep gas heating. Electric heating is the share of core homes heated by electricity after conversion. Dated tariffs are complete regional tariffs; the last three columns change unit rates and hold standing charges at their 2021 level.\\end{{minipage}}
\\end{{table}}
"""
TABLES.mkdir(parents=True, exist_ok=True)
(TABLES / "table_electrification.tex").write_text(table, encoding="utf-8")
for k, v in macros.items():
    print(f"{k:32s} {v}")
