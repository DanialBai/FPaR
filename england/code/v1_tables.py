"""Write the v1 supplementary tables from out/v1_results.json.  Usage: python3 v1_tables.py out ../LaTeX/paper1_england/si/generated_v1"""
import json, sys
from pathlib import Path
R = json.loads((Path(sys.argv[1]) / "v1_results.json").read_text(encoding="utf-8")); D = Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True)
p = lambda v, d=1: f"{100 * v:.{d}f}"


def table(name, caption, label, spec, head, rows, notes):
    body = " \\\\\n".join(" & ".join(r) for r in rows)
    (D / f"{name}.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\caption{" + caption + "}\n\\label{" + label + "}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + head + " \\\\\n\\midrule\n"
        + body + " \\\\\n\\bottomrule\n\\end{tabular}}\n\\medskip\n\\begin{minipage}{0.98\\linewidth}\\footnotesize\\textit{Notes:} " + notes + "\\end{minipage}\n\\end{table}\n")


t21 = R["turnover_2021"]
cases = [("gas_only_x3", "Gas $\\times3$, electricity at S0"), ("2027_cap_S7", "January--March 2027 cap (S7)"), ("2022_unmitigated_S3", "Late 2022, unmitigated (S3)"),
         ("2027_electricity_plus50", "S7 with electricity $+50\\%$"), ("electricity_catches_gas", "Electricity rise equals gas rise"),
         ("rho_1.5", "Electricity rise 1.5 times gas rise"), ("gas_at_2021_electricity_2027", "Gas at S0, electricity at S7"),
         ("rho_2", "Electricity rise twice gas rise"), ("electricity_only_x3", "Electricity $\\times3$, gas at S0")]
rows = [[n, f"{t21[k]['rho']:.2f}"] + [p(t21[k][c]) for c in ("mean", "q25", "q75", "pooled", "appliances", "rating", "rating_appliances")] for k, n in cases]
table("table_v1_turnover", "Turnover of the most exposed quarter relative to the 2021 ranking, by relative price move and specification (\\%).", "tab:v1-turnover", "lrrrrrrrr",
      " &  & \\multicolumn{4}{c}{Primary} & \\multicolumn{3}{c}{Checks (mean of authorities)} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}\n"
      "Price case & $\\rho=m_e/m_g$ & Mean & Q25 & Q75 & Pooled & Appliance load & Rating-method prices & Both", rows,
      "Share of each authority's most exposed quarter of neighbourhoods under the stated unit rates that lies outside its most exposed quarter at S0, "
      f"for {R['turnover_2021_authorities']} authorities with at least 20 assessable neighbourhoods; standing charges are at S0. Pooled divides all replaced neighbourhoods by all top-quarter neighbourhoods. "
      "Each check recomputes the S0 ranking under its own specification. The appliance load adds 2,500\\,kWh of electricity a year to every home; the rating-method check "
      "prices each home at the fixed fuel prices of its rating method (SAP 2012 or SAP 10.2) instead of the 2021 tariffs.")

ip = R["income_pairing_2027"]
rows = [[n, f"{ip[k]['hidden']:,}", f"{ip[k]['jaccard_with_p10']:.2f}", f"{ip[k]['rank_rho']:.3f}"] for k, n in
        (("income_q25", "25th percentile of local income"), ("income_q50", "Median local income"), ("mean_probability", "Mean probability over all incomes"),
         ("rank_matched", "Incomes in the order of costs (bound)"), ("rank_reversed", "Incomes in reverse order of costs (bound)")) if k in ip]
table("table_v1_pairing", "Hidden hotspots under the 2027 cap when homes are tested at other income positions.", "tab:v1-pairing", "lrrr",
      "Income position & Hidden & Jaccard with tenth percentile & Rank $\\rho$ with tenth percentile", rows,
      "The primary analysis tests each home at the tenth percentile of the fitted neighbourhood income distribution "
      f"({R['s7_vs_reference']['hidden_S7']:,} hidden hotspots under S7). The two bounds give each home of a neighbourhood one quantile of the fitted distribution, "
      "the costliest home the highest income or the lowest; neighbourhood exposure is then the mean burden of its homes.")
print(sorted(x.name for x in D.iterdir()))
