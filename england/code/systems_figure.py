"""Housing systems in England, France and the United States: main-text Fig. 5 and Supplementary Fig. 4.

Usage:  python systems_figure.py out ../LaTeX/paper1_england/figures_v1      (run in the analysis folder)

Inputs: out/england_systems.csv, out/england_turnover_curve.csv (systems_england.py), out/v1_results.json (v1_analysis.py),
france/results/* (france_analysis.py) and us/results/* (us_national.py).
Outputs, in the figure folder given as second argument:
  fig_v1_05_transfer.pdf   main-text Fig. 5 in three panels: the rule in three countries, turnover against the relative
                           price move with the price moves that have occurred, and who each single-fuel shock reaches
  fig_s_systems.pdf        Supplementary Fig. 4: turnover by the electricity share of cost and by heating mix
"""
import argparse
import json
from io import BytesIO
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("summaries", type=Path)
parser.add_argument("figures", type=Path)
group = parser.add_mutually_exclusive_group()
group.add_argument("--panel-a-only", action="store_true")
group.add_argument("--panel-a-file", type=Path)
args = parser.parse_args()
OUT, FIG = args.summaries, args.figures
FIG.mkdir(parents=True, exist_ok=True)
GREY, LIGHT, DARK, BLUE, GREEN, PURPLE = "#8C8C8C", "#E6E6E6", "#222222", "#0072B2", "#009E73", "#CC79A7"
mpl.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8.2, "axes.labelsize": 7.8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 6.4, "axes.linewidth": 0.65, "axes.edgecolor": DARK, "pdf.fonttype": 42,
                     "lines.linewidth": 1.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3,
                     "ytick.major.size": 3, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})

eng = pd.read_csv(OUT / "england_systems.csv")
fra = pd.read_csv("france/results/france_systems.csv", dtype={"departement": str})
usa = pd.read_csv("us/results/us_counties.csv", dtype={"county": str})
V1 = json.loads((OUT / "v1_results.json").read_text(encoding="utf-8"))
FR = json.loads(Path("france/results/france_summary.json").read_text(encoding="utf-8"))["primary"]
US = json.loads(Path("us/results/us_summary.json").read_text(encoding="utf-8"))
# label, table, colour, marker, hollow, cost-share group edges (%), heating-mix group edges (%), groups for the rule panel
SETS = [("England, heating cost", eng[eng.basis.eq("heating")], DARK, "o", True, [0, 13, 15, 17, 20, 100], [0, 6, 9, 12, 16, 22, 40], 8),
        ("England, with appliance load", eng[eng.basis.eq("with_appliances")], GREY, "o", False, [0, 47.5, 50, 100], None, None),
        ("France, certificate cost", fra, PURPLE, "^", False, [0, 45, 52.5, 60, 67.5, 100], [0, 30, 40, 50, 60, 100], 5),
        ("United States, whole bill", usa, BLUE, "s", False, [0, 55, 65, 75, 85, 92.5, 100], [0, 20, 35, 50, 65, 80, 100], 6)]
STRESS = [("electricity_x3", "Electricity ×3"), ("gas_x3", "Gas ×3")]


def grouped(d, column, edges, value):
    g = d.groupby(pd.cut(d[column] * 100, edges, include_lowest=True), observed=True)
    m = g.agg(x=(column, "mean"), y=(value, "mean"), lo=(value, lambda v: v.quantile(.25)), hi=(value, lambda v: v.quantile(.75)), n=(value, "size"))
    return m[m.n.ge(5)]


def series(ax, column, value, which, legend=True):
    for label, d, colour, marker, hollow, cost_edges, mix_edges, _ in SETS:
        edges = cost_edges if which == "cost" else mix_edges
        if edges is None:
            continue
        d = d.assign(difference=d.electricity_x3 - d.gas_x3)
        ax.scatter(d[column] * 100, d[value] * 100, s=2.5, color=colour, alpha=.13, linewidths=0, rasterized=True)
        m = grouped(d, column, edges, value)
        ax.vlines(m.x * 100, m.lo * 100, m.hi * 100, color=colour, lw=.7, zorder=3)
        ax.plot(m.x * 100, m.y * 100, "-", color=colour, lw=.9, marker=marker, ms=4.2, mfc="white" if hollow else colour, mec=colour, mew=.8,
                zorder=4, label=label if legend else None)


def curves():
    ce = pd.read_csv(OUT / "england_turnover_curve.csv")
    cf = pd.read_csv("france/results/france_turnover_curve.csv"); cu = pd.read_csv("us/results/us_turnover_curve.csv")
    return [("England", ce.rho, ce.heating_mean, ce.heating_q25, ce.heating_q75, DARK, "-"),
            ("England, with appliance load", ce.rho, ce.with_appliances_mean, None, None, GREY, "--"),
            ("France", cf.rho, cf["mean"], cf.q25, cf.q75, PURPLE, "-"),
            ("United States", cu.rho, cu["mean"], cu.q25, cu.q75, BLUE, "-")]


def reach_rows():
    e, f = V1["by_fuel"], FR["homes_at_high_burden"]
    u = US["below_30pct_ami"]["households_at_high_burden_by_fuel"]
    return [("England", "gas ×3", e["mains_gas"]["reach_gas_3x"], e["electricity"]["reach_gas_3x"]),
            ("England", "electricity ×3", e["mains_gas"]["reach_electricity_3x"], e["electricity"]["reach_electricity_3x"]),
            ("France", "gas ×3", f["gas"]["gas_x3"], f["electric"]["gas_x3"]),
            ("France", "electricity ×3", f["gas"]["electricity_x3"], f["electric"]["electricity_x3"]),
            ("United States", "gas ×3", u["gas"]["gas_x3"], u["electric"]["gas_x3"]),
            ("United States", "electricity ×3", u["gas"]["electricity_x3"], u["electric"]["electricity_x3"])]


# The price moves that have occurred, relative to 2021: (relative price move, share of the most exposed quarter replaced).
t21, fs, um = V1["turnover_2021"], FR["own_price_states"], US["own_price_moves"]
MOVES = {"England": {"first": (t21["2022_unmitigated_S3"]["rho"], t21["2022_unmitigated_S3"]["mean"]),
                     "latest": (t21["2027_cap_S7"]["rho"], t21["2027_cap_S7"]["mean"]), "label": "2027 cap"},
         "France": {"first": (fs["oct_dec_2022"]["rho"], fs["oct_dec_2022"]["mean_replaced"]),
                    "latest": (fs["november_2026"]["rho"], fs["november_2026"]["mean_replaced"]), "label": "November 2026"},
         "United States": {"first": (um["rho_2022"]["mean"], um["replaced_2022"]["mean"]),
                           "latest": (um["rho_latest12"]["mean"], um["replaced_latest12"]["mean"]), "label": "2025–26"}}

# ------------------------------------------------------------------ main-text Fig. 5
W, H = 520, 270
fig = plt.figure(figsize=(W / 72, H / 72))


def head(x, letter, text):
    fig.text((x + 3) / W, 1 - 10.6 / H, letter, fontweight="bold", fontsize=10, va="baseline")
    fig.text((x + 18) / W, 1 - 10.2 / H, text, fontweight="bold", fontsize=8.2, va="baseline")


def place(left, bottom, width, height):
    return fig.add_axes([left / W, bottom / H, width / W, height / H])


# a: predicted turnover against turnover from reranking neighbourhoods
def draw_panel_a():
    head(0, "a", "The rule in three countries")
    for (value, name), bottom in zip(STRESS, (146, 34)):
        ax = place(34, bottom, 122, 92)
        ax.plot([0, 60], [0, 60], color=DARK, lw=.5, ls="--")
        for label, d, colour, marker, hollow, _, _, groups in SETS:
            if groups is None:
                continue
            p, o = d["rule_" + value] * 100, d[value] * 100
            ax.scatter(p, o, s=2.2, color=colour, alpha=.13, linewidths=0, rasterized=True)
            m = pd.DataFrame({"p": p, "o": o}).groupby(pd.qcut(p, groups, duplicates="drop"), observed=True).mean()
            ax.plot(m.p, m.o, "-", color=colour, lw=.9, marker=marker, ms=3.4, mfc="white" if hollow else colour, mec=colour, mew=.7,
                    label=label.split(",")[0])
        ax.set(xlim=(0, 60), ylim=(0, 60)); ax.set_xticks([0, 20, 40, 60]); ax.set_yticks([0, 20, 40, 60])
        ax.text(58.5, 3, name, ha="right", fontsize=7, fontweight="bold", color=GREEN if value == "electricity_x3" else DARK)
        if value == "electricity_x3":
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.065), ncol=3, fontsize=6.2,
                      handlelength=1.0, columnspacing=.9, handletextpad=.35, borderaxespad=0, borderpad=0)
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Predicted turnover (%)", fontsize=7.3)
    # The vertical title in the final panel uses an unkerned initial T.
    # Draw both runs on the same baseline, starting at the published page coordinates.
    label_style = dict(rotation=90, rotation_mode="anchor", ha="left", va="baseline", fontsize=7.3)
    left, bottom = 12.09375, 62.4375
    fig.text(left / W, bottom / H, "T", **label_style)
    fig.text(left / W, (bottom + 7.3 * .611) / H, "urnover from reranking neighbourhoods (%)", **label_style)

if args.panel_a_file is None:
    draw_panel_a()
if args.panel_a_only:
    fig.savefig(FIG / "panel-a.pdf", dpi=300)
    plt.close(fig)
    raise SystemExit(0)

# b: turnover against the relative price move, with the moves that have occurred
head(172, "b", "Turnover and the price moves so far")
ax = place(204, 34, 142, 204)
for label, rho, mean, lo, hi, colour, ls in curves():
    keep = (rho >= .25) & (rho <= 4)
    if lo is not None:
        ax.fill_between(rho[keep], lo[keep] * 100, hi[keep] * 100, color=colour, alpha=.11, lw=0)
    ax.plot(rho[keep], mean[keep] * 100, color=colour, lw=1.15 if ls == "-" else .9, ls=ls, label=label)
ax.axvline(1, color=DARK, lw=.5, ls="--")
offsets = {"England": (.262, 3.0, "left"), "France": (.262, 27.5, "left"), "United States": (1.45, 3.2, "left")}
for (country, m), colour, marker in zip(MOVES.items(), (DARK, PURPLE, BLUE), ("o", "^", "s")):
    ax.scatter(m["first"][0], m["first"][1] * 100, s=20, marker=marker, facecolor="white", edgecolor=colour, linewidth=.9, zorder=6)
    ax.scatter(m["latest"][0], m["latest"][1] * 100, s=24, marker=marker, color=colour, edgecolor="white", linewidth=.5, zorder=7)
    x, y, ha = offsets[country]
    ax.annotate(f"{m['label']}: {m['latest'][1] * 100:.0f}%", (m["latest"][0], m["latest"][1] * 100), xytext=(x, y), textcoords="data",
                fontsize=6.0, color=colour, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color=colour, lw=.5, shrinkA=1, shrinkB=3, relpos=(.5, 1 if country == "France" else 0)))
ax.set(xscale="log", xlim=(.25, 4), ylim=(0, 45), xlabel="Electricity price multiple ÷ gas price multiple, since 2021",
       ylabel="Most exposed quarter replaced since 2021 (%)")
ax.xaxis.label.set_fontsize(7.3); ax.yaxis.label.set_fontsize(7.3)
ax.set_xticks([.25, .5, 1, 2, 4]); ax.set_xticklabels(["¼", "½", "1", "2", "4"]); ax.minorticks_off()
ax.text(.262, 43.3, "gas-led", fontsize=6.3, color=GREY); ax.text(3.8, 43.3, "electricity-led", fontsize=6.3, color=GREY, ha="right")
ax.legend(loc="upper center", bbox_to_anchor=(.5, .945), fontsize=5.7, handlelength=1.5, labelspacing=.25, frameon=True, facecolor="white",
          edgecolor="none", framealpha=1, borderpad=.25)

# c: who each single-fuel shock reaches
head(362, "c", "Who each shock reaches")
ax = place(424, 34, 88, 190)
ys = []
for i, (country, stress, g, e) in enumerate(reach_rows()):
    y = i + .5 * (i // 2); ys.append(y)
    ax.plot([g * 100, e * 100], [y, y], color=LIGHT, lw=3, solid_capstyle="round", zorder=1)
    ax.scatter(g * 100, y, s=24, color=DARK, zorder=3); ax.scatter(e * 100, y, s=24, color=GREEN, zorder=4)
    near = abs(g - e) < .06
    ax.text(g * 100 - (3 if near else 0), y - .3, f"{g * 100:.0f}", ha="right" if near else "center", fontsize=5.9, color=DARK)
    ax.text(e * 100 + (3 if near else 0), y - .3, f"{e * 100:.0f}", ha="left" if near else "center", fontsize=5.9, color=GREEN)
ax.set_yticks(ys); ax.set_yticklabels([f"{c}\n{s}" for c, s, *_ in reach_rows()], fontsize=6.0, linespacing=1.05)
ax.set_ylim(max(ys) + .55, -.75); ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.tick_params(axis="y", length=0)
ax.set_xlabel("At high burden (%)", fontsize=7.3)
ax.scatter([], [], s=18, color=DARK, label="Gas-heated"); ax.scatter([], [], s=18, color=GREEN, label="Electrically heated")
ax.legend(loc="lower right", bbox_to_anchor=(1.04, 1.0), ncol=1, handletextpad=.2, fontsize=5.9, labelspacing=.25)
if args.panel_a_file:
    import pymupdf

    with BytesIO() as canvas:
        fig.savefig(canvas, format="pdf", dpi=300)
        with pymupdf.open(stream=canvas.getvalue(), filetype="pdf") as final, pymupdf.open(args.panel_a_file) as panel:
            extent = pymupdf.Rect(0, 0, 168, 270)
            panel[0].clip_to_rect(extent)
            final[0].show_pdf_page(extent, panel, 0, clip=extent)
            final.save(FIG / "fig_v1_05_transfer.pdf", garbage=4, deflate=True)
            final[0].get_pixmap(dpi=170).save(OUT / "fig_v1_05_transfer.png")
else:
    fig.savefig(FIG / "fig_v1_05_transfer.pdf", dpi=300)
    fig.savefig(OUT / "fig_v1_05_transfer.png", dpi=170)
plt.close(fig)

# ------------------------------------------------------------------ Supplementary Fig. 4
fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(2, 3, wspace=.45, hspace=.55, left=.08, right=.985, top=.93, bottom=.1)
letters = iter("abcde")


def title(ax, text):
    ax.set_title(f"{next(letters)}  {text}", loc="left", fontweight="bold", x=-.22)


for k, (value, name) in enumerate(STRESS):
    ax = fig.add_subplot(gs[0, k])
    series(ax, "electricity_cost_share_median", value, "cost")
    ax.set(xlim=(0, 100), ylim=(0, 50), xlabel="Electricity share of cost (%)", ylabel="Most exposed quarter replaced (%)")
    title(ax, f"{name}, by share of cost")
    if k == 0:
        handles, labels = ax.get_legend_handles_labels()
ax = fig.add_subplot(gs[0, 2])
series(ax, "electricity_cost_share_median", "difference", "cost", legend=False)
ax.axhline(0, color=DARK, lw=.5, ls="--")
ax.set(xlim=(0, 100), ylim=(-25, 35), xlabel="Electricity share of cost (%)", ylabel="Electricity ×3 minus gas ×3\n(percentage points)")
ax.text(98, 33, "electricity ×3 replaces more", ha="right", va="top", fontsize=6.0, color=GREEN)
ax.text(2, -24, "gas ×3 replaces more", ha="left", va="bottom", fontsize=6.0, color=DARK)
title(ax, "Difference between the stresses")
for k, (value, name) in enumerate(STRESS):
    ax = fig.add_subplot(gs[1, k])
    series(ax, "electric_heating_share", value, "mix", legend=False)
    ax.set(xlim=(0, 100), ylim=(0, 50), xlabel="Homes with electric main heating (%)", ylabel="Most exposed quarter replaced (%)")
    title(ax, f"{name}, by heating mix")
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(.02, .92), fontsize=6.8, handlelength=1.8, labelspacing=.7, title="Housing systems",
          title_fontsize=7.2, alignment="left")
ax.text(.04, .12, "Small points: systems\nLarge symbols: group means\nBars: interquartile range", fontsize=6.4, color=GREY, transform=ax.transAxes, linespacing=1.5)
fig.savefig(FIG / "fig_s_systems.pdf", dpi=300); fig.savefig(OUT / "fig_s_systems.png", dpi=150); plt.close(fig)

for country, m in MOVES.items():
    print(f"{country:14s} first move {m['first'][0]:.3f} -> {m['first'][1] * 100:.1f}%   latest ({m['label']}) {m['latest'][0]:.3f} -> {m['latest'][1] * 100:.1f}%")
for label, d, *_ in SETS:
    print(f"{label:32s} systems {len(d):4d}  rule r: electricity {np.corrcoef(d.rule_electricity_x3, d.electricity_x3)[0, 1]:.2f}, gas {np.corrcoef(d.rule_gas_x3, d.gas_x3)[0, 1]:.2f}")
