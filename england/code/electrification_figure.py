"""Main-text Fig. 6: heat-pump conversion of gas-heated houses.

    python -I electrification_figure.py <analysis output folder> <figure folder>

Reads the tables written by electrification_analysis.py and writes fig_v1_06_electrification.pdf (and a PNG preview
in the figure folder). Colours: the 2021 reference line is neutral; the three chromatic series (2027 cap,
gas-only and electricity-led states) and the three-step ramp of conversion shares passed the palette checks.
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT, NEW = Path(sys.argv[1]), Path(sys.argv[2])
R = json.loads((OUT / "electrification_results.json").read_text())
INK, GRID = "#213640", "#E2E8EA"
NEUTRAL, BLUE, VERMILLION, GREEN = "#77848B", "#0072B2", "#D55E00", "#009E73"
RAMP = ["#9DB2BD", "#5F8696", "#1F4E63"]
DASH, DOT = (0, (4.2, 2.0)), (0, (1.2, 1.6))
STATES = {  # key: label, colour, line style, marker
    "S0": ("2021 prices", NEUTRAL, "-", "o"),
    "S7": ("2027 cap", BLUE, "-", "^"),
    "gas_3x": ("Gas only ×3", VERMILLION, DASH, "s"),
    "electricity_3x": ("Electricity only ×3", GREEN, DASH, "D"),
    "gas_S0_electricity_S7": ("Gas at 2021, electricity at 2027", GREEN, DOT, "o"),
}
SPF = R["manifest"]["spf_central"]
SHARES = [0, .1, .25, .5, .75, 1]


def name(share):
    return f"{share:.2f}|{SPF:.1f}"


def spread(values, gap):
    """Move label positions apart so that neighbours are at least `gap` apart, keeping their order."""
    order = np.argsort(values)
    y = np.array(values, float)[order]
    for _ in range(200):
        moved = False
        for i in range(len(y) - 1):
            if y[i + 1] - y[i] < gap:
                shift = (gap - (y[i + 1] - y[i])) / 2
                y[i] -= shift
                y[i + 1] += shift
                moved = True
        if not moved:
            break
    out = np.empty_like(y)
    out[order] = y
    return out


def end_labels(ax, x, values, side, gap):
    pos = spread(values, gap)
    for v, p in zip(values, pos):
        ax.annotate(f"{v:.0f}", (x, p), xytext=(4.5 if side == "right" else -4.5, 0), textcoords="offset points",
                    ha="left" if side == "right" else "right", va="center", fontsize=6.9, color=INK, annotation_clip=False)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, width=.62, pad=2.5)
    ax.yaxis.grid(True, color=GRID, lw=.5)
    ax.set_axisbelow(True)


with mpl.rc_context({"font.family": "Arial", "font.size": 7.4, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": "#51636C", "axes.labelsize": 7.4, "xtick.color": INK, "ytick.color": INK,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": .6, "axes.labelpad": 3.2,
                     "pdf.fonttype": 42, "pdf.compression": 6, "legend.frameon": False}):
    fig = plt.figure(figsize=(183 / 25.4, 78 / 25.4))
    width, height = fig.get_size_inches() * 72
    left, right, gutter = 47, 17, 60
    column = (width - left - right - 2 * gutter) / 3
    grid = fig.add_gridspec(1, 3, left=left / width, right=1 - right / width, top=1 - 31 / height, bottom=50 / height,
                            wspace=gutter / column)
    reach_ax, pass_ax, map_ax = (fig.add_subplot(grid[0, i]) for i in range(3))
    for ax in (reach_ax, pass_ax, map_ax):
        style(ax)
    for ax in (reach_ax, map_ax):  # room between the axis and the first point for the starting values
        ax.spines["left"].set_position(("outward", 17))
    x = 100 * np.array(SHARES)

    # a. Homes at high burden as houses convert.
    handles = []
    for key, (label, colour, ls, marker) in STATES.items():
        y = [R["reach_pct"][name(s)][key] for s in SHARES]
        line, = reach_ax.plot(x, y, color=colour, ls=ls, lw=1.6, marker=marker, ms=3.4, mfc=colour, mec="white", mew=.6,
                              markevery=[0, len(x) - 1], zorder=3, clip_on=False, label=label)
        handles.append(line)
    keys = list(STATES)
    end_labels(reach_ax, 0, [R["reach_pct"][name(0)][k] for k in keys], "left", 5.6)
    end_labels(reach_ax, 100, [R["reach_pct"][name(1)][k] for k in keys], "right", 5.6)
    reach_ax.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100],
                 xlabel="Gas-heated houses converted (%)", ylabel="Homes at high burden (%)")
    reach_ax.yaxis.set_label_coords(-.305, .5)

    # b. A threefold gas price with electricity following.
    pt = pd.read_csv(OUT / "pass_through_reach.csv")
    stocks = [(0.0, "None"), (0.5, "Half"), (1.0, "All")]
    stock_handles = []
    for (share, label), colour in zip(stocks, RAMP):
        d = pt[np.isclose(pt.share, share)].sort_values("b")
        line, = pass_ax.plot(100 * d.b, d.reach, color=colour, lw=1.6, zorder=3, label=label)
        stock_handles.append(line)
    observed = R["pass_through_observed"]
    for key, label, align in (("cap_2027", "2027 cap", "right"), ("unmitigated_2022", "Late 2022", "left")):
        b = 100 * observed[key]
        pass_ax.axvline(b, color="#73858C", lw=.65, zorder=1)
        pass_ax.annotate(f"{label}\n{b:.0f}%", (b, 1), xycoords=("data", "axes fraction"),
                         xytext=(-3 if align == "right" else 3, 3.5), textcoords="offset points", ha=align, va="bottom",
                         fontsize=6.9, linespacing=1.05, annotation_clip=False)
    parity = 100 * R["pass_through_reach_parity"]
    level = float(np.interp(parity, 100 * pt[pt.share.eq(0)].sort_values("b").b, pt[pt.share.eq(0)].sort_values("b").reach))
    pass_ax.plot(parity, level, marker="o", ms=4.2, mfc="white", mec=INK, mew=.8, ls="none", zorder=5)
    pass_ax.annotate(f"Equal at {parity:.0f}%", (parity, level), xytext=(9, -15), textcoords="offset points", ha="left",
                     va="top", fontsize=6.9, arrowprops=dict(arrowstyle="-", color="#72828A", lw=.6, shrinkA=1, shrinkB=3))
    pass_ax.set(xlim=(0, 100), ylim=(25, 90), xticks=[0, 25, 50, 75, 100], yticks=[30, 45, 60, 75, 90],
                xlabel="Electricity rise as share of gas rise (%)", ylabel="Homes at high burden (%)")
    pass_ax.yaxis.set_label_coords(-.185, .5)
    pass_ax.legend(handles=stock_handles, title="Houses converted", loc="lower right", bbox_to_anchor=(1.0, .0),
                   fontsize=6.9, title_fontsize=6.9, handlelength=1.6, handletextpad=.5, labelspacing=.3, borderpad=.25,
                   borderaxespad=.2, alignment="left", frameon=True, facecolor="white", edgecolor="none", framealpha=1)

    # c. Today's most exposed quarter under the 2027 cap, against the converted stock under other price states.
    shift = pd.read_csv(OUT / "map_shift_by_share.csv")
    series = [("cap_2027", "S7", False), ("gas_3x", "gas_3x", True), ("electricity_3x", "electricity_3x", True),
              ("gas_2021_electricity_2027", "gas_S0_electricity_S7", False)]
    starts, ends = [], []
    for measure, key, band in series:
        d = shift[shift.measure.eq(measure)].sort_values("share")
        _, colour, ls, marker = STATES[key]
        if band:
            map_ax.fill_between(100 * d.share, 100 * d.q25, 100 * d.q75, color=colour, alpha=.10, lw=0, zorder=1)
        map_ax.plot(100 * d.share, 100 * d.pooled, color=colour, ls=ls, lw=1.6, marker=marker, ms=3.4, mfc=colour,
                    mec="white", mew=.6, markevery=[0, len(d) - 1], zorder=3, clip_on=False)
        starts.append(100 * d.pooled.iloc[0])
        ends.append(100 * d.pooled.iloc[-1])
    end_labels(map_ax, 0, starts, "left", 3.1)
    end_labels(map_ax, 100, ends, "right", 3.1)
    map_ax.set(xlim=(0, 100), ylim=(0, 48), xticks=[0, 25, 50, 75, 100], yticks=[0, 10, 20, 30, 40],
               xlabel="Gas-heated houses converted (%)", ylabel="Most exposed quarter replaced (%)")
    map_ax.yaxis.set_label_coords(-.305, .5)

    for ax, letter, title, shift_left in [(reach_ax, "a", "Reach as houses convert", 44),
                                          (pass_ax, "b", "Gas ×3, electricity following", 30),
                                          (map_ax, "c", "Today's list after conversion", 44)]:
        box = ax.get_position()
        fig.text(box.x0 - shift_left / width, box.y1 + 19 / height, letter, va="baseline", fontsize=11, fontweight="bold")
        fig.text(box.x0 - (shift_left - 14) / width, box.y1 + 19 / height, title, va="baseline", fontsize=8.9,
                 fontweight="bold")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 6 / height), ncol=5, handlelength=2.3,
               columnspacing=1.5, handletextpad=.5, borderpad=0, borderaxespad=0, fontsize=6.9)
    NEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(NEW / "fig_v1_06_electrification.pdf", dpi=520,
                metadata={"Title": "Heat-pump conversion of gas-heated houses and exposure to price shocks"})
    fig.savefig(NEW / "fig_v1_06_electrification.png", dpi=300)
    plt.close(fig)
print("written", NEW / "fig_v1_06_electrification.pdf")
