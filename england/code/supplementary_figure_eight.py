"""Draw Supplementary Figure 8 from the heat-pump conversion run and the house-level histogram."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from figure_one import GRID, INK, MUTED, STYLE, axes_at, heading, text_at


STEM = "fig_v2_s_conversion_performance"
PRICES = (("S0", "2021 prices"), ("S6d", "Oct–Dec 2026"), ("S7", "Jan–Mar 2027 cap"),
          ("gas_3x", "Gas ×3 only"), ("electricity_3x", "Electricity ×3 only"))
# Colours link the panels. The four symbols distinguish the converted shares in panel a.
PERFORMANCES = (
    ("2.5", "2.5", "#8B5977", "o", (0, (1.3, 1.5))),
    ("2.8", "2.8 (main)", "#195779", "o", "-"),
    ("3.5", "3.5", "#137F69", "^", "-"),
    ("graded", "Graded by efficiency band", "#AF602A", "D", (0, (3.4, 1.7))),
)


def reach_panel(fig, results, detail, top, height):
    ax = axes_at(fig, 74, top, 150, height)
    ax.set_gid("panel-a")
    keys = [p for p, label in PRICES]
    rows = np.arange(len(PRICES))[::-1]
    base_key = f"0.00|{results['manifest']['spf_central']:.1f}"
    base = np.array([results["reach_pct"][base_key][p] for p in keys])
    converted = np.array([[detail["orders"][f"random|1.00|{spf}"]["reach"][p] for p in keys]
                          for spf, *_ in PERFORMANCES])
    values = np.r_[base, converted.ravel()]
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 100)):
        raise ValueError("The high-burden shares must be percentages from zero to 100.")

    xmax = max(20, 20 * np.ceil(values.max() / 20))
    ax.set(xlim=(0, xmax + 1.3), ylim=(-.5, len(rows) - .5), xticks=np.arange(0, xmax + 1, 20),
           xlabel="All homes at high burden (%)")
    ax.set_yticks(rows, [label for _, label in PRICES])
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5.0, labelsize=7.45)
    ax.grid(axis="x", linewidth=.5, color=GRID)
    for mid in rows[:-1] - .5:
        ax.axhline(mid, lw=.45, color="#E5EBED", zorder=0)

    for j, (spf, label, colour, marker, _) in enumerate(PERFORMANCES):
        # Separate lanes keep the central and band-graded results visible even when they coincide.
        y = rows + (.27 - .18 * j)
        ax.hlines(y, base, converted[j], color=colour, alpha=.69, linewidth=.84,
                  gid=f"reach-{spf}-segments", zorder=2)
        ax.plot(converted[j], y, ls="none", marker=marker, color=colour, mec=colour,
                mfc="white" if spf == "2.5" else colour, mew=.72, ms=3.45,
                gid=f"reach-{spf}-converted", zorder=4)
    ax.vlines(base, rows - .34, rows + .34, lw=1.1, color=INK, gid="reach-unconverted", zorder=3)


def break_even_panel(fig, detail, histogram, top, height):
    ax = axes_at(fig, 272, top, 204, height)
    ax.set_gid("panel-b")
    keys = [spf for spf, *_ in PERFORMANCES]
    hist = histogram.loc[histogram.band.eq("all")].pivot(index="bin", columns="spf", values="homes").sort_index()
    hist = hist.loc[:, keys]
    if (hist.isna().any().any() or hist.lt(0).any().any() or not np.all(np.diff(hist.index) == 1)
            or detail["houses"] <= 0 or not hist.sum().eq(detail["houses"]).all()):
        raise ValueError("Expected one complete one-point histogram per performance case for all gas-heated houses.")
    occupied = hist.index[hist.gt(0).any(axis=1)]
    first, last = occupied.min(), occupied.max()
    if first > 0:
        left = max(1, 5 * np.floor((first - 1) / 5))
        ax.set_xscale("log")
        ticks = [v for v in (10, 20, 30, 50, 80, 150) if left <= v < last]
        ax.set_xlim(left, last * 1.055)
        ticks.append(last)
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        xlabel = "Break-even threshold (% of gas rise, log scale)"
    else:
        left = first
        ax.set_xlim(left - 1, last + 1)
        xlabel = "Break-even threshold (% of gas rise)"
    ax.set(ylim=(-3, 103), yticks=[0, 25, 50, 75, 100],
           ylabel="Houses at or above threshold (%)", xlabel=xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=.5, color=GRID)

    for key, label, ha, dx in (("cap_2027", "2027 cap", "right", -1),
                                ("unmitigated_2022", "Late 2022", "left", 1)):
        share = detail["pass_through_observed"][key]
        ax.axvline(share, color="#7D919C", lw=.72, ls=(0, (2.5, 2.2)), zorder=1, gid=f"tariff-{key}")
        ax.annotate(f"{label}  {share:.0f}%", (share, 1), xycoords=("data", "axes fraction"),
                    xytext=(dx, 4), textcoords="offset points", ha=ha, va="bottom", fontsize=7.2,
                    color=MUTED, annotation_clip=False)

    # At a bin's lower edge the reverse cumulative count is exact, including the open upper bin.
    tail = (100 * hist.iloc[::-1].cumsum().iloc[::-1] / hist.sum()).loc[left:last]
    for spf, _, colour, _, dash in PERFORMANCES:
        ax.step(tail.index, tail[spf], where="post", lw=1.35 if spf == "2.8" else 1.12,
                color=colour, ls=dash, gid=f"break-even-{spf}", zorder=4 if spf == "2.8" else 3)


def draw_figure(results, detail, histogram, output, preview_dir=None):
    style = {**STYLE, "font.size": 7.7, "axes.labelsize": 7.75, "axes.labelpad": 3.4,
             "axes.axisbelow": True, "path.simplify": False, "xtick.labelsize": 7.15, "ytick.labelsize": 7.15,
             "xtick.major.size": 2.7, "ytick.major.size": 2.7,
             "xtick.major.width": .58, "ytick.major.width": .58}
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(172 / 25.4, 80 / 25.4))
        width, height = fig.get_size_inches() * 72
        heading(fig, 4, 31, "a", "High burden after conversion")
        heading(fig, 240, 31, "b", "Break-even for gas-heated houses")
        text_at(fig, 78, 50, "No conversion", fontsize=7.2, color=MUTED)
        fig.add_artist(Line2D([73 / width] * 2, [1 - 46.5 / height, 1 - 53.5 / height],
                              transform=fig.transFigure, lw=1.1, color=INK))
        text_at(fig, 80, 10, "Seasonal performance", fontsize=7.65, weight="bold")
        handles = [Line2D([], [], color=colour, ls=dash, lw=1.2, marker=marker, ms=3.65,
                          mfc="white" if spf == "2.5" else colour, mec=colour, mew=.72, label=label)
                   for spf, label, colour, marker, dash in PERFORMANCES]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(169 / width, 1 - 10 / height),
                   ncol=4, frameon=False, fontsize=7.65, handlelength=1.6, handletextpad=.4,
                   columnspacing=1.5, borderpad=0, borderaxespad=0)
        top, plot_height = 64, height - 64 - 32
        reach_panel(fig, results, detail, top, plot_height)
        break_even_panel(fig, detail, histogram, top, plot_height)
        output.mkdir(parents=True, exist_ok=True)
        for suffix in ("pdf", "svg", "png"):
            fig.savefig(output / f"{STEM}.{suffix}", dpi=300,
                        metadata={"Title": "Heat-pump performance, high burden and house-level break-even thresholds"})
        plt.close(fig)
    if preview_dir is not None and preview_dir.resolve() != output.resolve():
        preview_dir.mkdir(parents=True, exist_ok=True)
        copyfile(output / f"{STEM}.png", preview_dir / f"{STEM}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    args = parser.parse_args()
    run = json.loads((args.summaries / "electrification_results.json").read_text(encoding="utf-8"))
    detail = json.loads((args.summaries / "detail_results.json").read_text(encoding="utf-8"))
    histogram = pd.read_csv(args.summaries / "detail_break_even.csv", dtype={"spf": str})
    draw_figure(run, detail, histogram, args.output)
