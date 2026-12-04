"""Draw the single-fuel stress tests and the profiles of retained, new and dropped hotspots."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HOTSPOT = "#C87516"

HOTSPOT_TEXT = "#88490C"

NEW_HOTSPOT = "#007D67"

INK = "#213640"

TRANSITIONS = {
    "retained": ("Retained", "o", HOTSPOT, HOTSPOT),
    "entering": ("Entering", "^", NEW_HOTSPOT, NEW_HOTSPOT),
    "exiting": ("Exiting", "o", "#9E601D", "white"),
    "below_both": ("Comparison", "D", "#72848B", "#72848B"),
}

PROFILE_MEASURES = [
    ("electric_heating", "Electric heating (%)", 100),
    ("flats", "Flats (%)", 100),
    ("built_after_1990", "Built after 1990 (%)", 100),
    ("low_efficiency", "EPC E–G (%)", 100),
    ("private_renting", "Private renting (%)", 100),
    ("income_p10", "Lower-end income (£k/yr)", .001),
    ("increment_gas_common", "Gas increment (£/yr)", 1),
    ("increment_electricity_common", "Electricity increment (£/yr)", 1),
]

def transition_data(data):
    cols = ["lsoa21cd", "ladcd", "assessable", "official_fuel_poverty_rate", "fpar90",
            "reference_hidden", "p90_gas_3x", "gas_3x_hidden", "p90_electricity_3x",
            "electricity_3x_hidden", "electric_heating_share", "flat_share", "core_properties", "income_p10"]
    primary = pd.read_parquet(data / "primary/neighbourhood-aggregates.parquet", columns=cols)
    areas = primary.loc[primary.assessable].copy()
    measures = ["official_fuel_poverty_rate", "fpar90", "p90_gas_3x", "p90_electricity_3x"]
    cuts = areas.groupby("ladcd")[measures].transform("quantile", q=.75)
    ratios = areas[measures] / cuts
    if not np.isfinite(ratios).all().all() or (ratios <= 0).any().any():
        raise ValueError("The within-authority ratios must be finite and positive.")
    below = areas.loc[ratios.official_fuel_poverty_rate < 1].copy()
    below["crisis_ratio"] = ratios.loc[below.index, "fpar90"]
    for state in ["gas_3x", "electricity_3x"]:
        stressed = below[state + "_hidden"].astype(bool)
        crisis = below["reference_hidden"].astype(bool)
        below[state + "_ratio"] = ratios.loc[below.index, "p90_" + state]
        below[state + "_membership"] = np.select(
            [crisis & stressed, ~crisis & stressed, crisis & ~stressed],
            ["retained", "entering", "exiting"], default="below_both")

    stats = pd.read_csv(data / "derived/electricity-transition-profiles.csv")
    return below, stats.set_index(["variable", "group"])

def stress_membership(ax, data, state, x_limits, y_limits):
    member = data[state + "_membership"]
    sizes = {"below_both": 1.9, "retained": 2.8, "exiting": 4.5, "entering": 5.0}
    for group in ["below_both", "retained", "exiting", "entering"]:
        rows = data.loc[member.eq(group)]
        _, marker, edge, fill = TRANSITIONS[group]
        hollow = group == "exiting"
        ax.scatter(rows["crisis_ratio"], rows[state + "_ratio"], s=sizes[group], marker=marker,
                   facecolors="none" if hollow else ("#A5B0B4" if group == "below_both" else fill),
                   edgecolors=edge if hollow else "none", linewidths=.43 if hollow else 0,
                   alpha=.44 if group == "below_both" else .74, rasterized=True, zorder=2)
    ax.set(xscale="log", yscale="log", xlim=x_limits, ylim=y_limits)
    ax.set_xticks([.25, .5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    ax.set_yticks([.25, 1, 4, 16], ["0.25", "1", "4", "16"])
    ax.minorticks_off()
    for line in [ax.axvline(1), ax.axhline(1)]:
        line.set(color="#586B74", linewidth=.66, linestyle=(0, (3, 2.5)), zorder=3)
    counts = member.value_counts()
    for group, x, y, colour, va, ha in [
            ("entering", .028, .97, NEW_HOTSPOT, "top", "left"),
            ("retained", .53, .97, HOTSPOT_TEXT, "top", "left"),
            ("exiting", .97, .045, "#85501C", "bottom", "right")]:
        ax.text(x, y, f"{TRANSITIONS[group][0]}\n{counts[group]:,}", transform=ax.transAxes,
                ha=ha, va=va, fontsize=7.25, fontweight="bold", linespacing=1.08, color=colour)

def transition_profiles(fig, spec, stats, spacing):
    grid = spec.subgridspec(2, 4, wspace=spacing, hspace=.70)
    upper = stats["high"].groupby(level="variable").max()
    share_axes = [key for key, _, scale in PROFILE_MEASURES if scale == 100]
    share_limit = 10 * np.ceil(100 * upper[share_axes].max() / 10)
    income_limit = 2 * np.ceil(.001 * upper["income_p10"] / 2)
    cost_limit = 200 * np.ceil(upper[["increment_gas_common", "increment_electricity_common"]].max() / 200)
    for index, (variable, title, scale) in enumerate(PROFILE_MEASURES):
        ax = fig.add_subplot(grid[index // 4, index % 4])
        for row, (group, (_, marker, edge, fill)) in enumerate(TRANSITIONS.items()):
            mean, low, high = scale * stats.loc[(variable, group), ["mean", "low", "high"]].to_numpy(float)
            ax.hlines(row, low, high, color=edge, lw=1.05, zorder=2)
            ax.vlines([low, high], row - .135, row + .135, color=edge, lw=.64, zorder=2)
            ax.plot(mean, row, marker=marker, markersize=3.6, markeredgewidth=.72,
                    markerfacecolor=fill, markeredgecolor=edge, ls="none", zorder=3)
        if scale == 100:
            limit = share_limit
        elif variable == "income_p10":
            limit = income_limit
        else:
            limit = cost_limit
        ticks = [0, limit / 2, limit]
        ax.set(xlim=(0, limit), ylim=(3.5, -.5))
        ax.set_xticks(ticks, [f"{v:,.0f}" for v in ticks])
        ax.set_yticks(range(4), [row[0] for row in TRANSITIONS.values()] if index % 4 == 0 else [])
        ax.set_title(title, fontsize=7.1, fontweight="bold", color=INK, pad=3)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#87989E")
        ax.tick_params(axis="x", labelsize=6.6, pad=2, length=2, width=.5)
        ax.tick_params(axis="y", labelsize=6.7, pad=3.2, length=0)
        ax.yaxis.grid(color="#E2E8EA", lw=.48)
        ax.set_axisbelow(True)

    handles, labels = [], []
    for group, (label, marker, edge, fill) in TRANSITIONS.items():
        handles.append(mpl.lines.Line2D([], [], marker=marker, markerfacecolor=fill, markeredgecolor=edge,
                                        markersize=4.6, markeredgewidth=.75, ls="none"))
        labels.append(f"{label} ({stats.loc[('electric_heating', group), 'n']:,.0f})")
    box = spec.get_position(fig)
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(box.x1, box.y1 + 21.5 / (72 * fig.get_figheight())),
               ncol=4, frameon=False, handlelength=.88, handletextpad=.35, columnspacing=.95,
               borderpad=0, borderaxespad=0, fontsize=7.0)

def figure_three(data, output):
    below, stats = transition_data(data)
    ink = INK
    with mpl.rc_context({"font.family": "Arial", "font.size": 7.4, "text.color": ink, "axes.labelcolor": ink,
                         "axes.edgecolor": "#51636C", "axes.labelsize": 7.4, "xtick.color": ink, "ytick.color": ink,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": .6, "axes.labelpad": 3.2,
                         "pdf.fonttype": 42, "pdf.compression": 6}):
        fig = plt.figure(figsize=(183 / 25.4, 150 / 25.4))
        width, height = fig.get_size_inches() * 72
        left, right, gutter = 43, 9, 28
        column = (width - left - right - 3 * gutter) / 4
        spacing = gutter / column
        grid = fig.add_gridspec(2, 4, left=left / width, right=1 - right / width, top=1 - 39 / height, bottom=20 / height,
                                height_ratios=[1.05, 1], wspace=spacing, hspace=.46)
        gas = fig.add_subplot(grid[0, :2])
        electricity = fig.add_subplot(grid[0, 2:], sharex=gas, sharey=gas)
        for ax in (gas, electricity):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=2.5, width=.62, pad=2.5)
        x_ratio = below["crisis_ratio"]
        y_ratios = below[["gas_3x_ratio", "electricity_3x_ratio"]]
        x_limits = (min(.20, .95 * x_ratio.min()), max(14, 1.05 * x_ratio.max()))
        y_limits = (min(.115, .95 * y_ratios.min().min()), max(36, 1.05 * y_ratios.max().max()))
        stress_membership(gas, below, "gas_3x", x_limits, y_limits)
        stress_membership(electricity, below, "electricity_3x", x_limits, y_limits)
        electricity.tick_params(labelleft=False)
        gas.set_ylabel("Stressed burden ÷ local cut-off")
        box = grid[0, :].get_position(fig)
        fig.text((box.x0 + box.x1) / 2, box.y0 - 19 / height, "Crisis exposure ÷ local cut-off", ha="center", va="center",
                 fontsize=7.4)
        for ax, title in ((gas, "Gas stress test (gas ×3)"), (electricity, "Electricity stress test (electricity ×3)")):
            ax.annotate(title, (.5, 1), xycoords="axes fraction", xytext=(5, 4.5), textcoords="offset points", va="bottom",
                        ha="center", fontsize=7.5, fontweight="bold", color=ink)
        profile_box = grid[1, :].get_position(fig)
        transition_profiles(fig, grid[1, :], stats, spacing)
        for b, letter, title, offset in ((box, "a", "Hidden hotspots under the two stress tests", 23),
                                         (profile_box, "b", "Profiles under the electricity stress test", 18.5)):
            fig.text(b.x0 - 31 / width, b.y1 + offset / height, letter, va="baseline", fontsize=11, fontweight="bold")
            fig.text(b.x0 - 17 / width, b.y1 + offset / height, title, va="baseline", fontsize=8.9, fontweight="bold")
        fig.savefig(output / "fig_v2_03_stress_tests.pdf", dpi=520,
                    metadata={"Title": "Stress tests of single-fuel crises and the hidden hotspots they bring in"})
        fig.savefig(output / "fig_v2_03_stress_tests.png", dpi=200)
        with mpl.rc_context({"svg.fonttype": "none"}):
            fig.savefig(output / "fig_v2_03_stress_tests.svg", dpi=520)
        plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    figure_three(args.release, args.output)
