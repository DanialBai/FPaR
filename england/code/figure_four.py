"""Draw Figure 4 on one Matplotlib canvas from the restated England analysis."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # Make the local layout helpers available under python -I.
    sys.path.insert(0, str(HERE))
from figure_one import CASE, GRID, INK, MUTED, STYLE, axes_at, heading, text_at


STEM = "fig_v2_04_mechanism"
TOP, BOTTOM = 57, 221
LEFT, RIGHT, COL_WIDTH = 38, 298, 210
GRADIENT_EDGES = [0, .02, .04, .06, .08, .10, .13, .16, .20, .25, .30, .40, .50, .60, 1.0001]
GROUP_KEYS = ["<5", "5-15", "15-30", "30-60", ">60"]
GROUP_LABELS = ["<5", "5–15", "15–30", "30–60", ">60"]

# The unit-rate threshold and the two electric-heating charts use these same
# price-state identities. Line pattern and marker both remain legible in grey.
SERIES = {
    "s0": ("Case 1: 2021", CASE[1], "-", "o", CASE[1]),
    "s3": ("Case 2: late 2022", CASE[2], (0, (5, 2)), "v", CASE[2]),
    "s7": ("Case 2: 2027 cap", CASE[2], (0, (1, 1.3)), "D", "white"),
    "gas3": ("Case 3: gas stress test", CASE[3], (0, (4, 2)), "s", CASE[3]),
    "elec3": ("Case 4: electricity stress test", CASE[4], "-", "*", CASE[4]),
    "gasback": ("Case 4: gas at 2021, electricity at 2027", CASE[4], (0, (1.2, 1.6)), "^", "white"),
}
MEDIANS = {
    "Retained": ("o", "#E4A12F", "#88501A"),
    "Entering": ("^", "#16836D", "#065D4F"),
    "Exiting": ("o", "white", "#B06B18"),
}


def state_style(key, linewidth=1.25, markersize=3.5):
    _, colour, pattern, marker, fill = SERIES[key]
    return dict(color=colour, ls=pattern, lw=linewidth, marker=marker, ms=markersize * (1.38 if marker == "*" else 1),
                mec=colour, mfc=fill, mew=.65)


def panel_legend(fig, handles, x, y, columns, fontsize=7, columnspacing=1.2):
    width, height = fig.get_size_inches() * 72
    return fig.legend(handles=handles, loc="center left", bbox_to_anchor=(x / width, 1 - y / height),
                      ncol=columns, frameon=False, borderpad=0, borderaxespad=0, labelspacing=.45,
                      handlelength=1.9, handletextpad=.5, columnspacing=columnspacing, fontsize=fontsize)


def open_axes(ax, grid=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.25, width=.55, pad=2.1)
    if grid:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.5)


def read_data(release):
    primary = pd.read_parquet(release / "primary/neighbourhood-aggregates.parquet",
                              columns=["lsoa21cd", "ladcd", "core_properties", "assessable", "electricity_share_s0",
                                       "p90_S0", "official_fuel_poverty_rate", "reference_hidden",
                                       "electricity_3x_hidden", "electric_heating_share"])
    extra = pd.read_parquet(release / "extension/neighbourhood-extension.parquet",
                            columns=["lsoa21cd", "burden_gas_s0", "burden_electricity_s0", "burden_fixed_s0"])
    areas = primary.merge(extra, on="lsoa21cd", validate="one_to_one")
    tariff = pd.read_csv(release / "extension/england-reference-tariff.csv").pivot(
        index="scenario_id", columns="fuel", values="unit_rate_p_per_kwh_inc_vat")
    return areas, tariff.loc["S7"] / tariff.loc["S0"]


def threshold_panel(fig, core, assessable, cap):
    heading(fig, 4, 10, "a", "Each price case draws its own threshold")
    keys = ("s7", "gas3", "elec3")
    thresholds = {"s7": (cap["gas"], cap["electricity"]), "gas3": (3, 1), "elec3": (1, 3)}
    legends = [Line2D([], [], **state_style(key), label="Case 2: 2027 unit rates" if key == "s7" else SERIES[key][0])
               for key in keys]
    for name, (marker, fill, edge) in MEDIANS.items():
        legends.append(Line2D([], [], ls="none", marker=marker, mfc=fill, mec=edge, mew=.8,
                              ms=4.9, label=f"{name} (median)"))
    panel_legend(fig, legends, LEFT, 35, 2, columnspacing=1.3)

    ax = axes_at(fig, LEFT, TOP, COL_WIDTH, BOTTOM - TOP)
    fixed = (core.burden_fixed_s0.fillna(0) / core.p90_S0).median()
    electricity = np.linspace(0, 1 - fixed, 300)
    grey = mpl.colors.LinearSegmentedColormap.from_list("neighbourhoods", ["#E6EBED", "#BCC7CC", "#63747B", "#414E54"])
    ax.hexbin(core.electricity_share_s0.clip(upper=.99), core.p90_S0, gridsize=58, yscale="log",
              mincnt=1, cmap=grey, norm=mpl.colors.LogNorm(vmin=1, vmax=2500),
              linewidths=0, zorder=0)
    ax.axhline(.10, color=MUTED, lw=.75, ls=":")
    ax.annotate("Case 1: 2021 prices", (.985, .10), xytext=(0, 2.4), textcoords="offset points",
                ha="right", va="bottom", fontsize=6.7, color=INK,
                bbox=dict(boxstyle="square,pad=.08", fc="white", ec="none", alpha=.9))
    for key, (gas_rate, elec_rate) in thresholds.items():
        factor = gas_rate * (1 - electricity - fixed) + elec_rate * electricity + fixed
        _, colour, pattern, _, _ = SERIES[key]
        ax.plot(electricity, .10 / factor, color=colour, ls=pattern, lw=1.35, zorder=2)

    base = .034
    for share, name in ((.10, "Gas-heated"), (.72, "Electrically heated")):
        for key, dx in (("gas3", -.022), ("elec3", .022), ("s7", 0)):
            gas_rate, elec_rate = thresholds[key]
            burden = base * (gas_rate * (1 - share - fixed) + elec_rate * share + fixed)
            style = state_style(key, markersize=4)
            if key != "s7":
                ax.vlines(share + dx, base, burden, colors=style["color"], lw=1, zorder=3)
            ax.plot(share + dx, burden, **style, zorder=4)
        ax.plot(share, base, ls="none", marker="o", mec=INK, mfc="white", ms=4.1, mew=.8, zorder=5)
        ax.text(share, .0164, name, va="center", ha="center", fontsize=6.7, color=MUTED)

    official_cutoff = assessable.groupby("ladcd").official_fuel_poverty_rate.transform("quantile", q=.75)
    below = assessable.loc[assessable.official_fuel_poverty_rate.lt(official_cutoff)]
    crisis = below.reference_hidden.fillna(False).astype(bool)
    stress = below.electricity_3x_hidden.fillna(False).astype(bool)
    for name, members in (("Retained", crisis & stress), ("Entering", ~crisis & stress), ("Exiting", crisis & ~stress)):
        marker, fill, edge = MEDIANS[name]
        xy = below.loc[members, ["electricity_share_s0", "p90_S0"]].median()
        ax.plot(*xy, ls="none", marker=marker, mfc=fill, mec=edge, mew=.9, ms=5.5, zorder=6)

    ax.set(xlim=(0, 1), ylim=(.014, max(1.04, 1.08 * core.p90_S0.max())),
           xlabel="Electricity share of required energy cost (%)", ylabel="Lower-end burden at 2021 prices")
    ax.set_xticks([0, .25, .50, .75, 1], ["0", "25", "50", "75", "100"])
    ax.set_yticks([.02, .05, .10, .20, .50, 1], ["2%", "5%", "10%", "20%", "50%", "100%"])
    ax.minorticks_off()
    open_axes(ax)


def burden_panel(fig, summary):
    heading(fig, 266, 10, "b", "Who reaches high burden in each case")
    text_at(fig, RIGHT, 36, "Local differences in 2021 burden", fontsize=7.9, fontweight="bold")
    upper_bottom = 114
    top = axes_at(fig, RIGHT, TOP, COL_WIDTH, upper_bottom - TOP)
    shares = [100 * summary["baseline_split_approx"][key] for key in ("income", "floor_area", "cost_per_m2")]
    bars = top.bar(range(3), shares, width=.51, color="#698C99", zorder=2)
    top.bar_label(bars, fmt="%.1f", padding=1.9, fontsize=7.2, fontweight="bold")
    top.set(xlim=(-.55, 2.55), ylim=(0, 72), yticks=[0, 20, 40, 60], ylabel="Share of local\ndifferences (%)")
    top.yaxis.set_label_coords(-.13, .5)
    top.set_xticks(range(3), ["Lower-end\nincome", "Home\nsize", "Cost per m²"], linespacing=1.04)
    open_axes(top, grid=True)
    top.tick_params(axis="x", length=0)

    text_at(fig, RIGHT, 144, "High burden by main heating fuel", fontsize=7.9, fontweight="bold")
    fuel_styles = (("mains_gas", "Gas-heated", "o", INK),
                   ("electricity", "Electrically heated", "D", CASE[4]))
    handles = [Line2D([], [], ls="none", marker=m, color=c, ms=4.3, label=label)
               for _, label, m, c in fuel_styles]
    panel_legend(fig, handles, RIGHT - 4, 156.5, 2, fontsize=7)
    lower_top = 169
    reach = axes_at(fig, RIGHT, lower_top, COL_WIDTH, BOTTOM - lower_top)
    for i, state in enumerate(("reach_S0", "reach_S7", "reach_gas_3x", "reach_electricity_3x")):
        vals = [100 * summary["by_fuel"][fuel][state] for fuel, _, _, _ in fuel_styles]
        xs = [i - .085, i + .085]
        reach.plot(xs, vals, color="#B6C5CB", lw=1.45, zorder=1)
        for x, v, (_, _, marker, col), side in zip(xs, vals, fuel_styles, (-1, 1)):
            reach.plot(x, v, marker=marker, color=col, ms=4.3, ls="none", zorder=3)
            reach.annotate(f"{v:.1f}", (x, v), xytext=(side * 4, 0), textcoords="offset points",
                           ha="right" if side < 0 else "left", va="center", fontsize=6.9)
    reach.set(xlim=(-.57, 3.57), ylim=(0, 105), yticks=[0, 50, 100], ylabel="Homes at\nhigh burden (%)")
    reach.yaxis.set_label_coords(-.13, .5)
    reach.set_xticks(range(4), ["Case 1\n2021", "Case 2\n2027 cap", "Case 3\ngas test", "Case 4\nelectricity test"],
                     fontsize=7, linespacing=1.7)
    open_axes(reach, grid=True)
    reach.tick_params(axis="x", length=0, pad=4.35)


def rank_gradient(areas, regimes):
    bands = pd.cut(areas.electric_heating_share, GRADIENT_EDGES, right=False, labels=False)
    count = areas.core_properties.groupby(bands).sum()
    mean_share = (areas.electric_heating_share * areas.core_properties).groupby(bands).sum() / count
    result = pd.DataFrame({"electric_heating": 100 * mean_share})
    for key in SERIES:
        state = regimes[key]
        burden = (state["gas"] * areas.burden_gas_s0 + state["electricity"] * areas.burden_electricity_s0
                  + areas.burden_fixed_s0.fillna(0))
        cutoff = burden.groupby(areas.ladcd).transform("quantile", q=.75)
        result[key] = 100 * burden.ge(cutoff).groupby(bands).mean()
    return result


def electric_heating_panel(fig, areas, results):
    heading(fig, 4, 255, "c", "Gas-led crises raise burdens in electrically heated neighbourhoods as their local ranks fall")
    handles = [Line2D([], [], **state_style(key), label=SERIES[key][0]) for key in SERIES]
    panel_legend(fig, handles, LEFT, 275, 3, columnspacing=2.6)
    rank_left, burden_left, context_left = LEFT, 249, 392
    plot_top, plot_bottom = 309, 407
    text_at(fig, rank_left, 299, "Neighbourhoods in most exposed quarter (%)", fontsize=7.45, fontweight="bold")
    text_at(fig, burden_left, 299, "Homes at high burden (%)", fontsize=7.45, fontweight="bold")
    text_at(fig, context_left, 299, "Lower-end income (£k/year)", fontsize=7.45, fontweight="bold")

    gradient = rank_gradient(areas, results["regimes"])
    rank = axes_at(fig, rank_left, plot_top, 177, plot_bottom - plot_top)
    rank.set_xscale("symlog", linthresh=10, linscale=.9)
    rank.set(xlim=(0, 100), ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    rank.set_xticks([0, 5, 10, 20, 50, 100], ["0", "5", "10", "20", "50", "100"])
    rank.minorticks_off()
    open_axes(rank, grid=True)
    rank.axhline(25, color=MUTED, ls=(0, (2.5, 2)), lw=.8, zorder=2)
    for key in SERIES:
        rank.plot(gradient.electric_heating, gradient[key], **state_style(key, markersize=2.75), zorder=3)

    groups = pd.DataFrame.from_dict(results["eh_groups"], orient="index").loc[GROUP_KEYS]
    xs = np.arange(len(groups))
    burden = axes_at(fig, burden_left, plot_top, 114, plot_bottom - plot_top)
    burden.set(xlim=(-.4, 4.4), ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    burden.set_xticks(xs, GROUP_LABELS, fontsize=6.5)
    open_axes(burden, grid=True)
    for key in ("s0", "s3", "s7"):
        burden.plot(xs, 100 * groups["homes_high_" + key], **state_style(key, markersize=3.45), zorder=3)

    text_at(fig, context_left, 357, "In official top quarter (%)", fontsize=7.45, fontweight="bold")
    for key, values, top, bottom, limit, digits in (
            ("income", groups.income_p10 / 1000, plot_top, 344, 17, 1),
            ("official", 100 * groups.official_top_quarter, 368, plot_bottom, 50, 0)):
        ax = axes_at(fig, context_left, top, 117, bottom - top)
        ax.set(xlim=(-.5, 4.5), ylim=(0, limit), yticks=[])
        ax.spines[["top", "right", "left"]].set_visible(False)
        if key == "official":
            ax.axhline(25, color=MUTED, ls=(0, (2.5, 2)), lw=.7, zorder=1)
            ax.set_xticks(xs, GROUP_LABELS, fontsize=6.5)
        else:
            ax.set_xticks([])
        ax.tick_params(length=0, pad=4.35)
        ax.bar(xs, values, width=.75, color="#ACC1CA", zorder=2)
        for x, value in zip(xs, values):
            ax.annotate(f"{value:.{digits}f}", (x, value), xytext=(0, -2), textcoords="offset points",
                        ha="center", va="top", fontsize=6.6, color=INK, zorder=3)
    text_at(fig, 266, 431, "Share of homes heated by electricity in the neighbourhood (%)",
            ha="center", fontsize=7.6)


def draw_figure(release, summaries, cases, output):
    areas, cap = read_data(release)
    core = areas.loc[areas.core_properties.gt(0)]
    assessable = areas.loc[areas.assessable.fillna(False).astype(bool)]
    summary = json.loads((summaries / "v1_results.json").read_text(encoding="utf-8"))
    results = json.loads((cases / "v4_results.json").read_text(encoding="utf-8"))
    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(183 / 25.4, 155 / 25.4))
        threshold_panel(fig, core, assessable, cap)
        burden_panel(fig, summary)
        electric_heating_panel(fig, assessable, results)
        title = "Baseline burden and fuel share set who is exposed in each price case"
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / (STEM + ".pdf"), metadata={"Title": title})
        fig.savefig(output / (STEM + ".svg"), metadata={"Title": title})
        fig.savefig(output / (STEM + ".png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=HERE.parent / "data")
    parser.add_argument("--summaries", type=Path, default=HERE.parent / "data/summaries")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    args = parser.parse_args()
    draw_figure(args.release, args.summaries, args.cases, args.output)
