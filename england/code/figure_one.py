"""Draw Figure 1 on one Matplotlib canvas from the restated England analysis.

Run 'python -I figure_one.py' in this package. The cases and price surface come
from cases_analysis.py and v4_analysis.py; v1_analysis.py supplies the system
tabulation. No existing artwork is an input.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STEM = "fig_v2_01_price_cases"
INK, MUTED, GRID = "#233742", "#506570", "#DCE5E8"
CASE = {1: "#65747D", 2: "#146B97", 3: "#B85B20", 4: "#087F69"}
# Shared vertical positions for panels a and b, in points from the top.
TOP_ROW_TITLE = 11
TOP_ROW_KEY = 29
TOP_ROW_PLOT_TOP = 44
TOP_ROW_PLOT_HEIGHT = 196
# Period colours follow the original heating-system bar charts.
PERIODS = {
    "S0": ("2021", "#77848B"),
    "S3": ("Late 2022, unmitigated", "#C15B26"),
    "S7": ("2027 cap", "#086C99"),
}
SYSTEMS = {
    "not_electric": "Gas-heated",
    "direct_or_other": "Direct electric",
    "storage": "Storage heaters",
    "heat_pump": "Heat pumps",
}
# Order cases as in the article. The two late-2022 tariffs cover the same dates.
ROWS = (
    ("s0", "2021 baseline"),
    ("s6d", "Oct–Dec 2026"),
    ("s4", "2022 guarantee"),
    ("s3", "2022 unmitigated cap"),
    ("s7", "Jan–Mar 2027 cap"),
    ("gas3", "Gas ×3 only"),
    ("gasback", "Electricity at 2027 rate"),
    ("elec3", "Electricity ×3 only"),
)
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#6C8089", "axes.linewidth": .55,
    "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white",
}


def axes_at(fig, x, top, width, height):
    """Lay out all axes in typographic points on the same physical page."""
    w, h = fig.get_size_inches() * 72
    return fig.add_axes([x / w, 1 - (top + height) / h, width / w, height / h])


def text_at(fig, x, top, text, **style):
    w, h = fig.get_size_inches() * 72
    return fig.text(x / w, 1 - top / h, text, va="center", **style)


def heading(fig, x, y, letter, title):
    text_at(fig, x, y, letter, fontsize=11, fontweight="bold")
    text_at(fig, x + 14, y, title, fontsize=9.6, fontweight="bold")


def case_badge(ax, x, y, number, *, offset_x=0):
    ax.annotate(str(number), (x, y), xytext=(offset_x, 0), textcoords="offset points",
                ha="center", va="center", fontsize=6.9, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="circle,pad=.18", fc="white", ec="#707070", lw=.65),
                annotation_clip=False)


# Annotation anchors for the states compared in panel b. The markers themselves
# use the unrounded tariff coordinates, irrespective of their label positions.
LABEL_POSITIONS = {
    "s0": (.80, .84, "left"),
    "s6d": (2.42, .86, "center"),
    "s4": (3.12, 2.05, "left"),
    "s3": (4.25, 2.75, "right"),
    "s7": (3.39, 1.73, "left"),
    "gas3": (3.26, 1.19, "left"),
    "gasback": (1.10, 1.96, "left"),
    "elec3": (1.12, 2.86, "left"),
}


def draw_price_plane(fig, cases, surface):
    heading(fig, 4, TOP_ROW_TITLE, "a", "Four price cases")
    ax = axes_at(fig, 28, TOP_ROW_PLOT_TOP, 237, TOP_ROW_PLOT_HEIGHT)
    gas = surface.index.to_numpy(dtype=float)
    electricity = surface.columns.to_numpy(dtype=float)
    high_burden = 100 * surface.to_numpy(dtype=float).T
    gx, ex = cases["gas_line"], cases["electricity_line"]
    g0, g1 = gas[[0, -1]]
    e0, e1 = electricity[[0, -1]]

    # The national response is tabulated at 2021 standing charges. The same
    # contour set supplies both the shading inside that grid and the colour key.
    levels = np.linspace(0, 100, 9)
    blues = mpl.colors.ListedColormap(
        ["#F3F8FC", "#E6F0F7", "#D6E7F2", "#C0DBEB",
         "#A4C9DF", "#88B6D2", "#6BA1C2", "#4E87AB"], name="burden")
    field = ax.contourf(gas, electricity, high_burden, levels=levels, cmap=blues,
                        norm=mpl.colors.BoundaryNorm(levels, blues.N), zorder=0)
    ax.add_patch(Rectangle((g0, e0), g1-g0, e1-e0, fill=False,
                           edgecolor="#C5D2D9", linewidth=.5, zorder=1))
    contours = ax.contour(gas, electricity, high_burden, levels=[25, 50, 75],
                          colors=["#7895A7", "#F8FCFE", "white"], linewidths=.8, zorder=1)
    label_y = 2.38
    slice_at_y = np.array([np.interp(label_y, electricity, col) for col in high_burden.T])
    positions = [(np.interp(level, slice_at_y, gas), label_y) for level in contours.levels]
    for label in ax.clabel(contours, fmt="%d%%", manual=positions, fontsize=6.7,
                           inline=True, inline_spacing=2, colors=INK):
        label.set_rotation(0)
    ax.plot([gx, gx], [e0, e1], color="#43545F", lw=.85, ls=(0, (3.5, 2.5)), zorder=2)
    ax.plot([g0, g1], [ex, ex], color="#43545F", lw=.85, ls=(0, (3.5, 2.5)), zorder=2)
    ax.set(xlim=(.57, 4.93), ylim=(.53, 3.47),
           xticks=[1, 2, gx, 3, 4], yticks=[1, ex, 2, 2.5, 3],
           xlabel="Gas unit price (2021 = 1)", ylabel="Electricity unit price (2021 = 1)")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax.tick_params(length=2.2, width=.55, pad=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.labelpad, ax.yaxis.labelpad = 2.5, 1.5

    compared = {key for key, _ in ROWS}
    for key, point in cases["dated_states"].items():
        named = key.lower() in compared
        ax.plot(point["gas"], point["electricity"], marker="o", ms=5.0 if named else 3.8,
                mfc=INK if named else "#70797E", mec="white", mew=.55, zorder=5)
    for point in cases["points"].values():
        if not point["dated"]:
            ax.plot(point["gas"], point["electricity"], marker="D", ms=5.1,
                    mfc="white", mec=INK, mew=.95, zorder=5)

    for key, name in ROWS:
        tx, ty, align = LABEL_POSITIONS[key]
        point = cases["points"][key]
        if key == "s6d":
            name += "\n(in force)"
        ax.annotate(name, (point["gas"], point["electricity"]), xytext=(tx, ty),
                    ha=align, va="center", fontsize=6.9, linespacing=1.02,
                    fontweight="bold" if key in ("s6d", "s7", "gas3", "elec3") else "normal",
                    color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.88),
                    arrowprops=dict(arrowstyle="-", color="#54616A", lw=.55,
                                    shrinkA=1.2, shrinkB=2.8))

    for n, x, y, name in ((4, 1.03, 3.22, "High electricity only"), (2, 2.89, 3.22, "Both high"),
                          (1, 1.03, .61, "Both low (ordinary years)"), (3, 2.89, .61, "High gas only")):
        case_badge(ax, x, y, n)
        ax.annotate(name, (x, y), xytext=(7.4, 0), textcoords="offset points", va="center",
                    fontsize=7, fontweight="bold", color=INK)

    w, h = fig.get_size_inches() * 72
    handles = [Line2D([], [], ls="", marker="o", ms=4.5, mfc=INK, mec=INK),
               Line2D([], [], ls="", marker="D", ms=4.5, mfc="white", mec=INK)]
    fig.legend(handles, ["Dated tariff", "Stylised state"], loc="center left",
               bbox_to_anchor=(27 / w, 1 - TOP_ROW_KEY / h), ncol=2, frameon=False, borderaxespad=0,
               borderpad=0, columnspacing=1.15, handlelength=1.05, handletextpad=.4, fontsize=7)
    text_at(fig, 147, 18.5, "Homes at high burden (%)", fontsize=7.25)
    key_ax = axes_at(fig, 147, 25, 106, 4.5)
    colour_key = fig.colorbar(field, cax=key_ax, orientation="horizontal",
                              ticks=[0, 25, 50, 75, 100])
    colour_key.solids.set_rasterized(False)
    colour_key.outline.set_edgecolor("#A8B9C4")
    colour_key.outline.set_linewidth(.45)
    key_ax.tick_params(axis="x", length=1.8, width=.45, pad=1.3, labelsize=6.6)


def metric_axis(fig, x, width, limit, ticks):
    ax = axes_at(fig, x, TOP_ROW_PLOT_TOP, width, TOP_ROW_PLOT_HEIGHT)
    ax.set(xlim=(0, limit), ylim=(TOP_ROW_PLOT_HEIGHT, 0), xticks=ticks, yticks=[])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=2.2, width=.55, pad=2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=.48, color=GRID)
    return ax


def draw_outcomes(fig, cases):
    heading(fig, 271, TOP_ROW_TITLE, "b", "Household burden and neighbourhood turnover")
    left, right, value_right = 358, 442, 514
    bar_width, interval_width = 61, 54
    text_at(fig, left, TOP_ROW_KEY, "Homes at\nhigh burden (%)", fontsize=7.55, linespacing=1.07)
    text_at(fig, value_right, TOP_ROW_KEY, "Most exposed quarter\nreplaced since 2021 (%)",
            ha="right", multialignment="left", fontsize=7.55, linespacing=1.07)
    ax = metric_axis(fig, left, bar_width, 100, [0, 50, 100])
    turn = metric_axis(fig, right, interval_width, 35, [0, 10, 20, 30])

    case_numbers = np.array([cases["points"][key]["case"] for key, _ in ROWS])
    group_ends = np.flatnonzero(np.diff(case_numbers))
    row_slots = np.arange(len(ROWS), dtype=float)
    for end in group_ends:
        row_slots[end + 1:] += .4
    row_inset = 12
    positions = row_inset + (TOP_ROW_PLOT_HEIGHT - 2 * row_inset) * row_slots / row_slots[-1]
    for number in np.unique(case_numbers):
        group_centre = positions[case_numbers == number].mean()
        case_badge(ax, 0, group_centre, number, offset_x=276 - left)
    for y, (key, label) in zip(positions, ROWS):
        row = cases["points"][key]
        colour = CASE[row["case"]]
        reach = 100 * row["homes_high"]
        stats = row["replaced_since_2021"]
        lo, avg, hi = (100 * stats[stat] for stat in ("q25", "mean", "q75"))
        emphasis = "bold" if key == "s7" else "normal"
        text_at(fig, 285, TOP_ROW_PLOT_TOP + y, label, fontsize=7.1, fontweight=emphasis)
        ax.barh(y, reach, height=5.8, color=colour, ec="none", zorder=2)
        ax.annotate(f"{reach:.1f}", (reach, y), xytext=(2.4, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=6.8, fontweight=emphasis, clip_on=False)
        turn.plot([lo, hi], [y, y], color=colour, lw=1.15, solid_capstyle="round", zorder=2)
        turn.plot(avg, y, marker="o" if row["dated"] else "D", ms=4,
                  mfc=colour if row["dated"] else "white", mec=colour, mew=.9,
                  clip_on=False, zorder=3)
        text_at(fig, value_right, TOP_ROW_PLOT_TOP + y, f"{avg:.1f}", ha="right", fontsize=6.8,
                fontweight=emphasis)
    # The separated groups align each case with its badge even in greyscale.
    for end in group_ends:
        y = (positions[end] + positions[end + 1]) / 2
        for metric in (ax, turn):
            metric.axhline(y, color=GRID, lw=.45, zorder=0)


def draw_systems(fig, systems):
    heading(fig, 4, 273, "c", "High burden by heating system")
    w, h = fig.get_size_inches() * 72
    patches = [Patch(facecolor=colour) for _, colour in PERIODS.values()]
    fig.legend(patches, [name for name, _ in PERIODS.values()], loc="center right",
               bbox_to_anchor=(510 / w, 1 - 273 / h), frameon=False, ncol=3,
               borderaxespad=0, borderpad=0, handlelength=1.05, handleheight=.8,
               handletextpad=.45, columnspacing=1.35, fontsize=7.25)

    system_ids = list(SYSTEMS)
    centres = np.arange(len(system_ids))
    categories = [f"{SYSTEMS[s]}\n{systems.at[s, 'properties'] / 1e6:.1f} million"
                  for s in system_ids]
    charts = (
        ("reach", 31, 212, 100, [0, 25, 50, 75, 100], "Homes at high burden for a lower-income household (%)"),
        ("probability", 293, 214, 60, [0, 15, 30, 45, 60], "Mean probability of high burden across local incomes (%)"),
    )
    for metric, start, width, limit, ticks, title in charts:
        text_at(fig, start, 291, title, fontsize=7.55)
        ax = axes_at(fig, start, 303, width, 89)
        ax.set(xlim=(-.52, len(centres)-.48), ylim=(0, limit), yticks=ticks)
        ax.set_xticks(centres, categories, fontsize=7.0, linespacing=1.16)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.55)
        for offset, (state, (_, colour)) in zip((-.248, 0, .248), PERIODS.items()):
            values = 100 * systems.loc[system_ids, f"{metric}_{state}"].to_numpy()
            bars = ax.bar(centres + offset, values, width=.222, color=colour, linewidth=0)
            ax.bar_label(bars, labels=[f"{value:.0f}" for value in values],
                         padding=1.7, fontsize=6.8, color=INK)


def draw_figure(cases_dir, summaries_dir, output_dir):
    cases = json.loads((cases_dir / "cases_results.json").read_text(encoding="utf-8"))
    surface = pd.read_csv(cases_dir / "price_surface_england.csv", index_col=0)
    systems = pd.read_csv(summaries_dir / "by_electric_system.csv", index_col="row")
    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(183 / 25.4, 147.2 / 25.4))
        draw_price_plane(fig, cases, surface)
        draw_outcomes(fig, cases)
        draw_systems(fig, systems)
        output_dir.mkdir(parents=True, exist_ok=True)
        title = "Four price cases, household heating burdens and neighbourhood turnover"
        fig.savefig(output_dir / (STEM + ".pdf"), metadata={"Title": title})
        fig.savefig(output_dir / (STEM + ".svg"), metadata={"Title": title})
        fig.savefig(output_dir / (STEM + ".png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--summaries", type=Path, default=HERE.parent / "data/summaries")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    args = parser.parse_args()
    draw_figure(args.cases, args.summaries, args.output)
