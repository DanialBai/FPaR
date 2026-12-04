"""Draw Supplementary Figure 5 from the restated England neighbourhoods and housing tabulations."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cbook import boxplot_stats
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STEM = "fig_v2_s_exposure_distributions"
INK, MUTED, GRID = "#233742", "#526873", "#E0E7EA"
EXPOSURE, PALE = "#396D7D", "#CFE1E5"
BASELINE, CRISIS = "#526C79", "#B45322"
REGION_LABELS = {
    "East of England": "East of\nEngland", "South East": "South\nEast",
    "London": "London", "East Midlands": "East\nMidlands", "South West": "South\nWest",
    "North East": "North\nEast", "Yorkshire and The Humber": "Yorkshire and\nthe Humber",
    "West Midlands": "West\nMidlands", "North West": "North\nWest",
}
GROUPS = [
    ("property_type", "Dwelling type", [("house", "House"), ("bungalow", "Bungalow"),
                                      ("flat", "Flat"), ("maisonette", "Maisonette")]),
    ("epc_band", "EPC band", [(band, band) for band in "BCDEFG"]),
    ("tenure_proxy", "Tenure proxy", [("owner_occupied", "Owner-occupied"), ("private_rented", "Private rent"),
                                      ("social_rented", "Social rent")]),
    ("electric_system", "Main heating", [("not_electric", "Mains gas"), ("storage", "Electric storage"),
                                         ("direct_or_other", "Direct or other electric"), ("heat_pump", "Heat pump")]),
]


def exposure_data(release):
    areas = pd.read_parquet(release / "primary/neighbourhood-aggregates.parquet",
                            columns=["lsoa21cd", "assessable", "fpar90"])
    geography = pd.read_csv(release / "derived/official-rule-neighbourhoods.csv", usecols=["lsoa21cd", "region"])
    areas = areas.loc[areas.assessable].merge(geography, on="lsoa21cd", how="left", validate="one_to_one")
    if (areas.region.isna().any() or set(areas.region) != set(REGION_LABELS)
            or not np.isfinite(areas.fpar90).all() or areas.fpar90.lt(0).any()):
        raise ValueError("Each assessable neighbourhood must have a region and a finite, non-negative FPaR.")

    source = pd.read_csv(release / "extension/regional-tabulations.csv", usecols=["table", "row", "column", "value"])
    counts = ["properties", "fpar90_sum", "above10_S0", "above10_S3"]
    selected = source["table"].isin(["category__" + key for key, _, _ in GROUPS]) & source.column.isin(counts)
    totals = source.loc[selected].groupby(["table", "row", "column"]).value.sum().unstack()
    shown = [("category__" + key, code) for key, _, rows in GROUPS for code, _ in rows]
    totals = totals.loc[shown, counts]
    if (not np.isfinite(totals).all().all() or totals.properties.le(0).any()
            or totals.lt(0).any().any() or totals[["above10_S0", "above10_S3"]].gt(totals.properties, axis=0).any().any()):
        raise ValueError("Invalid property denominator, FPaR sum or high-burden count.")
    percentages = totals[["fpar90_sum", "above10_S0", "above10_S3"]].div(totals.properties, axis=0) * 100
    return areas, percentages


def region_boxes(ax, areas):
    ranked = areas.groupby("region").fpar90.median().sort_values().index
    values = [100 * areas.loc[areas.region.eq(region), "fpar90"] for region in ranked]
    stats = boxplot_stats(values, whis=1.5)
    artists = ax.bxp(stats, positions=np.arange(len(ranked)), widths=.41, patch_artist=True, showfliers=False,
                     boxprops={"facecolor": PALE, "edgecolor": EXPOSURE, "linewidth": .8},
                     medianprops={"color": INK, "linewidth": 1.35},
                     whiskerprops={"color": EXPOSURE, "linewidth": .75},
                     capprops={"color": EXPOSURE, "linewidth": .75}, manage_ticks=False)
    for position, (region, summary) in enumerate(zip(ranked, stats)):
        region_id = region.lower().replace(" ", "-")
        artists["boxes"][position].set_gid("region-box-" + region_id)
        artists["medians"][position].set_gid("region-median-" + region_id)
        ax.annotate(f"{summary['med']:.1f}", (position + .205, summary["med"]), xytext=(2.8, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=7.1, color=INK)
    top = max(s["whishi"] for s in stats) + 1.5
    ax.set(xlim=(-.5, len(ranked) - .32), ylim=(0, top), ylabel="Mean FPaR (%)")
    ax.set_xticks(np.arange(len(ranked)), [REGION_LABELS[r] for r in ranked], linespacing=1.32)
    ax.set_yticks(np.arange(0, top, 5))
    ax.tick_params(axis="x", length=0, pad=4)
    ax.grid(axis="y", color=GRID, linewidth=.5)


def housing_rows(fig, mean_ax, share_ax, percentages, width):
    label_transform = blended_transform_factory(fig.transFigure, mean_ax.transData)
    row = 0
    for dimension, heading, members in GROUPS:
        fig.text(6 / width, row, heading, transform=label_transform, va="center",
                 fontsize=8, fontweight="bold", color=INK)
        for ax in (mean_ax, share_ax):
            ax.axhline(row, color="#CCD8DC", lw=.52, zorder=1)
        for code, label in members:
            row += 1
            mean, s0, s3 = percentages.loc[("category__" + dimension, code)]
            fig.text(12 / width, row, label, transform=label_transform, va="center", fontsize=7.9)
            mean_ax.plot([0, mean], [row, row], color="#A9C5CD", lw=1.05, solid_capstyle="butt", zorder=2)
            mean_ax.plot(mean, row, "o", color=EXPOSURE, ms=4.1, zorder=3, gid=f"mean-{dimension}-{code}")
            mean_ax.annotate(f"{mean:.1f}", (mean, row), xytext=(4.2, 0), textcoords="offset points",
                             va="center", fontsize=7.2)
            # Separate markers only when the two percentages would print on top of one another.
            near = abs(s3 - s0) < 3
            offset = .16 if near else 0
            y0, y3 = row + offset, row - offset
            share_ax.plot([s0, s3], [y0, y3], color="#A9B8BE", lw=.75, zorder=2)
            share_ax.plot(s0, y0, "o", ms=4.9, mfc="white", mec=BASELINE, mew=.95, zorder=3,
                          gid=f"s0-{dimension}-{code}")
            share_ax.plot(s3, y3, "D", ms=3.85, mfc=CRISIS, mec=CRISIS, mew=.65, zorder=4,
                          gid=f"s3-{dimension}-{code}")
            if near:
                at_right = max(s0, s3) > 50
                edge = min(s0, s3) if at_right else max(s0, s3)
                share_ax.annotate(f"{round(s0, 1):g}% to {round(s3, 1):g}%", (edge, row),
                                  xytext=(-6 if at_right else 6, 0), textcoords="offset points",
                                  va="center", ha="right" if at_right else "left", color=MUTED, fontsize=7.1)
        row += 1.28
    upper = 10 * np.ceil(percentages.fpar90_sum.max() / 10)
    mean_ax.set(xlim=(0, upper + 7), xlabel="Mean FPaR (%)", xticks=np.arange(0, upper + 1, 20))
    share_ax.set(xlim=(-2.3, 102.3), xlabel="Share of homes (%)", xticks=[0, 25, 50, 75, 100])
    for ax in (mean_ax, share_ax):
        ax.set_ylim(row - .78, -.54)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", linewidth=.5, color=GRID)


def draw(release, output):
    areas, percentages = exposure_data(release)
    style = {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 8.3,
        "axes.edgecolor": "#82939B", "axes.linewidth": .6, "axes.labelpad": 3.1,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.6, "ytick.labelsize": 7.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": .6, "ytick.major.width": .6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "figure.facecolor": "white", "pdf.fonttype": 42, "svg.fonttype": "none",
    }
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(165 / 25.4, 146 / 25.4))
        width, height = fig.get_size_inches() * 72
        # Positions in print points, measured from the upper left of a single canvas.
        def axes(left, top, right, bottom):
            return fig.add_axes([left / width, 1 - bottom / height, (right - left) / width, (bottom - top) / height])

        regional = axes(37, 22, width - 7, 102)
        mean_ax = axes(97, 164, 247, height - 28)
        share_ax = axes(277, 164, width - 10, height - 28)
        regional.set_gid("regional-exposure")
        mean_ax.set_gid("property-exposure")
        share_ax.set_gid("high-burden-share")
        for x, top, tag, title in [(5, 3, "a", "Neighbourhood crisis exposure by region"),
                                   (5, 135, "b", "Crisis exposure by housing group"),
                                   (270, 135, "c", "Homes at high burden")]:
            fig.text(x / width, 1 - top / height, tag, va="top", fontsize=11, fontweight="bold")
            fig.text((x + 14) / width, 1 - (top + .9) / height, title, va="top", fontsize=9.3, fontweight="bold")
        region_boxes(regional, areas)
        housing_rows(fig, mean_ax, share_ax, percentages, width)

        handles = [Line2D([], [], ls="none", marker="o", ms=5.1, mfc="white", mec=BASELINE, mew=.95),
                   Line2D([], [], ls="none", marker="D", ms=4, mfc=CRISIS, mec=CRISIS, mew=.65)]
        fig.legend(handles, ["2021 prices", "Unmitigated late-2022 cap"], loc="upper left",
                   bbox_to_anchor=(275 / width, 1 - 150 / height), ncol=2, frameon=False, fontsize=7.55,
                   borderpad=0, borderaxespad=0, handlelength=1, handletextpad=.4, columnspacing=1.15)
        output.mkdir(parents=True, exist_ok=True)
        for suffix in ("pdf", "svg"):
            fig.savefig(output / f"{STEM}.{suffix}", metadata={"Title": "Crisis exposure by region and housing characteristics"})
        fig.savefig(output / f"{STEM}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=HERE.parent / "data")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    args = parser.parse_args()
    draw(args.release, args.output)
