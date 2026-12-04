"""Draw Supplementary Figure 7 from the three countries' housing-system tables."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from figure_one import GRID, INK, MUTED, STYLE, axes_at, text_at


STEM = "fig_v2_s_systems"
COST, MIX = "electricity_cost_share_median", "electric_heating_share"
ELECTRIC, GAS, DELTA = "electricity_x3", "gas_x3", "difference"


@dataclass(frozen=True)
class Series:
    key: str
    label: str
    colour: str
    marker: str
    cost_edges: tuple
    mix_edges: tuple | None


# Published grouping intervals in percent. The appliance sensitivity is shown against cost share.
SERIES = (
    Series("heating", "England, heating costs", INK, "o", (0, 13, 15, 17, 20, 100), (0, 6, 9, 12, 16, 22, 40)),
    Series("with_appliances", "England, with appliance load", "#768188", "o", (0, 47.5, 50, 100), None),
    Series("france", "France, certificate costs", "#A34C7B", "^", (0, 45, 52.5, 60, 67.5, 100), (0, 30, 40, 50, 60, 100)),
    Series("us", "United States, whole bill", "#126DA0", "s", (0, 55, 65, 75, 85, 92.5, 100), (0, 20, 35, 50, 65, 80, 100)),
)


def prepare_systems(england, france, us):
    tables = {"heating": (england.loc[england.basis.eq("heating")], "authority"),
              "with_appliances": (england.loc[england.basis.eq("with_appliances")], "authority"),
              "france": (france, "departement"), "us": (us, "county")}
    values = {}
    for key, (table, identifier) in tables.items():
        if table.empty or table[identifier].isna().any() or not table[identifier].is_unique:
            raise ValueError(f"Expected one row per housing system for {key}.")
        measures = table.set_index(identifier)[[COST, MIX, ELECTRIC, GAS]]
        if not np.isfinite(measures).all().all() or not (measures.ge(0) & measures.le(1)).all().all():
            raise ValueError(f"Cost, heating and turnover shares must be finite and between zero and one for {key}.")
        values[key] = 100 * measures.assign(difference=measures[ELECTRIC] - measures[GAS])
    if not values["heating"][MIX].sort_index().equals(values["with_appliances"][MIX].sort_index()):
        raise ValueError("The English cost bases must describe the same authorities and their observed heating mix.")
    return values


def group_statistics(table, x, y, edges):
    bins = pd.cut(table[x], edges, include_lowest=True)
    groups = table.groupby(bins, observed=True)
    stats = groups.agg(x=(x, "mean"), mean=(y, "mean"), q25=(y, lambda s: s.quantile(.25)),
                       q75=(y, lambda s: s.quantile(.75)), n=(y, "size"))
    return stats.loc[stats.n.ge(5)]


def draw_series(ax, letter, x, y, tables):
    for series in SERIES:
        edges = series.cost_edges if x == COST else series.mix_edges
        if edges is None:
            continue
        table = tables[series.key]
        hollow = series.key == "heating"
        # A pale base colour keeps overlapping observations light even in tightly packed bins.
        point_colour = .66 + .34 * np.asarray(mpl.colors.to_rgb(series.colour))
        ax.scatter(table[x], table[y], marker=series.marker, s=3.25,
                   facecolors="none" if hollow else point_colour, edgecolors=point_colour,
                   linewidths=.33 if hollow else .11, alpha=.52 if hollow else .48,
                   zorder=2, gid=f"{letter}-{series.key}-systems")

        stats = group_statistics(table, x, y, edges)
        ax.vlines(stats.x, stats.q25, stats.q75, color=series.colour, lw=.90, zorder=3,
                  gid=f"{letter}-{series.key}-iqr")
        dash = "--" if series.key == "with_appliances" else "-"
        ax.plot(stats.x, stats["mean"], ls=dash, lw=1.22, color=series.colour, marker=series.marker,
                ms=3.45 if hollow else 3.55, mfc="white" if hollow else series.colour,
                mec=series.colour, mew=.83 if hollow else .56, zorder=4, gid=f"{letter}-{series.key}-means")


def draw(england, france, us, pdf_path, png_path, svg_path=None):
    tables = prepare_systems(england, france, us)
    top = 5 * np.ceil((max(t[[GAS, ELECTRIC]].max().max() for t in tables.values()) + 1.7) / 5)
    radius = 10 * np.ceil((max(t[DELTA].abs().max() for t in tables.values()) + 5) / 10)
    style = {**STYLE, "font.size": 8.1, "axes.labelsize": 8.1, "xtick.labelsize": 7.25, "ytick.labelsize": 7.25,
             "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 3.2, "axes.axisbelow": True}
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(168 / 25.4, 116 / 25.4))
        width, height = fig.get_size_inches() * 72
        left, middle, right = 32, 179, 347
        small_width, upper, lower = 126, 39, 195
        plot_height = height - lower - 27
        panels = [
            ("a", "Electricity price ×3", left, upper, COST, ELECTRIC),
            ("b", "Gas price ×3", middle, upper, COST, GAS),
            ("c", "Difference in turnover", right, upper, COST, DELTA),
            ("d", "Electricity price ×3", left, lower, MIX, ELECTRIC),
            ("e", "Gas price ×3", middle, lower, MIX, GAS),
        ]
        for letter, title, x_left, y_top, x, y in panels:
            is_difference = y == DELTA
            w = width - right - 7 if is_difference else small_width
            h = lower - upper + plot_height if is_difference else plot_height
            ax = axes_at(fig, x_left, y_top, w, h)
            ax.set_gid(f"panel-{letter}")
            text_at(fig, x_left - 16, y_top - 11.5, letter, fontsize=10.7, weight="bold")
            text_at(fig, x_left - 4, y_top - 11.5, title, fontsize=8.65, weight="bold")
            ax.set(xlim=(-2.2, 102.2), xticks=[0, 25, 50, 75, 100])
            ax.tick_params(length=2.6, width=.58, pad=2.35)
            ax.grid(axis="y", color=GRID, linewidth=.5)
            if is_difference:
                ticks = np.arange(-20 * int(radius // 20), radius + .1, 20)
                ax.set_ylim(-radius, radius)
                ax.set_yticks(ticks, [f"{v:+g}".replace("-", "−") if v else "0" for v in ticks])
                ax.axvline(50, ymin=.075, ymax=.925, ls=(0, (1.4, 2.4)), lw=.63, color="#A6B7BE", zorder=1)
                ax.axhline(0, lw=.83, ls=(0, (3.5, 2.3)), color="#536B77", zorder=2.2)
                ax.set_ylabel("Electricity ×3 minus gas ×3 (percentage points)")
                ax.set_xlabel("Electricity share of cost (%)")
                for ypos, align, cue in [(.978, "top", "More under electricity ×3"), (.022, "bottom", "More under gas ×3")]:
                    ax.text(.035, ypos, cue, transform=ax.transAxes, va=align, fontsize=7.05, color=MUTED)
            else:
                ax.set(ylim=(-2, top), yticks=np.arange(0, top + .1, 20))
                if x_left == left:
                    ax.set_ylabel("Top quarter replaced (%)")
                else:
                    ax.tick_params(axis="y", labelleft=False)
            draw_series(ax, letter, x, y, tables)

        pair_centre = (left + middle + small_width) / 2
        text_at(fig, pair_centre, upper + plot_height + 20, "Median electricity share of neighbourhood cost (%)",
                ha="center", fontsize=8.1)
        text_at(fig, pair_centre, lower + plot_height + 20, "Homes with electric main heating (%)",
                ha="center", fontsize=8.1)
        handles = [Line2D([], [], color=s.colour, ls="--" if s.key == "with_appliances" else "-", lw=1.22,
                          marker=s.marker, mfc="white" if s.key == "heating" else s.colour,
                          mec=s.colour, mew=.8, ms=3.85, label=s.label) for s in SERIES]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1 - 3.8 / height),
                   frameon=False, ncol=4, fontsize=7.5, handlelength=1.25, handletextpad=.4,
                   columnspacing=1.25, borderpad=0, borderaxespad=0)
        for path in (pdf_path, png_path, svg_path):
            if path is None:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=300, metadata={"Title": "Turnover by electricity cost share and electric heating"})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, default=HERE.parent / "data/summaries")
    parser.add_argument("--france", type=Path, default=HERE.parent / "data/france/results")
    parser.add_argument("--us", type=Path, default=HERE.parent / "data/us/results")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    args = parser.parse_args()
    england_table = pd.read_csv(args.summaries / "england_systems.csv")
    france_table = pd.read_csv(args.france / "france_systems.csv", dtype={"departement": str})
    us_table = pd.read_csv(args.us / "us_counties.csv", dtype={"county": str})
    base = args.output / STEM
    draw(england_table, france_table, us_table, base.with_suffix(".pdf"), base.with_suffix(".png"), base.with_suffix(".svg"))
