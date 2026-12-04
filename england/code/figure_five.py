"""Draw Figure 5 from the three countries' system tables and the Figure 1 price cases."""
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
sys.path.insert(0, str(HERE))
from figure_one import GRID, INK, MUTED, STYLE, axes_at, heading, text_at


STEM = "fig_v2_05_transfer"
# Country, colour, symbol and number of equal-count groups in the rule panel.
COUNTRIES = (
    ("England", INK, "o", 8),
    ("France", "#A34C7B", "^", 5),
    ("United States", "#126DA0", "s", 6),
)
GAS_HEAT, ELEC_HEAT = "#344C59", "#087D68"
CASE_COLOUR = "#607883"
RATIO_TICKS = [.25, .5, 1, 2, 4]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(fig, handles, x, top, spacing=1.2):
    width, height = fig.get_size_inches() * 72
    return fig.legend(handles=handles, loc="center left", bbox_to_anchor=(x / width, 1 - top / height),
                      frameon=False, ncol=len(handles), fontsize=6.8, borderpad=0, borderaxespad=0,
                      handlelength=1.45, handletextpad=.45, columnspacing=spacing)


def open_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, width=.55, pad=2.6)
    ax.set_axisbelow(True)


def rule_panel(fig, systems):
    heading(fig, 4, 10, "a", "The rule in three countries")
    handles = [Line2D([], [], color=colour, lw=.95, marker=marker, ms=3.4, mew=.7,
                      mfc="white" if country == "England" else colour, label=country)
               for country, colour, marker, _ in COUNTRIES]
    key(fig, handles, 12, 25, spacing=1.05)
    stresses = (("electricity_x3", "Electricity stress test"), ("gas_x3", "Gas stress test"))
    # Allow every system to be seen on the same scale in both tests.
    cols = [col for stress, _ in stresses for col in ("rule_" + stress, stress)]
    largest = max(table[cols].max().max() for table in systems.values()) * 100
    limit = 5 * np.ceil((largest + .6) / 5)
    for (stress, label), top in zip(stresses, (43, 134)):
        ax = axes_at(fig, 37, top, 131, 75)
        ax.set(xlim=(0, limit), ylim=(0, limit), xticks=np.arange(0, limit + 1, 20),
               yticks=np.arange(0, limit + 1, 20))
        open_axes(ax)
        ax.plot([0, limit], [0, limit], color="#89979E", lw=.7, ls=(0, (3, 2)), zorder=1)
        for country, colour, marker, groups in COUNTRIES:
            table = systems[country]
            values = 100 * table[["rule_" + stress, stress]].dropna()
            predicted, reranked = values.iloc[:, 0], values.iloc[:, 1]
            ax.scatter(predicted, reranked, s=2.2, color=colour, alpha=.19, linewidths=0, zorder=2)
            means = values.groupby(pd.qcut(predicted, groups, duplicates="drop"), observed=True).mean()
            ax.plot(means.iloc[:, 0], means.iloc[:, 1], color=colour, lw=.95, marker=marker,
                    ms=3.35, mfc="white" if country == "England" else colour, mec=colour, mew=.7, zorder=3)
        text_at(fig, 37, top - 6, label, fontsize=7.35, fontweight="bold")
        if stress == "gas_x3":
            ax.set_xlabel("Predicted turnover (%)", labelpad=3)
        else:
            ax.tick_params(axis="x", labelbottom=False)
    text_at(fig, 8, 126, "Turnover from reranking neighbourhoods (%)", rotation=90,
            ha="center", fontsize=7.45)


def english_case_ranges(cases, surface):
    gas = surface.index.to_numpy(dtype=float)
    electricity = surface.columns.to_numpy(dtype=float)
    g0, g1, e0, e1 = gas.min(), gas.max(), electricity.min(), electricity.max()
    gx, ex = cases["gas_line"], cases["electricity_line"]
    # Each ratio is electricity / gas. Its extrema lie at opposite corners of
    # the corresponding rectangle in Figure 1a, so the four intervals can overlap.
    return (
        ("1  Both low", e0 / gx, ex / g0, ("s0", "s6d")),
        ("2  Both high", ex / g1, e1 / gx, ("s7", "s3")),
        ("3  High gas, low electricity", e0 / g1, ex / gx, ("gas3",)),
        ("4  Low gas, high electricity", ex / gx, e1 / g0, ("gasback", "elec3")),
    )


def dated_moves(england, france, usa):
    eng, fra, us = england["turnover_2021"], france["own_price_states"], usa["own_price_moves"]
    return {
        "England": [(eng[k]["rho"], eng[k]["mean"]) for k in ("2022_unmitigated_S3", "2027_cap_S7")],
        "France": [(fra[k]["rho"], fra[k]["mean_replaced"]) for k in ("oct_dec_2022", "november_2026")],
        "United States": [(us["rho_" + k]["mean"], us["replaced_" + k]["mean"]) for k in ("2022", "latest12")],
    }


def price_panel(fig, curves, moves, cases, ranges):
    heading(fig, 180, 10, "b", "Turnover and relative fuel prices")
    appliance_colour = "#728088"
    handles = [
        Line2D([], [], color=appliance_colour, lw=.95, ls=(0, (3.5, 2)), label="England with appliance load"),
        Line2D([], [], color=INK, marker="o", mfc="white", ms=3.8, lw=0, mew=.8, label="2022 prices"),
        Line2D([], [], color=INK, marker="o", ms=3.8, lw=0, label="Latest prices"),
    ]
    key(fig, handles, 194, 25)
    left, width = 269, 237
    ax = axes_at(fig, left, 39, width, 103)
    rows = axes_at(fig, left, 159, width, 44)
    rows.sharex(ax)
    ax.set_xscale("log", base=2)
    xmin = min(min(r[1] for r in ranges), min(c.rho.min() for c in curves.values()))
    xmax = max(max(r[2] for r in ranges), max(c.rho.max() for c in curves.values()))
    ax.set_xlim(xmin / 1.035, xmax * 1.015)
    ax.set(ylim=(0, 45), yticks=[0, 10, 20, 30, 40])
    open_axes(ax)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.yaxis.grid(color=GRID, linewidth=.45)
    ax.set_ylabel("Turnover since 2021 (%)", labelpad=3)
    for country, colour, _, _ in COUNTRIES:
        c = curves[country]
        ax.fill_between(c.rho, 100 * c.q25, 100 * c.q75, color=colour, alpha=.105, lw=0, zorder=1)
        ax.plot(c.rho, 100 * c["mean"], color=colour, lw=1.25, zorder=3)
    c = curves["England"]
    ax.plot(c.rho, 100 * c.with_appliances_mean, color=appliance_colour, ls=(0, (3.5, 2)), lw=.95, zorder=3)
    ax.axvline(1, color="#92A1A7", lw=.7, ls=(0, (2.5, 2)), zorder=2)
    ax.text(.045, .97, "Gas-led", transform=ax.transAxes, ha="left", va="top", fontsize=6.7, color=MUTED)
    ax.text(.985, .97, "Electricity-led", transform=ax.transAxes, ha="right", va="top", fontsize=6.7, color=MUTED)
    # The same filled symbols identify the latest observations in the plot and in the margin.
    latest_list = axes_at(fig, 180, 40, 59, 96)
    latest_list.set(xlim=(0, 59), ylim=(96, 0))
    latest_list.set_axis_off()
    latest_list.text(0, 2, "Latest turnover", va="center", fontsize=7.05, fontweight="bold")
    dates = {"England": "2027 cap", "France": "Nov 2026", "United States": "2025–26"}
    for k, (country, colour, marker, _) in enumerate(COUNTRIES):
        early, latest = moves[country]
        ax.plot(early[0], 100 * early[1], ls="none", marker=marker, ms=4.4,
                mfc="white", mec=colour, mew=.9, zorder=5)
        ax.plot(latest[0], 100 * latest[1], ls="none", marker=marker, ms=4.9,
                mfc=colour, mec="white", mew=.5, zorder=6)
        y = 17 + 29 * k
        latest_list.plot(2.4, y, marker=marker, color=colour, ms=3.9, ls="none")
        latest_list.text(8.1, y, country, va="center", fontsize=6.9, fontweight="bold", color=colour)
        latest_list.text(8.1, y + 9, dates[country], va="center", fontsize=6.6, color=MUTED)
        latest_list.text(59, y + 9, f"{100 * latest[1]:.0f}%", va="center", ha="right",
                         fontsize=6.9, color=colour)

    text_at(fig, 180, 151, "English price cases", fontsize=7.05, fontweight="bold")
    key(fig, [Line2D([], [], marker="o", color=CASE_COLOUR, ms=3.65, lw=0, label="Dated tariff"),
              Line2D([], [], marker="D", color=CASE_COLOUR, mfc="white", mew=.85, ms=3.65,
                     lw=0, label="Stylised price")], left, 151, spacing=1.6)
    rows.set_ylim(3.5, -.5)
    rows.set_yticks([])
    rows.set_xticks(RATIO_TICKS, ["¼", "½", "1", "2", "4"])
    rows.minorticks_off()
    rows.spines[["left", "top", "right"]].set_visible(False)
    rows.tick_params(axis="x", length=2.5, width=.55, pad=3)
    rows.grid(axis="x", color=GRID, lw=.45)
    rows.axvline(1, lw=.7, color="#92A1A7", ls=(0, (2.5, 2)), zorder=1)
    for i, (label, lo, hi, states) in enumerate(ranges):
        text_at(fig, 180, 159 + (i + .5) * 11, label, fontsize=6.75)
        rows.plot([lo, hi], [i, i], color=CASE_COLOUR, lw=1.25, solid_capstyle="butt", zorder=2)
        rows.plot([lo, hi], [i, i], color=CASE_COLOUR, marker="|", ls="none", ms=3.6, mew=.7, zorder=2)
        for name in states:
            state = cases["points"][name]
            dated = state["dated"]
            rows.plot(state["relative_price_move"], i, ls="none", marker="o" if dated else "D",
                      mfc=CASE_COLOUR if dated else "white", mec=CASE_COLOUR, ms=4.2, mew=.8, zorder=3)
    rows.set_xlabel("Electricity price multiple ÷ gas price multiple, since 2021", labelpad=3)


def burden_by_fuel(england, france, usa):
    e = england["by_fuel"]
    f = france["homes_at_high_burden"]
    u = usa["below_30pct_ami"]["households_at_high_burden_by_fuel"]
    return {
        "England": [(e["mains_gas"][s], e["electricity"][s]) for s in ("reach_gas_3x", "reach_electricity_3x")],
        "France": [(f["gas"][s], f["electric"][s]) for s in ("gas_x3", "electricity_x3")],
        "United States": [(u["gas"][s], u["electric"][s]) for s in ("gas_x3", "electricity_x3")],
    }


def reach_panel(fig, burden):
    heading(fig, 4, 242, "c", "Share at high burden by heating fuel (%)")
    key(fig, [Line2D([], [], marker="o", color=GAS_HEAT, ms=3.8, lw=0, label="Gas-heated"),
              Line2D([], [], marker="D", color=ELEC_HEAT, mfc="none", ms=5.5, mew=1,
                     lw=0, label="Electrically heated")], 344, 242)
    top, height, width = 262, 43, 130
    for i, label in enumerate(("Gas stress test", "Electricity stress test")):
        text_at(fig, 3.5, top + (i + .5) * height / 2, label, fontsize=6.8)
    for (country, _, _, _), left in zip(COUNTRIES, (71, 223, 375)):
        text_at(fig, left + width / 2, 256, country, fontsize=7.85, fontweight="bold", ha="center")
        ax = axes_at(fig, left, top, width, height)
        ax.set(xlim=(0, 100), ylim=(1.5, -.5), yticks=[], xticks=[0, 50, 100])
        open_axes(ax)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.5)
        for i, pair in enumerate(burden[country]):
            gas, electricity = 100 * np.array(pair)
            ax.plot([gas, electricity], [i, i], color="#BDCCD0", lw=1.8,
                    solid_capstyle="round", zorder=2)
            ax.plot(gas, i, marker="o", color=GAS_HEAT, ms=3.8, ls="none", zorder=3)
            # A hollow diamond leaves the gas dot visible when the two shares coincide.
            ax.plot(electricity, i, marker="D", mec=ELEC_HEAT, mfc="none", ms=5.5, mew=1,
                    ls="none", zorder=4)
            if f"{gas:.0f}" == f"{electricity:.0f}":
                labels = [((gas + electricity) / 2, INK)]
            else:
                labels = [(gas, GAS_HEAT), (electricity, ELEC_HEAT)]
            for x, colour in labels:
                ax.annotate(f"{x:.0f}", (x, i), xytext=(0, 4.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.6, color=colour)


def draw_figure(summaries, cases_dir, france_dir, us_dir, output):
    england = pd.read_csv(summaries / "england_systems.csv")
    systems = {"England": england.loc[england.basis.eq("heating")],
               "France": pd.read_csv(france_dir / "france_systems.csv", dtype={"departement": str}),
               "United States": pd.read_csv(us_dir / "us_counties.csv", dtype={"county": str})}
    curves = {
        "England": pd.read_csv(summaries / "england_turnover_curve.csv").rename(
            columns={"heating_mean": "mean", "heating_q25": "q25", "heating_q75": "q75"}),
        "France": pd.read_csv(france_dir / "france_turnover_curve.csv"),
        "United States": pd.read_csv(us_dir / "us_turnover_curve.csv"),
    }
    eng = read_json(summaries / "v1_results.json")
    fra = read_json(france_dir / "france_summary.json")["primary"]
    usa = read_json(us_dir / "us_summary.json")
    cases = read_json(cases_dir / "cases_results.json")
    surface = pd.read_csv(cases_dir / "price_surface_england.csv", index_col=0)
    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(520 / 72, 320 / 72))
        rule_panel(fig, systems)
        price_panel(fig, curves, dated_moves(eng, fra, usa), cases, english_case_ranges(cases, surface))
        reach_panel(fig, burden_by_fuel(eng, fra, usa))
        output.mkdir(parents=True, exist_ok=True)
        title = "Turnover and exposure under fuel price shocks in three countries"
        fig.savefig(output / (STEM + ".pdf"), metadata={"Title": title})
        fig.savefig(output / (STEM + ".svg"), metadata={"Title": title})
        fig.savefig(output / (STEM + ".png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, default=HERE.parent / "data/summaries")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--france", type=Path, default=HERE.parent / "data/france/results")
    parser.add_argument("--us", type=Path, default=HERE.parent / "data/us/results")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    args = parser.parse_args()
    draw_figure(args.summaries, args.cases, args.france, args.us, args.output)
