"""Draw Supplementary Figure 9: household gas and electricity prices abroad since 2021.

Panel a places European Union countries and United States states by their gas and electricity
price multiples at the peak of the first crisis. Panel b gives the relative price move by period.
Colours and symbols are those of the rows of household prices abroad in Figure 5b.
"""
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
from figure_one import GRID, INK, MUTED, STYLE, axes_at, text_at
from figure_five import ABROAD_STYLES

STEM = "fig_v2_s_retail_price_moves"
WIDTH, HEIGHT = 470, 256
# Countries labelled in panel a, with the offset of each label in points.
LABELS = {"LT": (4, 3), "RO": (4, 3), "LV": (4, -8), "EL": (4, -8), "BG": (4, -8), "BE": (4, 3),
          "DK": (-4, 4), "EE": (4, 3), "IT": (-12, 5), "IE": (4, -8), "ES": (4, 3)}
ROWS = (
    ("EU\nsecond half of 2022", "Eurostat", "peak"),
    ("EU\nfirst half of 2026", "Eurostat", "latest"),
    ("United States\n2022", "EIA", "peak"),
    ("United States\nSep 2025 to Aug 2026", "EIA", "latest"),
)
# Minimum share of household space heating supplied by gas for a filled symbol in panel a.
GAS_HEATING_SHARE = .10


def panel_title(fig, x, letter, title):
    text_at(fig, x, 9, letter, fontsize=9.6, fontweight="bold")
    text_at(fig, x + 12, 9, title, fontsize=8.3, fontweight="bold")


def draw(retail, cases_dir, output):
    table = pd.read_csv(retail / "retail_relative_price_moves.csv")
    eu = table[table.source.eq("Eurostat") & table.elec_band.eq("typical") & table.eu27]
    us = table[table.source.eq("EIA")]
    groups = {"Eurostat": eu, "EIA": us}
    points = json.loads((cases_dir / "cases_results.json").read_text(encoding="utf-8"))["points"]
    # England reference tariff relative to April-September 2021: late 2022 at the unmitigated cap
    # and at the rates households paid, and the January-March 2027 cap.
    cap, paid, cap_2027 = points["s3"], points["s4"], points["s7"]
    for frame in (eu, us):
        values = frame[["gas_multiple", "elec_multiple", "relative_move"]]
        if frame.empty or not np.isfinite(values).all().all() or (values <= 0).any().any():
            raise ValueError("Price multiples must be positive and finite.")
    (eu_colour, eu_marker, _), (us_colour, us_marker, _) = ABROAD_STYLES["Eurostat"], ABROAD_STYLES["EIA"]

    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))

        # a: the two price multiples at the peak of the first crisis
        panel_title(fig, 2, "a", "Household prices at the peak of the first crisis")
        a = axes_at(fig, 33, 22, 172, 176)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(length=2.5, width=.55, pad=2.6)
        a.set_axisbelow(True)
        a.grid(color=GRID, lw=.45)
        peak_eu, peak_us = eu[eu.period.eq("peak")], us[us.period.eq("peak")]
        gas_heated = peak_eu.gas_share_heat >= GAS_HEATING_SHARE
        low, high = .8, 5.0
        a.plot([low, high], [low, high], color="#92A1A7", lw=.7, ls=(0, (2.5, 2)), zorder=1)
        a.text(2.3, 2.42, "equal rise", rotation=58.5, rotation_mode="anchor", color=MUTED,
               fontsize=6.5, ha="left", va="bottom")
        a.plot(peak_us.gas_multiple, peak_us.elec_multiple, ls="none", marker=us_marker, ms=3.9,
               mfc=us_colour, mec="white", mew=.45, zorder=3)
        a.plot(peak_eu[gas_heated].gas_multiple, peak_eu[gas_heated].elec_multiple, ls="none",
               marker=eu_marker, ms=5.1, mfc=eu_colour, mec="white", mew=.55, zorder=4)
        a.plot(peak_eu[~gas_heated].gas_multiple, peak_eu[~gas_heated].elec_multiple, ls="none",
               marker=eu_marker, ms=4.6, mfc="white", mec=eu_colour, mew=.9, zorder=4)
        for label, state in (("England, cap", cap), ("England, paid", paid)):
            a.plot(state["gas"], state["electricity"], ls="none", marker="D", ms=5.2, mfc=INK,
                   mec="white", mew=.55, zorder=5)
            a.annotate(label, (state["gas"], state["electricity"]), xytext=(-5, 4),
                       textcoords="offset points", ha="right", va="bottom", fontsize=6.5)
        for row in peak_eu[peak_eu.geo.isin(LABELS)].itertuples():
            a.annotate(row.geo, (row.gas_multiple, row.elec_multiple), xytext=LABELS[row.geo],
                       textcoords="offset points", fontsize=6)
        a.set(xlim=(low, high), ylim=(low, 3.2), xticks=[1, 2, 3, 4, 5], yticks=[1, 1.5, 2, 2.5, 3])
        a.set_xlabel("Gas price (2021 = 1)", labelpad=3)
        a.set_ylabel("Electricity price (2021 = 1)", labelpad=3)
        handles = [
            Line2D([], [], ls="none", marker=us_marker, ms=3.9, mfc=us_colour, mec="white", mew=.45,
                   label=f"United States, 2022 ({len(peak_us)} states)"),
            Line2D([], [], ls="none", marker=eu_marker, ms=5.1, mfc=eu_colour, mec="white", mew=.55,
                   label=f"EU, second half of 2022 ({int(gas_heated.sum())} countries)"),
            Line2D([], [], ls="none", marker=eu_marker, ms=4.6, mfc="white", mec=eu_colour, mew=.9,
                   label=f"EU, gas heats under 10% of homes ({int((~gas_heated).sum())})"),
            Line2D([], [], ls="none", marker="D", ms=5.2, mfc=INK, mec="white", mew=.55,
                   label="England, late 2022"),
        ]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(30 / WIDTH, 1 - 226 / HEIGHT),
                   ncol=2, frameon=False, fontsize=6.4, handletextpad=.3, columnspacing=1.0,
                   borderpad=0, borderaxespad=0, labelspacing=.55)

        # b: relative price move by jurisdiction and period
        panel_title(fig, 232, "b", "Relative price move, by country or state")
        b = axes_at(fig, 305, 22, 118, 176)
        b.set_xscale("log")
        b.set(xlim=(.3, 1.65), ylim=(-.78, len(ROWS) - .35))
        b.set_xticks([1 / 3, .5, .75, 1, 1.5], ["⅓", "½", "¾", "1", "1½"])
        b.minorticks_off()
        b.set_yticks([])
        b.spines[["left", "top", "right"]].set_visible(False)
        b.tick_params(axis="x", length=2.5, width=.55, pad=2.6)
        b.set_axisbelow(True)
        b.grid(axis="x", color=GRID, lw=.45)
        b.axvline(1, color="#92A1A7", lw=.7, ls=(0, (2.5, 2)), zorder=1)
        jitter = np.random.default_rng(1)
        england = {0: [cap, paid], 1: [cap_2027]}
        for i, (label, source, period) in enumerate(ROWS):
            y = len(ROWS) - 1 - i
            colour, marker, _ = ABROAD_STYLES[source]
            frame = groups[source]
            moves = frame.loc[frame.period.eq(period), "relative_move"].to_numpy()
            b.plot(moves, y + jitter.uniform(-.16, .16, len(moves)), ls="none", marker=marker,
                   ms=4.2 if marker == "o" else 3.8, mfc=colour, mec="white", mew=.4, alpha=.8, zorder=3)
            median = float(np.median(moves))
            b.plot([median, median], [y - .3, y + .3], color=INK, lw=1.3, solid_capstyle="butt", zorder=4)
            # Labels of medians near the line of equal rises end at the median.
            near_one = median > .7
            b.text(median * (.985 if near_one else 1), y + .34, f"median {median:.2f}",
                   ha="right" if near_one else "center", va="bottom", fontsize=6.4)
            b.text(1.02, y, f"{int((moves < 1).sum())} of {len(moves)}\ngas-led", transform=b.get_yaxis_transform(),
                   ha="left", va="center", fontsize=6.4, linespacing=1.15)
            b.text(-.035, y, label, transform=b.get_yaxis_transform(), ha="right", va="center",
                   fontsize=6.9, linespacing=1.15)
            states = england.get(i, [])
            for state in states:
                b.plot(state["relative_price_move"], y - .34, ls="none", marker="D", ms=4.9, mfc=INK,
                       mec="white", mew=.5, zorder=5, clip_on=False)
            if states:
                name = "England" if len(states) > 1 else "England, 2027 cap"
                b.annotate(name, (min(s["relative_price_move"] for s in states), y - .34), xytext=(-5, 0),
                           textcoords="offset points", ha="right", va="center", fontsize=6.4)
        b.text(.985, -.64, "gas-led", ha="right", va="center", fontsize=6.5, color=MUTED)
        b.text(1.015, -.64, "electricity-led", ha="left", va="center", fontsize=6.5, color=MUTED)
        b.set_xlabel("Electricity price multiple ÷ gas price multiple, since 2021", labelpad=3)

        output.mkdir(parents=True, exist_ok=True)
        title = "Household gas and electricity prices since 2021 in European Union countries and United States states"
        for extension in ("pdf", "svg"):
            fig.savefig(output / f"{STEM}.{extension}", metadata={"Title": title})
        fig.savefig(output / f"{STEM}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retail", type=Path, default=HERE.parent / "data/retail")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    args = parser.parse_args()
    draw(args.retail, args.cases, args.output)
