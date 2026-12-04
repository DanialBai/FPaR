"""Draw Supplementary Figure 4 from the 2021-basis turnover analysis."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STEM = "fig_v2_s_turnover_curve"
INK, MUTED = "#233742", "#536875"
IQR_FILL, IQR_EDGE = "#DCE5E9", "#AEBFC7"
CHECK_FILL, CHECK_EDGE = "#F0CFA4", "#AD783D"
SPECIFICATIONS = ["mean", "appliances", "rating", "rating_appliances"]

# Text offsets are in print points. All markers use the modelled unit-price pair.
CASES = [
    ("gas_only_x3", "Gas only ×3", (-5, 36), "center", "bottom"),
    ("2027_cap_S7", "Jan–Mar 2027 cap", (-14, -25), "right", "top"),
    ("2022_unmitigated_S3", "Unmitigated late-2022 cap", (-2, 57), "center", "bottom"),
    ("electricity_catches_gas", "Both fuels\n×{gas_2027:.2f}", (7, 40), "left", "bottom"),
    ("gas_at_2021_electricity_2027", "2021 gas, 2027 electricity", (13, -24), "left", "top"),
    ("electricity_only_x3", "Electricity only ×3", (-12, 45), "center", "bottom"),
]


def draw(summaries, output):
    curve = pd.read_csv(summaries / "turnover_2021_basis.csv").sort_values("rho")
    results = json.loads((summaries / "v1_results.json").read_text(encoding="utf-8"))
    states = results["turnover_2021"]
    x = curve["rho"].to_numpy()
    values = curve[[*SPECIFICATIONS, "q25", "q75"]]
    if (not np.isfinite(x).all() or np.any(x <= 0) or np.any(np.diff(x) <= 0)
            or not np.isfinite(values).all().all() or not values.ge(0).all().all()
            or not values.le(1).all().all() or (curve.q25 > curve.q75).any()):
        raise ValueError("Turnover needs unique positive ratios, finite shares and ordered quartiles.")
    baseline = curve.loc[curve.rho.eq(1), values.columns]
    if len(baseline) != 1 or not np.allclose(baseline, 0):
        raise ValueError("The single-fuel curve must recover the 2021 ranking at equal unit-price multipliers.")

    style = {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.6, "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 9.2,
        "axes.edgecolor": "#6A7D86", "axes.linewidth": .65,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.4, "ytick.labelsize": 8.4,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "path.simplify": False, "figure.facecolor": "white",
    }
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(150 / 25.4, 108 / 25.4))
        width, height = fig.get_size_inches() * 72
        ax = fig.add_axes([37 / width, 53 / height, (width - 48) / width, (height - 74) / height])
        ax.set_xscale("log")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E9EB", linewidth=.55)
        ax.fill_between(x, 100 * curve.q25, 100 * curve.q75, facecolor=IQR_FILL,
                        edgecolor=IQR_EDGE, linewidth=.5, zorder=1, gid="authority-iqr")
        low = 100 * curve[SPECIFICATIONS].min(axis=1)
        high = 100 * curve[SPECIFICATIONS].max(axis=1)
        ax.fill_between(x, low, high, facecolor=CHECK_FILL, alpha=.84, linewidth=0,
                        zorder=2, gid="cost-sensitivity")
        for edge in (low, high):
            ax.plot(x, edge, color=CHECK_EDGE, linewidth=.65, linestyle=(0, (3, 2)), zorder=2.2)
        ax.axvline(1, color="#8A9AA1", linewidth=.72, linestyle=(0, (3, 2.7)), zorder=2.4)
        ax.plot(x, 100 * curve["mean"], color=INK, linewidth=1.65, solid_capstyle="round",
                zorder=3, gid="turnover-mean")

        for state, template, offset, ha, va in CASES:
            scenario = states[state]
            ratio, share = scenario["rho"], scenario["mean"]
            if not (x[0] <= ratio <= x[-1] and 0 <= share <= 1):
                raise ValueError(f"Invalid plotted price case: {state}")
            dated = state in ("2027_cap_S7", "2022_unmitigated_S3")
            y = 100 * share
            ax.plot(ratio, y, linestyle="none", marker="o" if dated else "D", markersize=5.5,
                    markerfacecolor=INK if dated else "white", markeredgecolor="white" if dated else INK,
                    markeredgewidth=.78 if dated else 1.05, zorder=5, gid=f"case-{state}")
            label = template.format(gas_2027=results["states"]["S7"]["gas"])
            ax.annotate(f"{label}\n{y:.1f}%", (ratio, y), xytext=offset, textcoords="offset points",
                        ha=ha, va=va, fontsize=8.4, linespacing=1.33, zorder=4,
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=.65,
                                        relpos=({"left": 0, "center": .5, "right": 1}[ha],
                                                0 if va == "bottom" else 1), shrinkA=2.5, shrinkB=3.6))

        top = 10 * np.ceil(max((100 * curve.q75).max(), high.max(),
                               max(100 * states[key]["mean"] for key, *_ in CASES)) / 10)
        margin = (x[-1] / x[0]) ** .014
        ax.set_xticks([.2, 1 / 3, .5, 1, 2, 3, 6], ["0.2", "1/3", "0.5", "1", "2", "3", "6"])
        ax.set_yticks(np.arange(0, top + 1, 10))
        ax.set(xlim=(x[0] / margin, x[-1] * margin), ylim=(-1.5, top + 1.8),
               xlabel="Electricity unit-price multiplier ÷ gas unit-price multiplier",
               ylabel="2021 top quarter replaced (%)")
        ax.tick_params(length=3, width=.6, pad=3)
        ax.minorticks_off()
        for position, heading in [(np.sqrt(x[0]), "Larger gas price rise"),
                                  (np.sqrt(x[-1]), "Larger electricity price rise")]:
            ax.text(position, 1.047, heading, transform=ax.get_xaxis_transform(),
                    va="bottom", ha="center", color=MUTED, fontsize=8.6)

        key = [Line2D([], [], color=INK, lw=1.65, label="Mean turnover"),
               Patch(facecolor=IQR_FILL, edgecolor=IQR_EDGE, lw=.6, label="Middle 50% of authorities"),
               Patch(facecolor=CHECK_FILL, edgecolor=CHECK_EDGE, lw=.7, linestyle=(0, (3, 2)),
                     label="Range of means across cost assumptions")]
        fig.legend(handles=key, loc="center", bbox_to_anchor=(.5, 8.8 / height), ncol=3,
                   fontsize=8.05, borderaxespad=0, borderpad=0, handlelength=1.65,
                   handletextpad=.5, columnspacing=1.7)
        output.mkdir(parents=True, exist_ok=True)
        title = "Turnover of the 2021 most exposed quarter along the relative price move"
        for extension in ("pdf", "svg"):
            fig.savefig(output / f"{STEM}.{extension}", metadata={"Title": title})
        fig.savefig(output / f"{STEM}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, default=HERE.parent / "data/summaries")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    args = parser.parse_args()
    draw(args.summaries, args.output)
