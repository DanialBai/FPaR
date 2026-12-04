"""Draw manuscript Figure 6 from the heat-pump conversion summaries."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from shutil import copyfile
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from figure_one import CASE, GRID, INK, MUTED, STYLE, axes_at, heading, text_at


STEM = "fig_v2_06_conversion"
DEFAULT_OUTPUT = HERE.parents[1] / "outputs/england"
# The three lower panels use the same title line, plotting limits on the page and label line.
COLS = (4, 173, 354)
LOW_TITLE, LOW_METRIC, LOW_TOP, LOW_BASE, LOW_LABEL = 297, 313, 334, 433, 452
BANDS = (("AB", "A–B"), ("C", "C"), ("D", "D"), ("EFG", "E–G"))
ORDERS = (("least_efficient", "Least efficient"), ("most_efficient", "Most efficient"),
          ("low_income", "Lower-income areas"), ("high_income", "Higher-income areas"),
          ("owner", "Owner-occupied"), ("social", "Social rented"), ("high_burden", "Highest burden"))


@dataclass(frozen=True)
class PriceState:
    case: int
    label: str
    colour: str
    marker: str
    pattern: object = "-"
    hollow: bool = False

    def line(self, ms=3.65):
        return dict(color=self.colour, ls=self.pattern, lw=1.35, marker=self.marker, ms=ms,
                    mfc="white" if self.hollow else self.colour, mec=self.colour, mew=.65)


STATES = {
    "S0": PriceState(1, "2021 prices", CASE[1], "o"),
    "S6d": PriceState(1, "Oct–Dec 2026 tariff", "#975981", "v"),
    "S7": PriceState(2, "Jan–Mar 2027 cap", CASE[2], "^"),
    "gas_3x": PriceState(3, "Gas stress test", CASE[3], "s", (0, (4, 2))),
    "electricity_3x": PriceState(4, "Electricity stress test", CASE[4], "D", (0, (4, 2))),
    "gas_S0_electricity_S7": PriceState(4, "Gas at 2021, electricity at 2027", CASE[4],
                                       "o", (0, (1.25, 1.6)), hollow=True),
}
FOUR = ("S6d", "S7", "gas_3x", "electricity_3x")
TURNOVER = (("cap_2027", "S7"), ("gas_3x", "gas_3x"), ("electricity_3x", "electricity_3x"),
            ("gas_2021_electricity_2027", "gas_S0_electricity_S7"))


def style_axes(ax, grid):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.4, width=.55, pad=2.5)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, lw=.5)


def reach_panel(fig, reach, shares, spf):
    heading(fig, COLS[0], 10, "a", "High burden as gas-heated houses convert")
    ax = axes_at(fig, 35, 28, 185, 86)
    style_axes(ax, "y")
    ax.set(xlim=(-1.5, 101.5), ylim=(0, 100), xticks=[0, 25, 50, 75, 100],
           yticks=[0, 25, 50, 75, 100], xlabel="Gas-heated houses converted (%)", ylabel="Homes at high burden (%)")
    table = axes_at(fig, 238, 23, 271, 92)
    table.set(xlim=(0, 271), ylim=(92, 0))
    table.set_axis_off()
    table.text(233.5, -6.5, "Houses converted", va="center", ha="center", fontsize=7, color=MUTED)
    for x, label, align in ((9, "Case", "center"), (52, "Price state", "left"),
                            (209, "0%", "center"), (258, "100%", "center")):
        table.text(x, 4, label, fontsize=7.1, fontweight="bold", ha=align, va="center")
    table.plot([0, 271], [11, 11], color=GRID, lw=.65)
    for i, (key, state) in enumerate(STATES.items()):
        values = [reach[f"{s:.2f}|{spf}"][key] for s in shares]
        ax.plot(100 * shares, values, **state.line(ms=3.0), zorder=3)
        y = 18 + 12.8 * i
        table.text(9, y, str(state.case), ha="center", va="center", fontsize=7.25)
        table.plot([26, 35.5, 45], [y] * 3, **state.line(), markevery=[1])
        table.text(52, y, state.label, va="center", fontsize=7.25)
        for x, v in ((209, values[0]), (258, values[-1])):
            table.text(x, y, f"{v:.0f}%", ha="center", va="center", fontsize=7.25)


def band_panel(fig, effect, stock):
    heading(fig, COLS[0], 150, "b", "High burden by efficiency band")
    height = fig.get_figheight() * 72
    handles = [Line2D([], [], ls="none", marker="o", ms=5.4, mfc="white", mec=INK, mew=.95, label="Gas boiler"),
               Line2D([], [], ls="none", marker="o", ms=3.5, mfc=INK, mec=INK, mew=.6, label="Heat pump")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(292 / (fig.get_figwidth() * 72), 1 - 150 / height),
               ncol=2, fontsize=7.2, handlelength=1.0, handletextpad=.4, columnspacing=1.4,
               borderaxespad=0, borderpad=0, frameon=False)
    top, row_height = 179, 19.5
    text_at(fig, 4, 168, "Band", fontsize=7, fontweight="bold")
    text_at(fig, 68, 168, "Stock share", fontsize=7, ha="right", fontweight="bold")
    for row, (band, label) in enumerate(BANDS):
        y = top + (row + .5) * row_height
        text_at(fig, 4, y, label, fontsize=7.45)
        text_at(fig, 68, y, f"{100 * stock[band]:.0f}%", fontsize=7.1, ha="right", color=MUTED)

    first, last, gap = 75, 508, 15
    width = (last - first - 3 * gap) / 4
    short = ("2026 tariff", "2027 cap", "Gas stress test", "Electricity stress test")
    for i, (key, label) in enumerate(zip(FOUR, short)):
        state = STATES[key]
        left = first + i * (width + gap)
        ax = axes_at(fig, left, top, width, len(BANDS) * row_height)
        text_at(fig, left + width / 2, 168, f"Case {state.case} · {label}", ha="center",
                fontsize=7.2, color=state.colour, fontweight="bold")
        ax.set(xlim=(-3, 103), ylim=(3.5, -.5), xticks=[0, 50, 100], yticks=[])
        style_axes(ax, "x")
        ax.spines["left"].set_visible(False)
        for row, (band, _) in enumerate(BANDS):
            data = effect[band][key]
            boiler, pump = data["base_reach"], data["conv_reach"]
            ax.plot([boiler, pump], [row, row], color=state.colour, lw=1.15, alpha=.62, zorder=2)
            # The smaller filled point remains visible inside the boiler ring at equal shares.
            ax.plot(boiler, row, marker="o", ms=5.4, mfc="white", mec=state.colour, mew=.95, ls="none", zorder=3)
            ax.plot(pump, row, marker="o", ms=3.5, mfc=state.colour, mec=state.colour, mew=.55, ls="none", zorder=4)
            centre = np.clip((boiler + pump) / 2, 17, 83)
            ax.annotate(f"{boiler:.0f} → {pump:.0f}", (centre, row), xytext=(0, 4.0), textcoords="offset points",
                        va="bottom", ha="center", fontsize=6.85)
    text_at(fig, (first + last) / 2, 277, "Gas-heated houses at high burden (%)", ha="center", fontsize=7.45)


def income_panel(fig, cells):
    heading(fig, COLS[0], LOW_TITLE, "c", "Efficiency and income")
    text_at(fig, COLS[0], LOW_METRIC, "Change in high-burden probability (points)", fontsize=6.9, color=MUTED)
    stresses = ("gas_3x", "electricity_3x")
    matrices = []
    for key in stresses:
        groups = [[cells[f"{band}|Q{q}"][key] for q in range(1, 6)] for band, _ in BANDS]
        matrices.append(np.array([[g["conv_prob"] - g["base_prob"] for g in row] for row in groups]))
    bound = max(10, 10 * np.ceil(np.max(np.abs(matrices)) / 10))
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    colours = LinearSegmentedColormap.from_list("conversion_change",
                                                ["#A44D25", "#FAFAF8", "#096758"])
    left, width, gap = 27, 128, 14
    height = (LOW_BASE - LOW_TOP - gap) / 2
    for i, (key, grid) in enumerate(zip(stresses, matrices)):
        top = LOW_TOP + i * (height + gap)
        state = STATES[key]
        text_at(fig, left, top - 6.3, f"Case {state.case} · {state.label}",
                fontsize=6.95, fontweight="bold", color=state.colour)
        ax = axes_at(fig, left, top, width, height)
        ax.pcolormesh(np.arange(6), np.arange(5), grid, norm=norm, cmap=colours, shading="flat",
                      edgecolors="white", linewidth=.65)
        ax.set(ylim=(4, 0), xlim=(0, 5))
        ax.set_yticks(np.arange(4) + .5, [label for _, label in BANDS], fontsize=6.9)
        ax.set_xticks(np.arange(5) + .5, list("12345"), fontsize=6.95)
        ax.tick_params(length=0, pad=2.3, labelbottom=i == 1)
        ax.spines[:].set_visible(False)
        for (row, col), v in np.ndenumerate(grid):
            # Choose the higher-contrast text colour on the actual cell fill.
            rgb = np.array(colours(norm(v))[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            luminance = linear @ [.2126, .7152, .0722]
            label = f"{v:+.0f}".replace("-", "−")
            ax.text(col + .5, row + .5, label, ha="center", va="center", fontsize=6.95,
                    color="white" if luminance < .18 else "#080E12")
    text_at(fig, left + width / 2, LOW_LABEL, "Income fifth (1 = lowest)", ha="center", fontsize=7.15)


def order_panel(fig, orders, spf):
    heading(fig, COLS[1], LOW_TITLE, "d", "Which houses convert first")
    text_at(fig, COLS[1], LOW_METRIC, "Mean high-burden probability", fontsize=6.9, color=MUTED)
    text_at(fig, COLS[1], LOW_TOP - 6.3, "50% of gas-heated houses converted", fontsize=6.9, fontweight="bold")
    ax = axes_at(fig, 241, LOW_TOP, 96, LOW_BASE - LOW_TOP)
    ref = orders[f"random|0.50|{spf}"]["probability"]
    values = np.array([[orders[f"{rule}|0.50|{spf}"]["probability"][k] - ref[k] for k in FOUR]
                       for rule, _ in ORDERS])
    limit = max(2, np.ceil(np.max(np.abs(values)) + .4))
    ax.set(xlim=(-limit, limit), ylim=(len(ORDERS) - .5, -.5))
    ax.set_yticks(range(len(ORDERS)), [label for _, label in ORDERS], fontsize=6.65)
    style_axes(ax, "x")
    ax.tick_params(axis="y", length=0, pad=3.2)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color="#81939A", lw=.8, zorder=1)
    for j in range(1, len(ORDERS)):
        ax.axhline(j - .5, color=GRID, lw=.4, zorder=0)
    for j, key in enumerate(FOUR):
        state = STATES[key]
        offset = (j - 1.5) * .20
        ax.plot(values[:, j], np.arange(len(ORDERS)) + offset, marker=state.marker, ls="none", ms=3.55,
                mfc=state.colour, mec="white", mew=.45, zorder=3)
    text_at(fig, (COLS[1] + 337) / 2, LOW_LABEL, "Difference from random order (points)",
            ha="center", fontsize=7.1)


def turnover_panel(fig, lists, shares, spf):
    heading(fig, COLS[2], LOW_TITLE, "e", "Neighbourhood turnover")
    text_at(fig, COLS[2], LOW_METRIC, "Most exposed quarter replaced since 2021 (%)", fontsize=6.9, color=MUTED)
    text_at(fig, COLS[2], LOW_TOP - 6.3, "Bands show the interquartile range", fontsize=6.9)
    ax = axes_at(fig, 371, LOW_TOP, 137, LOW_BASE - LOW_TOP)
    style_axes(ax, "y")
    ax.set(xlim=(-16, 116), xticks=[0, 50, 100])
    ends, maxima = [], []
    x = 100 * shares
    for measure, key in TURNOVER:
        series = [lists[f"random|{s:.2f}|{spf}"][measure] for s in shares]
        mean = 100 * np.array([v["mean"] for v in series])
        state = STATES[key]
        if key in ("gas_3x", "electricity_3x"):
            lo, hi = (100 * np.array([v[q] for v in series]) for q in ("q25", "q75"))
            ax.fill_between(x, lo, hi, color=state.colour, alpha=.14, lw=0, zorder=1)
            maxima.append(hi.max())
        ax.plot(x, mean, **state.line(ms=3.2), markevery=[0, -1], zorder=3)
        ends.append(mean[[0, -1]])
        maxima.append(mean.max())
    ceiling = 5 * np.ceil((max(maxima) + .8) / 5)
    ax.set(ylim=(0, ceiling), yticks=np.arange(0, ceiling + 1, 10))
    # Keep end values tied to their symbols when two different means round to the same number.
    gap = ceiling * 7.9 / (LOW_BASE - LOW_TOP)
    for side, values in enumerate(np.array(ends).T):
        order = np.argsort(values)
        steps = gap * np.arange(len(order))
        positions = np.maximum.accumulate(values[order] - steps) + steps
        for i, y in zip(order, positions):
            edge, direction = (x[0], -1) if side == 0 else (x[-1], 1)
            colour = STATES[TURNOVER[i][1]].colour
            ax.plot([edge, edge + 4.3 * direction], [values[i], y], color=colour, lw=.45, zorder=2)
            ax.text(edge + 5.5 * direction, y, f"{values[i]:.0f}", ha="right" if side == 0 else "left",
                    va="center", fontsize=6.6, color=colour)
    text_at(fig, (371 + 508) / 2, LOW_LABEL, "Gas-heated houses converted (%)", ha="center", fontsize=7.15)


def build_figure(results, detail):
    spf = f"{results['manifest']['spf_central']:.1f}"
    scenarios = [k.split("|") for k in results["reach_pct"]]
    shares = np.array(sorted(float(s) for s, perf in scenarios if perf == spf))
    fig = plt.figure(figsize=(520 / 72, 460 / 72))
    reach_panel(fig, results["reach_pct"], shares, spf)
    band_panel(fig, detail["effect"][spf]["epc"], detail["group_share_of_houses"]["epc"])
    income_panel(fig, detail["effect"][spf]["epc_income"])
    order_panel(fig, detail["orders"], spf)
    turnover_panel(fig, detail["list"], shares, spf)
    return fig


def draw_figure(results, detail, output, preview_dir=None):
    with mpl.rc_context(STYLE):
        fig = build_figure(results, detail)
        output.mkdir(parents=True, exist_ok=True)
        title = "Heat-pump conversion and household exposure to gas and electricity prices"
        fig.savefig(output / (STEM + ".pdf"), metadata={"Title": title})
        fig.savefig(output / (STEM + ".svg"), metadata={"Title": title})
        png = output / (STEM + ".png")
        fig.savefig(png, dpi=300)
        plt.close(fig)
    if preview_dir is not None and preview_dir.resolve() != output.resolve():
        copyfile(png, preview_dir / png.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    results = json.loads((args.data / "electrification_results.json").read_text(encoding="utf-8"))
    detail = json.loads((args.data / "detail_results.json").read_text(encoding="utf-8"))
    draw_figure(results, detail, args.output)
