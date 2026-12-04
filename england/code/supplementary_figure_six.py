"""Draw Supplementary Figure 6 from the restated England neighbourhood data."""
import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STEM = "fig_v2_s_regional_profiles"
MEASURES = {
    "income_mean": "Mean income",
    "income_p10": "Lower-end income",
    "floor_area": "Floor area",
    "low_efficiency": "EPC E–G share",
    "private_renting": "Private rent share",
}
REFERENCES = {"comparison": "Neither list", "visible": "Both lists"}
INK, MUTED = "#203640", "#485E69"
COLOURS = ["#19547B", "#82ADC6", "#F5F6F4", "#E4AF7A", "#9F491C"]


def regional_profile_differences(release):
    """Use the released regional group means and national neighbourhood standard deviations."""
    from national_analysis import REGIONS
    means = pd.read_csv(release / "derived/regional-profiles.csv").pivot(
        index=["region", "group"], columns="variable", values="mean")
    spread = pd.read_csv(release / "derived/housing-profile-standard-deviations.csv").set_index("variable")["sd"]
    columns = list(MEASURES)
    hidden = means.xs("hidden", level="group")[columns]
    return {group: ((hidden - means.xs(group, level="group")[columns]) / spread[columns]).loc[REGIONS]
            for group in REFERENCES}


def signed_value(value):
    if round(value, 2) == 0:
        return "0.00"
    return f"{value:+.2f}".replace("-", "−")


def luminance(colour):
    rgb = np.asarray(mpl.colors.to_rgb(colour))
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return linear @ [.2126, .7152, .0722]


def draw(release, output):
    differences = regional_profile_differences(release)
    regions = differences["comparison"].index
    peak = max(frame.abs().to_numpy().max() for frame in differences.values())
    limit = max(.5, np.ceil(2 * peak) / 2)
    norm = mpl.colors.Normalize(-limit, limit)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("profile_difference", COLOURS, N=257)
    dark_text = "#14262E"
    dark_luminance = luminance(dark_text)
    style = {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "text.color": INK, "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "none", "pdf.compression": 6,
    }
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(168 / 25.4, 61.5 / 25.4))
        width, height = fig.get_size_inches() * 72
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, width), ylim=(height, 0))
        ax.set_axis_off()
        # Coordinates are print points measured from the top-left of the complete drawing.
        left, right, gap = 103.5, width - 3.2, 5
        pair_width = (right - left - (len(MEASURES) - 1) * gap) / len(MEASURES)
        cell_width = pair_width / len(REFERENCES)
        top, step = 32.3, 12.7
        ax.text(left - 6, 23.1, "Region", ha="right", va="center", weight="bold", fontsize=8.15)
        for i, region in enumerate(regions):
            ax.text(left - 6, top + (i + .5) * step, region.replace("and The", "and the"),
                    ha="right", va="center", fontsize=7.95)

        for j, (measure, heading) in enumerate(MEASURES.items()):
            start = left + j * (pair_width + gap)
            ax.text(start + pair_width / 2, 6.65, heading, ha="center", va="center",
                    fontsize=8.15, weight="bold")
            ax.plot([start + .4, start + pair_width - .4], [14.3, 14.3], color="#98ADB5", lw=.65)
            for k, (group, label) in enumerate(REFERENCES.items()):
                x = start + k * cell_width
                ax.text(x + cell_width / 2, 23.1, label, ha="center", va="center", fontsize=7.35, color=MUTED)
                for i, region in enumerate(regions):
                    y = top + i * step
                    value = differences[group].at[region, measure]
                    fill = cmap(norm(value))
                    identity = f"{measure}-{group}-{region.lower().replace(' ', '-')}"
                    ax.add_patch(Rectangle((x + .27, y + .28), cell_width - .54, step - .56,
                                           facecolor=fill, edgecolor="none", gid="cell-" + identity))
                    background = luminance(fill)
                    colour = dark_text
                    if (background + .05) / (dark_luminance + .05) < 4.5:
                        colour = "white" if 1.05 / (background + .05) >= 4.5 else "black"
                    ax.text(x + cell_width / 2, y + step / 2, signed_value(value),
                            ha="center", va="center", fontsize=8.3, color=colour, gid="value-" + identity)

        bar_width, bar_height = 110, 5
        bar_left = (left + right - bar_width) / 2
        bar_top = top + len(regions) * step + 9.8
        bar_y = bar_top + bar_height / 2
        ax.text(left - 6, bar_y, "Difference (SD)", ha="right", va="center", fontsize=7.6, weight="bold")
        ax.text(bar_left - 6, bar_y, "Lower in hidden hotspots", ha="right", va="center", fontsize=7.45, color=COLOURS[0])
        ax.text(bar_left + bar_width + 6, bar_y, "Higher in hidden hotspots", va="center", fontsize=7.45, color=COLOURS[-1])
        cax = fig.add_axes([bar_left / width, 1 - (bar_top + bar_height) / height, bar_width / width, bar_height / height])
        ticks = np.linspace(-limit, limit, 5)
        bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor("face")
        bar.solids.set_linewidth(.23)
        bar.outline.set_visible(False)
        bar.set_ticklabels([f"{v:+g}".replace("-", "−") if v else "0" for v in ticks])
        cax.tick_params(axis="x", length=2, width=.55, pad=1.5, labelsize=7.15, colors=MUTED)

        output.mkdir(parents=True, exist_ok=True)
        for suffix in ("pdf", "svg"):
            fig.savefig(output / f"{STEM}.{suffix}", metadata={"Title": "Regional profiles of hidden hotspots"})
        fig.savefig(output / f"{STEM}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=HERE.parent / "data")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    args = parser.parse_args()
    draw(args.release, args.output)
