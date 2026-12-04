"""Draw the current Figure 2 and its supplementary rank comparison from the restated England data.

Run python -I figure_two.py from the analysis folder, or add --supplement-only
to redraw Supplementary Figure 1 alone. Both figures are drawn from the data.
"""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import shapely
from shapely.plotting import patch_from_polygon


HERE = Path(__file__).resolve().parent
MAIN = "fig_v2_02_hidden_map"
SUPPLEMENT = "fig_v2_s_hotspot_quadrants"
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.4, "text.color": "#213640", "axes.labelcolor": "#213640",
    "axes.edgecolor": "#51636C", "axes.labelsize": 7.5, "axes.linewidth": .6, "axes.labelpad": 3.6,
    "xtick.color": "#213640", "ytick.color": "#213640", "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": .6, "ytick.major.width": .6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "pdf.compression": 6, "figure.facecolor": "white",
}

HOTSPOT = "#C87516"
HOTSPOT_TEXT = "#88490C"
BOTH_MAPS = "#216B94"
NEW_HOTSPOT = "#007D67"
OFFICIAL_RULE = "#496774"
INK = "#213640"


THRESHOLD_TARIFFS = [
    ("S0", "2021 prices"), ("S1", "Winter 21–22"), ("S2", "Mid-2022"),
    ("S3", "Late 2022"), ("S6c", "Mid-2026"), ("S7", "2027 cap"),
]


def hotspot_rankings(data):
    columns = ["lsoa21cd", "ladcd", "assessable", "fpar90", "official_fuel_poverty_rate",
               "reference_high", "reference_hidden"]
    columns += ["p90_" + state for state, _ in THRESHOLD_TARIFFS if state != "S7"]
    areas = pd.read_parquet(data / "primary/neighbourhood-aggregates.parquet", columns=columns)
    cap = pd.read_parquet(data / "extension/neighbourhood-extension.parquet",
                          columns=["lsoa21cd", "p90_S7"])
    official = pd.read_csv(data / "derived/official-rule-neighbourhoods.csv",
                           usecols=["lsoa21cd", "official_high"])
    areas = areas.loc[areas["assessable"]].merge(cap, on="lsoa21cd", how="left", validate="one_to_one")
    areas = areas.merge(official, on="lsoa21cd", how="left", validate="one_to_one")
    measures = ["fpar90", "p90_S7", "official_fuel_poverty_rate"]
    flags = ["official_high", "reference_high", "reference_hidden"]
    if areas[[*measures, *flags]].isna().any().any():
        raise ValueError("A matched exposure and official rate are required for every assessable area.")
    areas[flags] = areas[flags].astype(bool)
    ranks = areas[measures] / areas.groupby("ladcd")[measures].transform("quantile", q=.75)
    if not np.isfinite(ranks).all().all() or (ranks <= 0).any().any():
        raise ValueError("The relative exposures on the logarithmic axes must be finite and positive.")
    return areas, ranks


def rank_axes(ax, x_limits, y_limits, x_label, y_label):
    ax.set(xscale="log", yscale="log", xlim=x_limits, ylim=y_limits,
           xlabel=x_label + " ÷ local cut-off", ylabel=y_label + " ÷ local cut-off")
    for axis, (lo, hi) in ((ax.xaxis, x_limits), (ax.yaxis, y_limits)):
        ticks = 2.0 ** np.arange(np.ceil(np.log2(lo)), np.floor(np.log2(hi)) + 1)
        axis.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.axvline(1, color="#4B5C64", lw=.67, ls=(0, (3, 2.4)), zorder=3)
    ax.axhline(1, color="#4B5C64", lw=.67, ls=(0, (3, 2.4)), zorder=3)


def count_label(ax, x, y, label, mask, colour, align="left", valign="top"):
    ax.text(x, y, f"{label}\n{mask.sum():,}", transform=ax.transAxes, ha=align, va=valign,
            fontsize=7.1, color=colour, fontweight="bold", linespacing=1.12, zorder=4)


def burden_limits(ranks):
    burdens = ranks[["fpar90", "p90_S7"]]
    return min(.19, .95 * burdens.min().min()), max(15, 1.05 * burdens.max().max())


def draw_crisis_ranks(ax, areas, ranks):
    official = areas.official_high
    crisis = areas.reference_hidden
    cap = ranks.p90_S7.ge(1) & ~official
    groups = [
        (~official & ~crisis & ~cap, "#A5B0B4", "o", 2.5, False),
        (crisis & cap, HOTSPOT, "o", 2.7, False),
        (crisis & ~cap, "#82480F", "o", 6.0, True),
        (~crisis & cap, NEW_HOTSPOT, "^", 7.0, False),
    ]
    for members, colour, marker, size, hollow in groups:
        ax.scatter(ranks.loc[members, "fpar90"], ranks.loc[members, "p90_S7"], s=size, marker=marker,
                   facecolors="none" if hollow else colour, edgecolors=colour if hollow else "none",
                   linewidths=.4 if hollow else 0, alpha=.8 if size >= 6 else .62, zorder=2)
    limits = burden_limits(ranks)
    rank_axes(ax, limits, limits, "Crisis exposure", "Burden under the 2027 cap")
    count_label(ax, .035, .965, "New", cap & ~crisis, NEW_HOTSPOT)
    count_label(ax, .46, .965, "Both periods", crisis & cap, HOTSPOT_TEXT)
    count_label(ax, .965, .035, "Dropped", crisis & ~cap, "#82480F", "right", "bottom")


def draw_official_ranks(areas, ranks, output):
    """Plot the neighbourhood density on the two local top-quarter scales."""
    high, official = areas.reference_high, areas.official_high
    totals = np.array([(high & ~official).sum(), (high & official).sum(),
                       (~high & ~official).sum(), (~high & official).sum()])
    grey = ["#C0CDD0", "#A4B5BA", "#81999F", "#5D7981", "#385961"]
    orange = ["#F3C9A0", "#ECB17A", "#DE9253", "#C3732D", "#994B14"]
    blue = ["#BAD8E7", "#92BFD4", "#659FBF", "#3C7D9F", "#245C7B"]
    lower_counts = [1, 2, 5, 20, 80]
    count_labels = ["1", "2–4", "5–19", "20–79", "80+"]

    # An edge at log2(1) = 0 puts ties in the top quarter on each axis.
    x = np.log2(ranks.official_fuel_poverty_rate)
    y = np.log2(ranks.fpar90)

    def edges(values, bins_per_doubling):
        first = int(np.floor(values.min() * bins_per_doubling)) - 1
        last = int(np.ceil(values.max() * bins_per_doubling)) + 1
        return np.arange(first, last + 1) / bins_per_doubling

    x_edges, y_edges = edges(x, 28), edges(y, 16)
    counts = np.histogram2d(y, x, bins=(y_edges, x_edges))[0].astype(int)
    # The four codes follow the order of the independently counted groups above.
    groups = 2 * (y_edges[:-1, None] < 0) + (x_edges[None, :-1] >= 0)
    binned_totals = [counts[groups == index].sum() for index in range(4)]
    if counts.sum() != len(areas) or not np.array_equal(totals, binned_totals):
        raise ValueError("Binned counts must reproduce every stored top-quarter classification.")
    fig = plt.figure(figsize=(100 / 25.4, 68 / 25.4))
    width, height = fig.get_size_inches() * 72
    ax = fig.add_axes([40 / width, 49 / height, (width - 48) / width, (height - 56) / height])
    x_bounds, y_bounds = np.exp2(x_edges), np.exp2(y_edges)
    rows, cols = np.nonzero(counts)
    tile_counts = counts[rows, cols]
    families = np.minimum(groups[rows, cols], 2)
    cells = shapely.box(x_bounds[cols], y_bounds[rows], x_bounds[cols + 1], y_bounds[rows + 1])
    # Unite neighbouring cells before filling each level so the PDF has continuous solid areas.
    for family, palette in enumerate([orange, blue, grey]):
        for minimum, colour in zip(lower_counts, palette):
            selected = (families == family) & (tile_counts >= minimum)
            if selected.any():
                region = shapely.coverage_union_all(cells[selected])
                ax.add_patch(patch_from_polygon(region, facecolor=colour, edgecolor="none", zorder=1))

    rank_axes(ax, x_bounds[[0, -1]], y_bounds[[0, -1]],
              "Published fuel-poverty rate", "Crisis exposure")
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#E1E7E8", linewidth=.45)
    for cutoff in ax.lines:
        cutoff.set_path_effects([pe.Stroke(linewidth=1.25, foreground="white", alpha=.8), pe.Normal()])
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8.6)
    ax.yaxis.label.set_size(8.6)
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        if label.get_text() == "1":
            label.set_fontweight("bold")

    key = fig.add_axes([0, 0, 1, 17 / height])
    key.set(xlim=(0, width), ylim=(0, 17))
    key.set_axis_off()
    key.text(10, 8, "Neighbourhoods per cell", va="center", fontsize=8.1)
    for level, (left, label) in enumerate(zip([106, 132, 163, 201, 244], count_labels)):
        for band, palette in enumerate([grey, blue, orange]):
            key.add_patch(mpl.patches.Rectangle((left, 4.25 + 2.5 * band), 10, 2.5,
                                                 facecolor=palette[level], edgecolor="none"))
        key.text(left + 13, 8, label, va="center", fontsize=7.7)

    title = "Crisis exposure and published fuel poverty relative to local upper-quarter cut-offs"
    fig.savefig(output / f"{SUPPLEMENT}.pdf", metadata={"Title": title})
    fig.savefig(output / f"{SUPPLEMENT}.svg", metadata={"Title": title})
    fig.savefig(output / f"{SUPPLEMENT}.png", dpi=300)
    plt.close(fig)


def hidden_share_pairs(ax, breakdown):
    periods = [("2021", "2021 prices"), ("crisis", "2021–22\ncrisis"), ("2027", "2027 cap")]
    for row, (state, label) in zip([2, 1, 0], periods):
        rule = 100 * breakdown[f"{state}_exposure_vs_rule"]["hidden_share"]
        published = 100 * breakdown[f"{state}_exposure_vs_published"]["hidden_share"]
        ax.text(.005, row, label, transform=ax.get_yaxis_transform(),
                va="center", fontsize=7.3, linespacing=1.1, color=INK)
        ax.plot([rule, published], [row, row], color="#B5BFC2", lw=1.7, zorder=1)
        ax.scatter(rule, row, s=24, marker="s", facecolor="white", edgecolor=OFFICIAL_RULE,
                   lw=1.05, zorder=2)
        ax.scatter(published, row, s=32, color=HOTSPOT, edgecolor="white", lw=.5, zorder=2)
        for value, colour in [(rule, OFFICIAL_RULE), (published, HOTSPOT_TEXT)]:
            ax.annotate(f"{value:.1f}", (value, row), xytext=(0, 6), textcoords="offset points",
                        ha="center", va="bottom", color=colour, fontsize=7.4, fontweight="bold")
    ax.set(xlim=(0, 85), ylim=(-.48, 2.75),
           xlabel="Share of the most exposed quarter (%)")
    ax.axvline(75, color="#75858E", lw=.7, ls=(0, (3, 2.4)), zorder=0)
    ax.annotate("75% if unrelated", (75, 2.7), xytext=(-3, 0), textcoords="offset points",
                ha="right", va="top", fontsize=6.7, color="#4B626E")
    ax.set_xticks([0, 25, 50, 75])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    keys = [mpl.lines.Line2D([], [], ls="", marker="s", ms=4.8, markerfacecolor="white",
                             markeredgecolor=OFFICIAL_RULE, markeredgewidth=1.05),
            mpl.lines.Line2D([], [], ls="", marker="o", ms=5.3, color=HOTSPOT)]
    ax.legend(keys, ["Rule on study inputs", "Published rates"], ncol=2,
              loc="lower left", bbox_to_anchor=(0, 1.035), fontsize=6.9, borderaxespad=0,
              borderpad=0, handlelength=.85, handletextpad=.34, columnspacing=.85)


def label_hidden_share_regions(ax, regions, left_shift_fraction):
    # Each leader ends inside its region (British National Grid, km). Text is
    # placed in axes fractions around the coast so that the local colours stay visible.
    positions = {
        "North East": ((400, 590), (.621, .930), "left"),
        "North West": ((349, 515), (.367, .741), "right"),
        "Yorkshire and The Humber": ((501, 465), (.696, .755), "left"),
        "West Midlands": ((351, 294), (.345, .462), "right"),
        "East Midlands": ((500, 337), (.727, .591), "left"),
        "East of England": ((580, 267), (.775, .451), "left"),
        "London": ((543, 177), (.778, .294), "left"),
        "South East": ((514, 127), (.735, .112), "left"),
        "South West": ((258, 92), (.294, .166), "right"),
    }
    shares = 100 * regions.hidden / regions.high
    if set(shares.index) != set(positions) or not np.isfinite(shares).all():
        raise ValueError("The map requires a high-exposure denominator and label for each region.")
    extremes = {shares.idxmin(): "lowest", shares.idxmax(): "highest"}
    for region, ((east, north), (tx, ty), align) in positions.items():
        tx -= left_shift_fraction
        anchor = (1000 * east, 1000 * north)
        text_edge = tx - .014 if align == "left" else tx + .014
        leader = ax.annotate("", xy=anchor, xytext=(text_edge, ty), textcoords="axes fraction",
                             arrowprops=dict(arrowstyle="-", color="#687981", lw=.58,
                                             shrinkA=0, shrinkB=0), zorder=4)
        leader.arrow_patch.set_path_effects([pe.withStroke(linewidth=1.4, foreground="white", alpha=.9)])
        ax.plot(*anchor, marker="o", ms=2.3, ls="none", mfc="#495E67", mec="white", mew=.42, zorder=5)
        name = "Yorkshire and the Humber" if region == "Yorkshire and The Humber" else region
        value = f"{shares[region]:.1f}%"
        if region in extremes:
            value += f" ({extremes[region]})"
        ax.annotate(name, xy=(tx, ty), xycoords="axes fraction", xytext=(0, 3.85),
                    textcoords="offset points", ha=align, va="center", color=INK, fontsize=7.05, zorder=6)
        ax.annotate(value, xy=(tx, ty), xycoords="axes fraction", xytext=(0, -4.15),
                    textcoords="offset points", ha=align, va="center", fontsize=7.45, fontweight="bold",
                    color=HOTSPOT_TEXT if region in extremes else INK, zorder=6)


def hotspot_geography(ax, data):

    fig = ax.figure
    width, height = fig.get_size_inches() * 72
    slot = ax.get_subplotspec().get_position(fig)
    left, right = slot.x0 * width - 23, slot.x1 * width - 3
    bottom, top = slot.y0 * height - 2, slot.y1 * height + 13
    ax.set_position([left / width, bottom / height, (right - left) / width, (top - bottom) / height])

    summary = pd.read_csv(data / "derived/authority-summary.csv",
                          usecols=["ladcd", "region", "hidden", "high", "hidden_share"])
    outlines = gpd.read_file(data / "derived/authority-outlines.gpkg").to_crs(27700)
    # The full geographic lookup includes the Isles of Scilly, which have no assessable neighbourhoods.
    lookup = pd.read_parquet(data / "extension/neighbourhood-extension.parquet",
                             columns=["ladcd", "fuel_poverty_region"]).drop_duplicates()
    geo = outlines.merge(lookup.rename(columns={"fuel_poverty_region": "region"}), on="ladcd",
                         how="left", validate="one_to_one")
    geo = geo.merge(summary, on=["ladcd", "region"], how="left", validate="one_to_one").set_index("ladcd")
    if geo.region.isna().any() or geo.high.notna().sum() != len(summary):
        raise ValueError("Authority outlines, regions and exposure counts must match.")
    regions = geo.dissolve(by="region", aggfunc={"hidden": "sum", "high": "sum"})
    england = 100 * regions.hidden.sum() / regions.high.sum()
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "hotspot_share", ["#FFF6E3", "#F9DAB0", "#EFBB79", "#DB924B", "#B55E2A", "#823B20"])
    cmap.set_bad("#C8D1D5")
    norm = mpl.colors.Normalize(0, 100)
    geo.plot(ax=ax, color=cmap(norm(100 * geo.hidden_share.to_numpy())), edgecolor="white",
             linewidth=.18, aspect=None)
    # Adjacent authority polygons were simplified separately at 150 m. Close their
    # hairline seams for the regional outline only (175 m is <0.05 pt at this map size).
    region_outline = regions.geometry.buffer(175, join_style=2, mitre_limit=2).buffer(
        -175, join_style=2, mitre_limit=2).boundary
    region_outline.plot(ax=ax, color="#776D5D", linewidth=.48, aspect=None, zorder=2)

    cases = {"E06000023": ("a", -62, -21), "E08000003": ("b", 45, 46),
             "E08000012": ("c", -63, 19), "E08000025": ("d", -62, -26),
             "E08000029": ("e", 50, -32), "E09000033": ("f", -33, -36)}
    geo.loc[list(cases)].boundary.plot(ax=ax, color="#493C31", linewidth=.67, aspect=None, zorder=3)
    for code, (letter, dx, dy) in cases.items():
        point = geo.loc[code].geometry.representative_point()
        ax.annotate(letter, xy=(point.x, point.y), xytext=(point.x + dx * 1000, point.y + dy * 1000),
                    ha="center", va="center", fontsize=6.65, color=INK, zorder=7,
                    arrowprops=dict(arrowstyle="-", color="#5F5344", lw=.59, shrinkA=1.4, shrinkB=.6),
                    bbox=dict(boxstyle="circle,pad=.12", fc="white", ec="#645A4D", lw=.6))
    x0, y0, x1, y1 = geo.total_bounds
    ratio = (right - left) / (top - bottom)
    span_y = max(y1 - y0, (x1 - x0) / ratio) * 1.037
    # Shift the map and its regional callouts together within the fixed panel.
    left_shift_fraction = 30.0 / (right - left)  # Map offset in points, expressed as a fraction of the axes width.
    span_x = span_y * ratio
    cx = (x0 + x1) / 2 + left_shift_fraction * span_x
    cy = (y0 + y1) / 2
    ax.set(xlim=(cx - span_x / 2, cx + span_x / 2),
           ylim=(cy - span_y / 2, cy + span_y / 2), aspect="equal")
    ax.set_axis_off()
    label_hidden_share_regions(ax, regions, left_shift_fraction)

    # The national pooled share is marked on the same 0–100% scale as the authority fills.
    bar_left, bar_width = left + .42 * (right - left), .435 * (right - left)
    bar_bottom = slot.y0 * height - 16.2
    fig.text((bar_left - 9) / width, (bar_bottom + 2.2) / height,
             "Hidden share by local authority (%)", ha="right", va="center", fontsize=7.2)
    cax = fig.add_axes([bar_left / width, bar_bottom / height, bar_width / width, 4.3 / height])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal", ticks=[0, 50, 100])
    cb.outline.set_linewidth(.4)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cax.tick_params(length=2, pad=1.4, width=.45, labelsize=6.6)
    transform = cax.get_xaxis_transform()
    cax.plot(england, 1.25, transform=transform, marker="v", ms=4.2, ls="none",
             mfc=INK, mec="white", mew=.38, clip_on=False)
    cax.annotate(f"England {england:.1f}%", (england, 1.25), xycoords=transform,
                 xytext=(0, 3.15), textcoords="offset points", ha="center", va="bottom",
                 fontsize=7.05, fontweight="bold", color=INK)


def burden_threshold_profiles(slot, areas, reported_shares):
    """Empirical percent at or above each burden threshold, retaining all group members."""
    fig = slot.figure
    width, height = fig.get_size_inches() * 72
    box = slot.get_position()
    slot.set_axis_off()

    groups = [
        ("comparison", "Neither map", ~areas.reference_high & ~areas.official_high,
         "#687C85", (0, (1.1, 1.5)), .85),
        ("visible", "Both maps", areas.reference_high & areas.official_high,
         BOTH_MAPS, (0, (3, 1.55)), .87),
        ("hidden", "Hidden", areas.reference_hidden, "#B3620D", "-", 1.18),
    ]
    left, right = box.x0 * width - 3.4, box.x1 * width
    top, bottom = (1 - box.y1) * height + 5.5, (1 - box.y0) * height
    across = 12.5
    facet_width = (right - left - across) / 2
    facet_height = 37.0
    row_step = (bottom - top - facet_height) / 2

    handles = [mpl.lines.Line2D([], [], color=colour, ls=style, lw=weight, label=label,
                                marker="o" if key == "hidden" else None, ms=3.2,
                                markeredgecolor="white", markeredgewidth=.4)
               for key, label, _, colour, style, weight in reversed(groups)]
    fig.legend(handles=handles, loc="center left", ncol=3, frameon=False, fontsize=6.8,
               bbox_to_anchor=(box.x0 - 24 / width, box.y1 + 11.8 / height),
               bbox_transform=fig.transFigure, borderpad=0, borderaxespad=0,
               handlelength=1.4, handletextpad=.32, columnspacing=.96)
    fig.text((left + right) / (2 * width), box.y0 - 16.5 / height,
             "Burden threshold (% of lower-end income)", ha="center", va="center", fontsize=7.15)

    for index, (state, tariff) in enumerate(THRESHOLD_TARIFFS):
        row, column = divmod(index, 2)
        x0 = left + column * (facet_width + across)
        y0 = top + row * row_step
        ax = fig.add_axes([x0 / width, 1 - (y0 + facet_height) / height,
                           facet_width / width, facet_height / height])
        ax.set(xscale="log", xlim=(4, 60), ylim=(-3, 105))
        ax.set_xticks([5, 10, 20, 40])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_yticks([0, 50, 100], labels=["0%", "50%", "100%"])
        ax.tick_params(length=1.9, width=.43, pad=1.35, labelsize=6.4,
                       labelbottom=row == 2, labelleft=column == 0)
        ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.spines[["top", "right"]].set_visible(False)
        for edge in ("left", "bottom"):
            ax.spines[edge].set_linewidth(.55)
        ax.axhline(50, color="#E2E8E9", lw=.5, zorder=.5)
        ax.axvline(10, color="#89999D", ls=(0, (2.1, 1.8)), lw=.66, zorder=.8)
        fig.text(x0 / width, 1 - (y0 - 5.75) / height, tariff, fontsize=6.95,
                 fontweight="bold", ha="left", va="center")

        for key, _, members, colour, style, weight in groups:
            burdens = np.sort(100 * areas.loc[members, "p90_" + state].to_numpy())
            if not len(burdens) or not np.isfinite(burdens).all():
                raise ValueError(f"Incomplete mean burdens for {key} at {state}.")
            # Each step uses the full denominator. side="left" includes ties at the cut-off.
            thresholds = np.unique(np.r_[4., burdens[(burdens > 4) & (burdens < 60)], 10., 60.])
            exceedance = 100 * (len(burdens) - np.searchsorted(burdens, thresholds, side="left")) / len(burdens)
            ax.step(thresholds, exceedance, where="pre", color=colour, ls=style, lw=weight)
            at_ten = exceedance[np.searchsorted(thresholds, 10)]
            if not np.isclose(at_ten, 100 * reported_shares[key][state], rtol=0, atol=1e-8):
                raise ValueError(f"The 10% crossing for {key} at {state} disagrees with the source table.")
            if key == "hidden":
                ax.plot(10, at_ten, marker="o", ls="none", ms=3.6, mfc=colour,
                        mec="white", mew=.48, zorder=5)
                label = "100%" if at_ten == 100 else f"{at_ten:.1f}%"
                fig.text((x0 + facet_width) / width, 1 - (y0 - 5.75) / height, label,
                         ha="right", va="center", color=HOTSPOT_TEXT, fontweight="bold", fontsize=6.9)


def draw_figures(data, summaries, output, supplement_only=False):
    areas, ranks = hotspot_rankings(data)
    breakdown = json.loads((summaries / "v1_results.json").read_text(encoding="utf-8"))["hidden_breakdown"]
    high, official = ranks.fpar90.ge(1), ranks.official_fuel_poverty_rate.ge(1)
    if not (high.equals(areas.reference_high) and official.equals(areas.official_high)
            and (high & ~official).equals(areas.reference_hidden)):
        raise ValueError("Local cut-offs and stored hotspot classifications disagree.")
    crisis = breakdown["crisis_exposure_vs_published"]
    if (int(high.sum()), int((high & ~official).sum())) != (crisis["high"], crisis["hidden"]):
        raise ValueError("The published-rate pair and the neighbourhood classifications disagree.")
    output.mkdir(parents=True, exist_ok=True)

    with mpl.rc_context(STYLE):
        draw_official_ranks(areas, ranks, output)
        if supplement_only:
            return

        fig = plt.figure(figsize=(183 / 25.4, 152 / 25.4))
        width, height = fig.get_size_inches() * 72
        def panel_heading(x, top, letter, title):
            fig.text(x / width, 1 - top / height, letter, fontsize=11, fontweight="bold", va="center")
            fig.text((x + 14) / width, 1 - top / height, title, fontsize=9.1, fontweight="bold", va="center")

        panel_heading(5, 10, "a", "Crisis hotspots under the 2027 cap")
        panel_heading(280, 10, "b", "Hotspots outside the fuel-poverty top quarter")
        panel_heading(5, 216, "c", "Geography of hidden hotspots")
        panel_heading(280, 216, "d", "Share reaching each burden threshold")

        a = fig.add_axes([58 / width, 1 - 178 / height, 174 / width, 145 / height])
        draw_crisis_ranks(a, areas, ranks)
        fig.text(58 / width, 1 - 24 / height, "Outside the official top quarter", fontsize=7.3,
                 color="#425B67", va="center")
        b = fig.add_axes([286 / width, 1 - 178 / height, (width - 298) / width, 145 / height])
        hidden_share_pairs(b, breakdown)

        map_slot = fig.add_gridspec(1, 1, left=29 / width, right=298 / width,
                                    bottom=31 / height, top=1 - 248 / height)
        threshold_slot = fig.add_gridspec(1, 1, left=317 / width, right=1 - 7 / width,
                                          bottom=31 / height, top=1 - 244 / height)
        hotspot_geography(fig.add_subplot(map_slot[0, 0]), data)
        burden_threshold_profiles(fig.add_subplot(threshold_slot[0, 0]), areas, breakdown["areas_at_10pct"])
        title = "Crisis hotspots, fuel-poverty rankings and the 2027 price cap"
        fig.savefig(output / f"{MAIN}.pdf", metadata={"Title": title})
        fig.savefig(output / f"{MAIN}.svg")
        fig.savefig(output / f"{MAIN}.png", dpi=300)
        plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=HERE.parent / "data")
    parser.add_argument("--summaries", type=Path, default=HERE.parent / "data/summaries")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "outputs/england")
    parser.add_argument("--supplement-only", action="store_true", help="draw Supplementary Figure 1 alone")
    args = parser.parse_args()
    draw_figures(args.release, args.summaries, args.output, args.supplement_only)
