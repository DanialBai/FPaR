"""Draw main Figures 1–4 from the restated English data and the vector threshold panel."""
import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from PIL import Image

DATA, OUT, OLD, NEW = (Path(p) for p in sys.argv[1:5])
NEW.mkdir(parents=True, exist_ok=True)
R = json.loads((OUT / "v1_results.json").read_text(encoding="utf-8"))

GREY, LIGHT, DARK = "#8C8C8C", "#E6E6E6", "#222222"
ORANGE, PALE_ORANGE, BLUE, GREEN = "#E69F00", "#F7DDAF", "#0072B2", "#009E73"
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8.2, "axes.labelsize": 7.8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.linewidth": 0.65, "axes.edgecolor": DARK, "pdf.fonttype": 42,
    "lines.linewidth": 1.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False})


# Figure 1 uses one drawing grid so the price plane, complete tariffs and both
# heating-system measures have identical plotting rectangles.
TARIFF_COLOURS = {
    "S0": "#77848B", "S3": "#C15B26", "S4": "#8976A0",
    "S6c": "#59A5BF", "S7": "#086C99",
}
SYSTEM_STATES = {"S0": "2021", "S3": "Late 2022, unmitigated", "S7": "2027 cap"}


def price_plane(ax, states, surface):
    gas = surface.index.to_numpy(dtype=float)
    electricity = surface.columns.to_numpy(dtype=float)
    reach = 100 * surface.to_numpy(dtype=float)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "burden", ["#F0F5F4", "#C8DCDB", "#8AB4B9", "#4E8794", "#215368", "#123649"]
    )
    field = ax.pcolormesh(electricity, gas, reach, shading="gouraud", cmap=cmap,
                          vmin=0, vmax=100)
    levels = [25, 50, 75]
    contours = ax.contour(electricity, gas, reach, levels=levels, colors="white", linewidths=.8)
    # Label the contours on the right, away from the dated price states.
    label_positions = []
    for level, x_value in zip(levels, [2.32, 2.76, 2.80]):
        column = [np.interp(x_value, electricity, row) for row in reach]
        label_positions.append((x_value, np.interp(level, column, gas)))
    contour_text = ax.clabel(contours, fmt="%d%%", manual=label_positions,
                             inline_spacing=2, fontsize=6.7)
    for label in contour_text:
        label.set_color("white" if label.get_text() == "75%" else "#1A3743")

    path = [states[key] for key in ("S0", "S1", "S2", "S3")]
    crisis, = ax.plot([s["electricity"] for s in path], [s["gas"] for s in path],
                      color="#263943", lw=1.15, zorder=3)
    diagonal, = ax.plot([1, 3], [1, 3], color="#4C616A", lw=.85,
                        ls=(0, (4, 2.6)), zorder=2)
    for line in (crisis, diagonal):
        line.set_path_effects([pe.Stroke(linewidth=line.get_linewidth() + 1.1, foreground="white"),
                               pe.Normal()])

    # Text positions use axes fractions; marker positions always come from the tariffs.
    annotations = {
        "S0": ("2021", (.166, .052), "left", "o"),
        "S3": ("Late 2022, unmitigated", (.783, .932), "right", "s"),
        "S4": ("2022 guarantee", (.070, .543), "left", "D"),
        "S6c": ("Mid-2026", (.013, .309), "left", "v"),
        "S7": ("2027 cap", (.070, .760), "left", "^"),
    }
    for key, (name, text_position, align, marker) in annotations.items():
        x, y = states[key]["electricity"], states[key]["gas"]
        symbol_size = 36 if key == "S7" else 27
        ax.scatter(x, y, s=symbol_size, marker=marker, facecolor=TARIFF_COLOURS[key],
                   edgecolor="#23343D", linewidth=.65, zorder=5, clip_on=False,
                   path_effects=[pe.withStroke(linewidth=2.15, foreground="white")])
        ax.annotate(name, xy=(x, y), xytext=text_position, textcoords="axes fraction",
                    ha=align, va="center", fontsize=6.9, zorder=4, annotation_clip=False,
                    color="#07577A" if key == "S7" else "#23343D",
                    fontweight="bold" if key == "S7" else "normal",
                    bbox=dict(boxstyle="round,pad=.18,rounding_size=.14",
                              facecolor="white", edgecolor="none", alpha=.97),
                    arrowprops=dict(arrowstyle="-", lw=.68, shrinkA=1.2, shrinkB=3.3,
                                    color="#F3F8F8" if key in ("S3", "S4", "S7") else "#435961"))
    ax.set(xlim=(electricity[0], electricity[-1]), ylim=(gas[0], gas[-1]),
           xlabel="Electricity unit price (2021 = 1)", ylabel="Gas unit price (2021 = 1)")
    ax.set_xticks([1, 1.5, 2, 2.5, 3], ["1", "1.5", "2", "2.5", "3"])
    ax.set_yticks([1, 2, 3, 4])
    return field, crisis, diagonal


def heating_system_bars(ax, systems, metric, maximum):
    categories = {"not_electric": "Gas-heated", "direct_or_other": "Direct electric",
                  "storage": "Storage heaters", "heat_pump": "Heat pumps"}
    centres = np.arange(len(categories))
    for offset, state in zip((-.245, 0, .245), SYSTEM_STATES):
        percentages = [100 * systems[key][f"{metric}_{state}"] for key in categories]
        bars = ax.bar(centres + offset, percentages, width=.225, color=TARIFF_COLOURS[state],
                      linewidth=0, zorder=2)
        ax.bar_label(bars, labels=[f"{value:.0f}" for value in percentages],
                     padding=1.8, fontsize=6.6, color="#263943")
    ax.set_xticks(centres, [f"{label}\n{systems[key]['properties'] / 1e6:.1f} million"
                            for key, label in categories.items()])
    ax.set(xlim=(-.52, len(categories) - .48), ylim=(0, maximum))
    ax.set_yticks(np.linspace(0, maximum, 5))


def figure_one():
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 7.4, "axes.labelsize": 7.5, "axes.labelpad": 3,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": .65,
                         "axes.edgecolor": "#61727B", "text.color": "#1E303A",
                         "axes.labelcolor": "#23343D", "xtick.color": "#30434A",
                         "ytick.color": "#30434A", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(183 / 25.4, 137 / 25.4), facecolor="white")
        width, height = fig.get_size_inches() * 72
        grid = fig.add_gridspec(2, 2, left=.060, right=.985, bottom=.081, top=.885,
                                wspace=.20, hspace=.64)
        plane, tariff, reach, probability = [fig.add_subplot(grid[row, col])
                                             for row in range(2) for col in range(2)]
        for ax in (plane, tariff, reach, probability):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(pad=2.7, length=2.5, width=.65)
        for ax in (tariff, reach, probability):
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="both", length=0)
            ax.tick_params(axis="x", pad=4)
            ax.yaxis.grid(True, color="#DFE5E7", lw=.55)
            ax.set_axisbelow(True)

        surface = pd.read_csv(OUT / "price_surface_england.csv", index_col=0)
        field, crisis, diagonal = price_plane(plane, R["states"], surface)
        period_labels = {"S0": "S0 · 2021\nApr–Sep\nreference", "S3": "S3 · 2022\nOct–Dec\nunmitigated",
                         "S4": "S4 · 2022\nOct–Dec\nguarantee", "S6c": "S6c · 2026\nJul–Sep",
                         "S7": "S7 · 2027\nJan–Mar\nannounced"}
        values = [100 * R["national"][s]["reach"] for s in period_labels]
        bars = tariff.bar(np.arange(len(values)), values, width=.58,
                          color=[TARIFF_COLOURS[s] for s in period_labels], linewidth=0)
        tariff.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=3,
                         color="#23343D", fontsize=7.4, fontweight="bold")
        tariff.set_xticks(range(len(values)), period_labels.values(), fontsize=6.9, linespacing=1.13)
        tariff.set(xlim=(-.52, len(values) - .48), ylim=(0, 100))
        tariff.set_yticks([0, 25, 50, 75, 100])

        heating_system_bars(reach, R["by_electric_system"], "reach", 100)
        heating_system_bars(probability, R["by_electric_system"], "probability", 60)
        for ax, letter, title, above in [
                (plane, "a", "Gas and electricity price shocks", 32),
                (tariff, "b", "High burden under complete tariffs", 32),
                (reach, "c", "High burden by heating system", 27)]:
            box = ax.get_position()
            fig.text(box.x0 - 28 / width, box.y1 + above / height, letter,
                     va="baseline", fontsize=11, fontweight="bold")
            fig.text(box.x0 - 14 / width, box.y1 + above / height, title,
                     va="baseline", fontsize=9.0, fontweight="bold")
        for ax, title, above in [
                (reach, "Homes at high burden for a lower-income household (%)", 7),
                (probability, "Mean probability of high burden across local incomes (%)", 7)]:
            box = ax.get_position()
            fig.text(box.x0, box.y1 + above / height, title, va="baseline",
                     fontsize=7.5, color="#344A55")

        box = plane.get_position()
        for upper in (plane, tariff):
            upper_box = upper.get_position()
            fig.text(upper_box.x0, upper_box.y1 + 15 / height, "Homes at high burden (%)",
                     va="center", fontsize=7.3, color="#344A55")
        cax = fig.add_axes([box.x0 + 99 / width, box.y1 + 15 / height,
                            box.width - 103 / width, 4.2 / height])
        cb = fig.colorbar(field, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")
        cb.outline.set_linewidth(.4)
        cb.ax.tick_params(length=1.7, width=.45, pad=1, labelsize=6.4)
        fig.legend([crisis, diagonal], ["2021–22 crisis path", "Equal rise in both prices"],
                   loc="upper left", bbox_to_anchor=(box.x0, box.y0 - 26.5 / height),
                   ncol=2, handlelength=2.1, handletextpad=.55, columnspacing=1.55,
                   frameon=False, borderaxespad=0, borderpad=0, fontsize=6.9)

        legend_patches = [mpl.patches.Patch(facecolor=TARIFF_COLOURS[s]) for s in SYSTEM_STATES]
        fig.legend(legend_patches, list(SYSTEM_STATES.values()), loc="center right",
                   bbox_to_anchor=(probability.get_position().x1, reach.get_position().y1 + 29 / height),
                   ncol=3, handlelength=1.0, handleheight=.8, handletextpad=.4,
                   columnspacing=1.35, frameon=False, borderaxespad=0, borderpad=0, fontsize=7.2)

        name = "fig_v1_01_2027_shock"
        fig.savefig(NEW / f"{name}.pdf", metadata={"Title": "The 2027 price cap and household heating burdens"})
        fig.savefig(OUT / f"{name}.png", dpi=300)
        plt.close(fig)


# Figure 2. Local upper-quarter comparisons, geography and threshold crossings.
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


def hotspot_rankings():
    columns = ["lsoa21cd", "ladcd", "assessable", "fpar90", "official_fuel_poverty_rate",
               "reference_high", "reference_hidden"]
    columns += ["p90_" + state for state, _ in THRESHOLD_TARIFFS if state != "S7"]
    areas = pd.read_parquet(DATA / "primary/neighbourhood-aggregates.parquet", columns=columns)
    cap = pd.read_parquet(DATA / "extension/neighbourhood-extension.parquet",
                          columns=["lsoa21cd", "p90_S7"])
    official = pd.read_csv(DATA / "derived/official-rule-neighbourhoods.csv",
                           usecols=["lsoa21cd", "official_high"])
    areas = areas.loc[areas["assessable"]].merge(cap, on="lsoa21cd", how="left", validate="one_to_one")
    areas = areas.merge(official, on="lsoa21cd", how="left", validate="one_to_one")
    measures = ["fpar90", "p90_S7", "official_fuel_poverty_rate"]
    if areas[[*measures, "official_high"]].isna().any().any():
        raise ValueError("A matched exposure and official rate are required for every assessable area.")
    ranks = areas[measures] / areas.groupby("ladcd")[measures].transform("quantile", q=.75)
    if not np.isfinite(ranks).all().all() or (ranks <= 0).any().any():
        raise ValueError("The relative exposures on the logarithmic axes must be finite and positive.")
    return areas, ranks


def rank_diagrams(crisis_cap, crisis_official, areas, ranks):
    high = areas["reference_high"].astype(bool)
    hidden = areas["reference_hidden"].astype(bool)
    official = areas["official_high"].astype(bool)
    cap_hidden = ranks["p90_S7"].ge(1) & ~official

    def points(ax, x, y, members, colour, size=2.5, alpha=.62, marker="o", hollow=False):
        ax.scatter(ranks.loc[members, x], ranks.loc[members, y], s=size, marker=marker,
                   facecolors="none" if hollow else colour, edgecolors=colour if hollow else "none",
                   linewidths=.4 if hollow else 0, alpha=alpha, rasterized=True, zorder=2)

    points(crisis_cap, "fpar90", "p90_S7", ~official & ~hidden & ~cap_hidden, "#A5B0B4")
    points(crisis_cap, "fpar90", "p90_S7", hidden & cap_hidden, HOTSPOT)
    points(crisis_cap, "fpar90", "p90_S7", hidden & ~cap_hidden, "#82480F", 6, .82, hollow=True)
    points(crisis_cap, "fpar90", "p90_S7", ~hidden & cap_hidden, NEW_HOTSPOT, 7, .82, marker="^")
    points(crisis_official, "official_fuel_poverty_rate", "fpar90", ~high, "#A5B0B4", 2, .38)
    points(crisis_official, "official_fuel_poverty_rate", "fpar90", high & official, BOTH_MAPS)
    points(crisis_official, "official_fuel_poverty_rate", "fpar90", hidden, HOTSPOT)

    y_limits = (min(.19, .95 * ranks[["fpar90", "p90_S7"]].min().min()),
                max(15, 1.05 * ranks[["fpar90", "p90_S7"]].max().max()))
    official_ratios = ranks["official_fuel_poverty_rate"]
    official_limits = (min(.14, .95 * official_ratios.min()), max(3.5, 1.05 * official_ratios.max()))
    for ax, x_limits, x_label, y_label in [
            (crisis_cap, y_limits, "Crisis exposure", "Burden under the 2027 cap"),
            (crisis_official, official_limits, "Official fuel poverty", "Crisis exposure")]:
        ax.set(xscale="log", yscale="log", xlim=x_limits, ylim=y_limits,
               xlabel=x_label + " ÷ local cut-off", ylabel=y_label + " ÷ local cut-off")
        for axis, (lo, hi) in [(ax.xaxis, x_limits), (ax.yaxis, y_limits)]:
            ticks = 2.0 ** np.arange(np.ceil(np.log2(lo)), np.floor(np.log2(hi)) + 1)
            axis.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.axvline(1, color="#4B5C64", lw=.67, ls=(0, (3, 2.4)), zorder=3)
        ax.axhline(1, color="#4B5C64", lw=.67, ls=(0, (3, 2.4)), zorder=3)

    # Keep the long y label inside the exported page at the manuscript width.
    crisis_cap.yaxis.labelpad = 1.0
    crisis_cap.tick_params(axis="y", pad=2.0)

    def count_label(ax, x, y, label, mask, colour, align="left", valign="top"):
        ax.text(x, y, f"{label}\n{mask.sum():,}", transform=ax.transAxes,
                ha=align, va=valign, fontsize=7, color=colour, fontweight="bold",
                linespacing=1.12, zorder=4)

    count_label(crisis_cap, .035, .96, "New", cap_hidden & ~hidden, NEW_HOTSPOT)
    count_label(crisis_cap, .47, .96, "Both periods", hidden & cap_hidden, HOTSPOT_TEXT)
    count_label(crisis_cap, .965, .04, "Dropped", hidden & ~cap_hidden, "#82480F", "right", "bottom")
    count_label(crisis_official, .035, .978, "Hidden", hidden, HOTSPOT_TEXT)
    count_label(crisis_official, .965, .978, "Both maps", high & official, BOTH_MAPS, "right")
    count_label(crisis_official, .035, .028, "Neither map", ~high & ~official, "#51636C", valign="bottom")
    count_label(crisis_official, .965, .028, "Official only", ~high & official, "#51636C", "right", "bottom")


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
           xlabel="Most exposed areas outside\nthe official top quarter (%)")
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


def label_hidden_share_regions(ax, regions):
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


def hotspot_geography(ax):
    import geopandas as gpd

    fig = ax.figure
    width, height = fig.get_size_inches() * 72
    slot = ax.get_subplotspec().get_position(fig)
    left, right = slot.x0 * width - 23, slot.x1 * width - 3
    bottom, top = slot.y0 * height - 2, slot.y1 * height + 13
    ax.set_position([left / width, bottom / height, (right - left) / width, (top - bottom) / height])

    summary = pd.read_csv(DATA / "derived/authority-summary.csv",
                          usecols=["ladcd", "region", "hidden", "high", "hidden_share"])
    outlines = gpd.read_file(DATA / "derived/authority-outlines.gpkg").to_crs(27700)
    # The full geographic lookup includes the Isles of Scilly, which have no assessable neighbourhoods.
    lookup = pd.read_parquet(DATA / "extension/neighbourhood-extension.parquet",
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

    cases = {"E06000023": ("b", -62, -21), "E08000003": ("c", 45, 46),
             "E08000012": ("d", -63, 19), "E08000025": ("e", -62, -26),
             "E08000029": ("f", 50, -32), "E09000033": ("g", -33, -36)}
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
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.set(xlim=(cx - span_y * ratio / 2, cx + span_y * ratio / 2),
           ylim=(cy - span_y / 2, cy + span_y / 2), aspect="equal")
    ax.set_axis_off()
    label_hidden_share_regions(ax, regions)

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


def figure_two():
    areas, ranks = hotspot_rankings()
    breakdown = R["hidden_breakdown"]
    with mpl.rc_context({"font.family": "Arial", "font.size": 7.4, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#51636C", "axes.labelsize": 7.4,
                         "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 6.9,
                         "ytick.labelsize": 6.9, "axes.linewidth": .6, "axes.labelpad": 3.8,
                         "pdf.fonttype": 42, "pdf.compression": 6}):
        fig = plt.figure(figsize=(183 / 25.4, 159 / 25.4))
        width, height = fig.get_size_inches() * 72
        grid = fig.add_gridspec(2, 3, left=30 / width, right=1 - 6 / width,
                                bottom=32 / height, top=1 - 42 / height, wspace=.23, hspace=.54)
        a, b, c = [fig.add_subplot(grid[0, col]) for col in range(3)]
        local_map, e = fig.add_subplot(grid[1, :2]), fig.add_subplot(grid[1, 2])
        for ax in [a, b, c, local_map, e]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=2.5, width=.6, pad=2.6)
        rank_diagrams(a, b, areas, ranks)
        hidden_share_pairs(c, breakdown)
        hotspot_geography(local_map)
        burden_threshold_profiles(e, areas, breakdown["areas_at_10pct"])

        for ax, letter, title in [(a, "a", "2022 map against the 2027 cap"),
                                  (b, "b", "Crisis and official hotspots"),
                                  (c, "c", "Hidden share by comparison"),
                                  (local_map, "d", "Geography of hidden hotspots"),
                                  (e, "e", "Share reaching each threshold")]:
            pos = ax.get_subplotspec().get_position(fig)
            fig.text(pos.x0 - 26 / width, pos.y1 + 26 / height, letter,
                     va="baseline", fontweight="bold", fontsize=11)
            fig.text(pos.x0 - 12 / width, pos.y1 + 26 / height, title,
                     va="baseline", fontweight="bold", fontsize=8.8)
        for ax, label in [(a, "Outside the official top quarter"), (b, "All assessable neighbourhoods")]:
            pos = ax.get_position()
            fig.text(pos.x0, pos.y1 + 10 / height, label, va="center", fontsize=7.3, color="#425B67")

        name = "fig_v1_02_hidden_map"
        fig.savefig(NEW / f"{name}.pdf", dpi=520,
                    metadata={"Title": "Crisis hotspots, official fuel poverty and the 2027 price cap"})
        fig.savefig(OUT / f"{name}.png", dpi=300)
        plt.close(fig)



# Figure 3 compares authority-level turnover with neighbourhood membership and profiles.
TRANSITIONS = {
    "retained": ("Retained", "o", HOTSPOT, HOTSPOT),
    "entering": ("Entering", "^", NEW_HOTSPOT, NEW_HOTSPOT),
    "exiting": ("Exiting", "o", "#9E601D", "white"),
    "below_both": ("Comparison", "D", "#72848B", "#72848B"),
}
PROFILE_MEASURES = [
    ("electric_heating", "Electric heating (%)", 100),
    ("flats", "Flats (%)", 100),
    ("built_after_1990", "Built after 1990 (%)", 100),
    ("low_efficiency", "EPC E–G (%)", 100),
    ("private_renting", "Private renting (%)", 100),
    ("income_p10", "Lower-end income (£k/yr)", .001),
    ("increment_gas_common", "Gas increment (£/yr)", 1),
    ("increment_electricity_common", "Electricity increment (£/yr)", 1),
]


def transition_data():
    cols = ["lsoa21cd", "ladcd", "assessable", "official_fuel_poverty_rate", "fpar90",
            "reference_hidden", "p90_gas_3x", "gas_3x_hidden", "p90_electricity_3x",
            "electricity_3x_hidden", "electric_heating_share", "flat_share", "core_properties", "income_p10"]
    primary = pd.read_parquet(DATA / "primary/neighbourhood-aggregates.parquet", columns=cols)
    areas = primary.loc[primary.assessable].copy()
    measures = ["official_fuel_poverty_rate", "fpar90", "p90_gas_3x", "p90_electricity_3x"]
    cuts = areas.groupby("ladcd")[measures].transform("quantile", q=.75)
    ratios = areas[measures] / cuts
    if not np.isfinite(ratios).all().all() or (ratios <= 0).any().any():
        raise ValueError("The within-authority ratios must be finite and positive.")
    below = areas.loc[ratios.official_fuel_poverty_rate < 1].copy()
    below["crisis_ratio"] = ratios.loc[below.index, "fpar90"]
    for state in ["gas_3x", "electricity_3x"]:
        stressed = below[state + "_hidden"].astype(bool)
        crisis = below["reference_hidden"].astype(bool)
        below[state + "_ratio"] = ratios.loc[below.index, "p90_" + state]
        below[state + "_membership"] = np.select(
            [crisis & stressed, ~crisis & stressed, crisis & ~stressed],
            ["retained", "entering", "exiting"], default="below_both")

    stats = pd.read_csv(DATA / "derived/electricity-transition-profiles.csv")
    return below, stats.set_index(["variable", "group"])


def turnover_curve_and_states(ax, fig):
    curve = pd.read_csv(OUT / "turnover_2021_basis.csv").sort_values("rho")
    central = ax.fill_between(curve.rho, 100 * curve.q25, 100 * curve.q75, color="#D9E2E6", lw=0)
    # The original envelope includes the primary specification and the three sensitivity analyses.
    specifications = curve[["mean", "appliances", "rating", "rating_appliances"]]
    checks = ax.fill_between(curve.rho, 100 * specifications.min(axis=1), 100 * specifications.max(axis=1),
                             color="#EBC899", lw=0)
    mean, = ax.plot(curve.rho, 100 * curve["mean"], color=INK, lw=1.45, zorder=3)
    ax.axvline(1, color="#73858C", lw=.65, ls=(0, (3, 2.5)), zorder=1)
    ax.set(xscale="log", xlim=(.25, 4), ylim=(-1.6, 40),
           xlabel="Electricity price multiplier ÷ gas price multiplier",
           ylabel="Most exposed quarter replaced (%)")
    ax.set_xticks([.25, .5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.minorticks_off()
    for position, label in [(.25, "Gas-led"), (.75, "Electricity-led")]:
        ax.annotate(label, (position, 1), xycoords="axes fraction", xytext=(0, 4.5),
                    textcoords="offset points", va="bottom", ha="center", fontsize=7.1, color="#4C636E")

    # Locations of the six text labels are in axes fractions. Markers always use the actual estimates.
    equal_label = f"Both fuels\n×{R['states']['S7']['gas']:.2f}"
    cases = [
        ("gas_only_x3", "Gas only ×3", "s", INK, (.025, .73), "left", "bottom", (.44, 0)),
        ("2027_cap_S7", "2027 cap", "^", ORANGE, (.220, .176), "right", "top", (1, 1)),
        ("2022_unmitigated_S3", "Late 2022,\nunmitigated", "o", "white", (.316, .550), "center", "bottom", (.18, 0)),
        ("electricity_catches_gas", equal_label, "o", "white", (.480, .399), "right", "bottom", (.95, 0)),
        ("gas_at_2021_electricity_2027", "Gas at 2021,\nelectricity at 2027", "s", GREEN, (.710, .195), "left", "top", (0, 1)),
        ("electricity_only_x3", "Electricity only ×3", "*", GREEN, (.903, .830), "right", "bottom", (.96, 0)),
    ]
    for state, label, marker, fill, position, ha, va, leader_anchor in cases:
        estimate = R["turnover_2021"][state]
        x, y = estimate["rho"], 100 * estimate["mean"]
        ax.plot(x, y, marker=marker, markersize=7.2 if marker == "*" else 5.2,
                markerfacecolor=fill, markeredgecolor=INK, markeredgewidth=.7, linestyle="none", zorder=5)
        ax.annotate(f"{label}\n{y:.1f}%", (x, y), xytext=position, textcoords="axes fraction",
                    ha=ha, va=va, linespacing=1.04, fontsize=7.25, color=INK,
                    arrowprops=dict(arrowstyle="-", color="#72828A", lw=.62, shrinkA=2.5,
                                    shrinkB=3.4, relpos=leader_anchor),
                    zorder=4)

    box = ax.get_position()
    fig.legend([mean, central, checks], ["Mean", "Middle half of authorities", "Primary + three checks"],
               loc="center", bbox_to_anchor=((box.x0 + box.x1) / 2,
                                            box.y0 - 34 / (72 * fig.get_figheight())),
               ncol=3, frameon=False, handlelength=1.1, columnspacing=.9, handletextpad=.4,
               borderpad=0, borderaxespad=0, fontsize=6.85)


def stress_membership(ax, data, state, x_limits, y_limits):
    member = data[state + "_membership"]
    sizes = {"below_both": 1.9, "retained": 2.8, "exiting": 4.5, "entering": 5.0}
    for group in ["below_both", "retained", "exiting", "entering"]:
        rows = data.loc[member.eq(group)]
        _, marker, edge, fill = TRANSITIONS[group]
        hollow = group == "exiting"
        ax.scatter(rows["crisis_ratio"], rows[state + "_ratio"], s=sizes[group], marker=marker,
                   facecolors="none" if hollow else ("#A5B0B4" if group == "below_both" else fill),
                   edgecolors=edge if hollow else "none", linewidths=.43 if hollow else 0,
                   alpha=.44 if group == "below_both" else .74, rasterized=True, zorder=2)
    ax.set(xscale="log", yscale="log", xlim=x_limits, ylim=y_limits)
    ax.set_xticks([.25, .5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    ax.set_yticks([.25, 1, 4, 16], ["0.25", "1", "4", "16"])
    ax.minorticks_off()
    for line in [ax.axvline(1), ax.axhline(1)]:
        line.set(color="#586B74", linewidth=.66, linestyle=(0, (3, 2.5)), zorder=3)
    counts = member.value_counts()
    for group, x, y, colour, va, ha in [
            ("entering", .028, .97, NEW_HOTSPOT, "top", "left"),
            ("retained", .53, .97, HOTSPOT_TEXT, "top", "left"),
            ("exiting", .97, .045, "#85501C", "bottom", "right")]:
        ax.text(x, y, f"{TRANSITIONS[group][0]}\n{counts[group]:,}", transform=ax.transAxes,
                ha=ha, va=va, fontsize=7.25, fontweight="bold", linespacing=1.08, color=colour)


def transition_profiles(fig, spec, stats, spacing):
    grid = spec.subgridspec(2, 4, wspace=spacing, hspace=.70)
    upper = stats["high"].groupby(level="variable").max()
    share_axes = [key for key, _, scale in PROFILE_MEASURES if scale == 100]
    share_limit = 10 * np.ceil(100 * upper[share_axes].max() / 10)
    income_limit = 2 * np.ceil(.001 * upper["income_p10"] / 2)
    cost_limit = 200 * np.ceil(upper[["increment_gas_common", "increment_electricity_common"]].max() / 200)
    for index, (variable, title, scale) in enumerate(PROFILE_MEASURES):
        ax = fig.add_subplot(grid[index // 4, index % 4])
        for row, (group, (_, marker, edge, fill)) in enumerate(TRANSITIONS.items()):
            mean, low, high = scale * stats.loc[(variable, group), ["mean", "low", "high"]].to_numpy(float)
            ax.hlines(row, low, high, color=edge, lw=1.05, zorder=2)
            ax.vlines([low, high], row - .135, row + .135, color=edge, lw=.64, zorder=2)
            ax.plot(mean, row, marker=marker, markersize=3.6, markeredgewidth=.72,
                    markerfacecolor=fill, markeredgecolor=edge, ls="none", zorder=3)
        if scale == 100:
            limit = share_limit
        elif variable == "income_p10":
            limit = income_limit
        else:
            limit = cost_limit
        ticks = [0, limit / 2, limit]
        ax.set(xlim=(0, limit), ylim=(3.5, -.5))
        ax.set_xticks(ticks, [f"{v:,.0f}" for v in ticks])
        ax.set_yticks(range(4), [row[0] for row in TRANSITIONS.values()] if index % 4 == 0 else [])
        ax.set_title(title, fontsize=7.1, fontweight="bold", color=INK, pad=3)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#87989E")
        ax.tick_params(axis="x", labelsize=6.6, pad=2, length=2, width=.5)
        ax.tick_params(axis="y", labelsize=6.7, pad=3.2, length=0)
        ax.yaxis.grid(color="#E2E8EA", lw=.48)
        ax.set_axisbelow(True)

    handles, labels = [], []
    for group, (label, marker, edge, fill) in TRANSITIONS.items():
        handles.append(mpl.lines.Line2D([], [], marker=marker, markerfacecolor=fill, markeredgecolor=edge,
                                        markersize=4.6, markeredgewidth=.75, ls="none"))
        labels.append(f"{label} ({stats.loc[('electric_heating', group), 'n']:,.0f})")
    box = spec.get_position(fig)
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(box.x1, box.y1 + 21.5 / (72 * fig.get_figheight())),
               ncol=4, frameon=False, handlelength=.88, handletextpad=.35, columnspacing=.95,
               borderpad=0, borderaxespad=0, fontsize=7.0)


def figure_three():
    below, stats = transition_data()
    with mpl.rc_context({"font.family": "Arial", "font.size": 7.4, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#51636C", "axes.labelsize": 7.4,
                         "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.linewidth": .6, "axes.labelpad": 3.2, "pdf.fonttype": 42, "pdf.compression": 6}):
        fig = plt.figure(figsize=(183 / 25.4, 163 / 25.4))
        width, height = fig.get_size_inches() * 72
        left, right, gutter = 43, 9, 28
        column = (width - left - right - 3 * gutter) / 4
        spacing = gutter / column
        grid = fig.add_gridspec(2, 4, left=left / width, right=1 - right / width,
                                top=1 - 39 / height, bottom=20 / height,
                                height_ratios=[1.20, 1],
                                wspace=spacing, hspace=.41)
        curve = fig.add_subplot(grid[0, :2])
        gas = fig.add_subplot(grid[0, 2])
        electricity = fig.add_subplot(grid[0, 3], sharex=gas, sharey=gas)
        for ax in [curve, gas, electricity]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=2.5, width=.62, pad=2.5)
        turnover_curve_and_states(curve, fig)

        x_ratio = below["crisis_ratio"]
        y_ratios = below[["gas_3x_ratio", "electricity_3x_ratio"]]
        x_limits = (min(.20, .95 * x_ratio.min()), max(14, 1.05 * x_ratio.max()))
        y_limits = (min(.115, .95 * y_ratios.min().min()), max(36, 1.05 * y_ratios.max().max()))
        stress_membership(gas, below, "gas_3x", x_limits, y_limits)
        stress_membership(electricity, below, "electricity_3x", x_limits, y_limits)
        gas.set_ylabel("Stressed burden ÷ local cut-off")
        gas.yaxis.set_label_coords(-.165, .5)
        b_box = grid[0, 2:].get_position(fig)
        fig.text((b_box.x0 + b_box.x1) / 2, b_box.y0 - 19 / height, "Crisis exposure ÷ local cut-off",
                 ha="center", va="center", fontsize=7.4)
        for ax, title in [(gas, "Gas-only tripling"), (electricity, "Electricity-only tripling")]:
            ax.annotate(title, (.5, 1), xycoords="axes fraction", xytext=(0, 4.5),
                        textcoords="offset points", va="bottom", ha="center",
                        fontsize=7.5, fontweight="bold", color=INK)

        profile_box = grid[1, :].get_position(fig)
        transition_profiles(fig, grid[1, :], stats, spacing)
        for box, letter, title, offset in [
                (curve.get_position(), "a", "Turnover follows the relative price move", 23),
                (b_box, "b", "Hidden hotspots under single-fuel stress", 23),
                (profile_box, "c", "Profiles under electricity-only tripling", 18.5)]:
            fig.text(box.x0 - 31 / width, box.y1 + offset / height, letter, va="baseline",
                     fontsize=11, fontweight="bold")
            fig.text(box.x0 - 17 / width, box.y1 + offset / height, title, va="baseline",
                     fontsize=8.9, fontweight="bold")

        name = "fig_v1_03_fuel_turnover"
        fig.savefig(NEW / f"{name}.pdf", dpi=520,
                    metadata={"Title": "Relative fuel prices and turnover in neighbourhood exposure"})
        fig.savefig(OUT / f"{name}.png", dpi=300)
        plt.close(fig)


# Figure 4. Burden thresholds, the heating-fuel response and regional profiles.
MECHANISM_COLUMNS = {
    "income_mean": "Mean\nincome", "income_p10": "Lower-end\nincome",
    "floor_area": "Home\nsize", "low_efficiency": "EPC\nE–G",
    "private_renting": "Private\nrenting",
}


def regional_profile_differences():
    from national_analysis import REGIONS
    from national_figures import regional_profile_statistics

    means, spread = regional_profile_statistics()
    columns = list(MECHANISM_COLUMNS)
    hidden = means.xs("hidden", level="group")[columns]
    return {group: ((hidden - means.xs(group, level="group")[columns]) / spread[columns]).loc[REGIONS]
            for group in ("comparison", "visible")}


def baseline_components(ax):
    components = R["baseline_split_approx"]
    shares = 100 * np.array([components[var] for var in ("income", "floor_area", "cost_per_m2")])
    ax.bar(range(3), shares, width=.50, color="#688B98", zorder=2)
    ax.set(xlim=(-.55, 2.55), ylim=(0, 68), yticks=[0, 20, 40, 60],
           ylabel="Share of local differences (%)")
    ax.set_xticks(range(3), ["Lower-end\nincome", "Home\nsize", "Cost per m²"])
    for x, share in enumerate(shares):
        ax.annotate(f"{share:.1f}", (x, share), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=7.4, fontweight="bold")


def fuel_pair_plot(ax, gas, electric, price_labels, ticks, ylabel):
    markers = [("o", INK, INK), ("D", NEW_HOTSPOT, "#005849")]
    for i, (g, e) in enumerate(zip(gas, electric)):
        positions, values = [i - .085, i + .085], [g, e]
        ax.plot(positions, values, color="#BAC8CA", linewidth=1.4, zorder=1)
        for j, (x, value, (shape, fill, edge)) in enumerate(zip(positions, values, markers)):
            ax.plot(x, value, marker=shape, color=fill, markeredgecolor=edge,
                    markeredgewidth=.55, ms=4.5, zorder=3, ls="none")
            offset = -3.6 if j == 0 else 3.6
            ax.annotate(f"{value:.1f}", (x, value), xytext=(offset, 0), textcoords="offset points",
                        ha="right" if j == 0 else "left", va="center", color=edge, fontsize=6.9)
    ax.set(xlim=(-.57, len(price_labels) - .43), ylim=(0, ticks[-1] * 1.045),
           yticks=ticks, ylabel=ylabel)
    ax.set_xticks(range(len(price_labels)), price_labels)


def regional_contrast(ax, differences, cmap, norm, region_labels):
    values = differences.to_numpy()
    nrows, ncols = values.shape
    ax.pcolormesh(np.arange(ncols + 1), np.arange(nrows + 1), values, cmap=cmap, norm=norm,
                  edgecolors="white", linewidth=1.1, antialiased=True)
    ax.set(xlim=(0, ncols), ylim=(nrows, 0))
    ax.set_axis_off()
    for j, column in enumerate(differences):
        ax.annotate(MECHANISM_COLUMNS[column], (j + .5, 0), xytext=(0, 3.7),
                    textcoords="offset points", ha="center", va="bottom", linespacing=1.02,
                    fontsize=7.0, color=INK)
    for i, region in enumerate(differences.index):
        if region_labels:
            label = region.replace("Yorkshire and The Humber", "Yorkshire & Humber")
            ax.annotate(label, (0, i + .5), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=7, color=INK)
        for j, value in enumerate(values[i]):
            rgb = np.array(cmap(norm(value))[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            luminance = linear @ [.2126, .7152, .0722]
            colour = "white" if luminance < .19 else "#10242D"
            label = "0.00" if abs(value) < .005 else f"{value:+.2f}".replace("-", "−")
            ax.text(j + .5, i + .5, label, ha="center", va="center", fontsize=7.15, color=colour)


def save_mechanism_figure(fig):
    """Place the author's original panel a beside the two Matplotlib panels."""
    import pymupdf as fitz

    name = "fig_v1_04_mechanism"
    with BytesIO() as layout:
        fig.savefig(layout, format="pdf", dpi=520,
                    metadata={"Title": "Baseline burden and fuel share set who is exposed"})
        with fitz.open(stream=layout, filetype="pdf") as result, fitz.open(OLD / "threshold-panel.pdf") as source:
            # The original manuscript takes the left 249 points of the recurrence figure.
            # A uniform scale aligns the original panel letter with b and its x label with b's lower axis.
            original = source[0]
            clip = fitz.Rect(0, 0, 249, original.rect.height)
            if hasattr(original, "clip_to_rect"):
                original.clip_to_rect(clip)
            scale, left, top = 1.10, 4.8, 1.9
            target = fitz.Rect(left, top, left + scale * clip.width, top + scale * clip.height)
            page = result[0]
            page.show_pdf_page(target, source, 0, clip=clip)
            result.save(NEW / f"{name}.pdf", garbage=4, deflate=True)
            original_pixels = page.get_pixmap(dpi=300, clip=target, alpha=False)

    # Draw b and c with the same renderer as their approved PNG. Only a is read from the PDF.
    with BytesIO() as preview:
        fig.savefig(preview, format="png", dpi=300)
        preview.seek(0)
        with Image.open(preview) as canvas:
            panel = Image.frombytes("RGB", (original_pixels.width, original_pixels.height),
                                    original_pixels.samples)
            canvas.paste(panel, (original_pixels.x, original_pixels.y))
            canvas.save(OUT / f"{name}.png", dpi=(300, 300))


def figure_four():
    differences = regional_profile_differences()
    with mpl.rc_context({"font.family": "Arial", "font.size": 7.3, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#65777F", "axes.linewidth": .6,
                         "axes.labelsize": 7.35, "axes.labelpad": 3, "xtick.color": INK,
                         "ytick.color": INK, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "xtick.major.pad": 2, "ytick.major.pad": 2, "pdf.fonttype": 42}):
        width, height = 183 * 72 / 25.4, 483
        fig = plt.figure(figsize=(width / 72, height / 72))
        left, gap, right = 73, 42, 9
        column = (width - left - gap - right) / 2
        starts = (left, left + column + gap)

        def plot_area(col, top, bottom):
            return fig.add_axes([starts[col] / width, 1 - bottom / height, column / width,
                                 (bottom - top) / height])

        def text_at(x, y, label, **kwargs):
            return fig.text(x / width, 1 - y / height, label, va="center", **kwargs)

        def legend_at(x, y, handles, **kwargs):
            return fig.legend(handles=handles, loc="center left", ncol=len(handles),
                              bbox_to_anchor=(x / width, 1 - y / height), bbox_transform=fig.transFigure,
                              borderpad=0, borderaxespad=0, frameon=False, fontsize=6.9,
                              handletextpad=.40, **kwargs)

        def title(x, y, letter, label):
            text_at(x, y, letter, fontsize=11, fontweight="bold")
            text_at(x + 14, y, label, fontsize=9, fontweight="bold")

        title(starts[1] - 32, 10, "b", "What sets burden and reach")
        title(8, 307, "c", "Regional profiles of hidden hotspots")
        baseline, reach = plot_area(1, 58, 157), plot_area(1, 214, 273)
        comparison, visible = (plot_area(col, 352, 479) for col in (0, 1))
        for ax in [baseline, reach]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="both", length=2.5, width=.55)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE7E8", linewidth=.55)
            ax.tick_params(axis="x", length=0)

        text_at(starts[1], 40, "Local differences in 2021 burden", fontsize=7.8, fontweight="bold")
        baseline_components(baseline)
        text_at(starts[1], 188, "High burden by main heating fuel", fontsize=7.8, fontweight="bold")

        fuel_key = [mpl.lines.Line2D([], [], ls="none", marker=shape, color=colour, ms=4.5, label=name)
                    for name, shape, colour in [("Gas-heated", "o", INK),
                                                ("Electrically heated", "D", NEW_HOTSPOT)]]
        legend_at(starts[1], 201, fuel_key, handlelength=.9, columnspacing=1.4)

        states = ["reach_S0", "reach_gas_3x", "reach_electricity_3x"]
        by_fuel = R["by_fuel"]
        fuel_reach = [[100 * by_fuel[fuel][state] for state in states] for fuel in ["mains_gas", "electricity"]]
        fuel_pair_plot(reach, *fuel_reach, ["2021", "Gas ×3", "Electricity ×3"], [0, 50, 100],
                       "Homes at high burden (%)")

        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            "regional_difference", ["#174C72", "#80AFCA", "#F7F7F3", "#ECB77F", "#9F4D18"])
        peak = max(frame.abs().max().max() for frame in differences.values())
        limit = max(.5, np.ceil(2 * peak) / 2)
        norm = mpl.colors.Normalize(-limit, limit)
        for i, (ax, reference, heading) in enumerate([
                (comparison, "comparison", "Hidden minus areas on neither map"),
                (visible, "visible", "Hidden minus hotspots on both maps")]):
            text_at(starts[i], 323, heading, fontsize=7.9, fontweight="bold")
            regional_contrast(ax, differences[reference], cmap, norm, region_labels=(i == 0))
        text_at(starts[1], 304, "Difference (s.d.)", fontsize=7)
        cax = fig.add_axes([(starts[1] + 61) / width, 1 - 306 / height, 122 / width, 4 / height])
        colourbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                                 orientation="horizontal", ticks=[-limit, 0, limit])
        colourbar.set_ticklabels([f"−{limit:g}", "0", f"+{limit:g}"])
        colourbar.outline.set_visible(False)
        cax.tick_params(length=1.8, pad=1, labelsize=6.5)

        save_mechanism_figure(fig)
        plt.close(fig)


figures = {"--figure1-only": figure_one, "--figure2-only": figure_two,
           "--figure3-only": figure_three, "--figure4-only": figure_four}
single = next((arg for arg in sys.argv[5:] if arg in figures), None)
if single:
    figures[single]()
    raise SystemExit(0)
for draw in figures.values():
    draw()
