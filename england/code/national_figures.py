"""Main-text figures for the England manuscript, in the visual system of the six-authority article.

Each function reads aggregate tables only. Figures that depend on the CREATE extension aggregates
(price surfaces by region, baseline-fifth responses, mechanism profiles) are drawn when
`outputs/england_20260630_extension` is present.

    python scripts/england_fuel_risk/national_figures.py --output "<writing repo>/paper1_england/figures" [--only 3 4 6]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patheffects  # noqa: F401  (registers mpl.patheffects)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr

import national_analysis as na

GREY, LIGHT_GREY, DARK = "#8C8C8C", "#E6E6E6", "#222222"
ORANGE, HIDDEN_OUTLINE, PALE_ORANGE = "#E69F00", "#8C510A", "#F7DDAF"
BLUE, PALE_BLUE, GREEN, PURPLE = "#0072B2", "#DCE6EC", "#009E73", "#CC79A7"
NOT_ASSESSABLE = "#F2F2F2"
GROUP_COLOURS = {"hidden": ORANGE, "visible": BLUE, "comparison": GREY, "mirror": "#B8C7D1"}
SIX_LETTERS = {"E06000023": "b", "E08000003": "c", "E08000012": "d", "E08000025": "e", "E08000029": "f", "E09000033": "g"}


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8.2, "axes.labelsize": 7.8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.linewidth": 0.65,
        "axes.edgecolor": DARK, "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "lines.linewidth": 1.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
        "hatch.linewidth": 0.5})


def clean_axes(ax, grid_axis=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#D9D9D9", linewidth=0.45, alpha=0.8)
        ax.set_axisbelow(True)


def panel_label(ax, label, x=-0.11, y=1.04, title=None, title_dx=0.085):
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold", color=DARK)
    if title:
        ax.text(x + title_dx, y + .004, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.2,
                fontweight="bold", color=DARK)


def export(fig, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(output / f"{stem}{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.04,
                    metadata={"CreationDate": None, "ModDate": None} if suffix == ".pdf" else None)
    plt.close(fig)


def thousands(value) -> str:
    return f"{int(round(value)):,}"


# ---------------------------------------------------------------------------------------------
# Figure 3. Prospective exposure against official fuel poverty
# ---------------------------------------------------------------------------------------------

def figure_3(output: Path) -> None:
    frame = na.neighbourhoods()
    a = frame[frame.assessable].copy()
    lad = na.authorities(frame)
    numbers = na.summary_numbers()
    a["x"] = a.official_fuel_poverty_rate / a.cut_official
    a["y"] = a.fpar90 / a.cut_exposure
    fig = plt.figure(figsize=(7.20, 3.55))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.92, 0.92], left=.065, right=.985, top=.88, bottom=.215, wspace=.62)

    ax = fig.add_subplot(grid[0])
    lim = (0.22, 4.6)
    ax.add_patch(Rectangle((lim[0], 1), 1 - lim[0], lim[1] - 1, facecolor="#FBEFD9", edgecolor="none", zorder=0))
    order = ["comparison", "mirror", "visible", "hidden"]
    style = {"comparison": dict(color="#B8B8B8", s=2.2, alpha=.38), "mirror": dict(color="#B8B8B8", s=2.2, alpha=.38),
             "visible": dict(color=BLUE, s=3.0, alpha=.55), "hidden": dict(color=ORANGE, s=3.0, alpha=.62)}
    for key in order:
        g = a[a.group.eq(key)]
        ax.scatter(g.x.clip(*lim), g.y.clip(*lim), linewidths=0, rasterized=True, zorder=2 + order.index(key), **style[key])
    ax.axvline(1, color="#333333", lw=.8, ls=(0, (3, 2)), zorder=7)
    ax.axhline(1, color="#333333", lw=.8, ls=(0, (3, 2)), zorder=7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*lim); ax.set_ylim(*lim)
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks]); ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Official fuel poverty ÷ local upper-quarter cut-off")
    ax.set_ylabel("Prospective exposure ÷ local upper-quarter cut-off")
    box = dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=.86)
    ax.text(.035, .965, f"Hidden exposure\n{thousands(numbers['hidden'])}", transform=ax.transAxes, ha="left", va="top",
            fontsize=7, fontweight="bold", color="#8A5700", bbox=box, zorder=9)
    ax.text(.965, .965, f"Visible\n{thousands(numbers['visible'])}", transform=ax.transAxes, ha="right", va="top",
            fontsize=7, fontweight="bold", color=BLUE, bbox=box, zorder=9)
    ax.text(.965, .035, f"Official only\n{thousands(numbers['mirror'])}", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="#555555", bbox=box, zorder=9)
    ax.text(.035, .035, f"Below both\n{thousands(numbers['comparison'])}", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=7, color="#555555", bbox=box, zorder=9)
    clean_axes(ax)
    panel_label(ax, "a", x=-.20, title="Neighbourhoods in England", title_dx=.10)

    ax = fig.add_subplot(grid[1])
    region = lad.groupby("region").agg(high=("high", "sum"), hidden=("hidden", "sum"))
    region["share"] = region.hidden / region.high
    region = region.sort_values("share")
    rng = np.random.default_rng(3)
    england = numbers["hidden"] / numbers["high"]
    ax.axvline(100 * england, color="#555555", lw=.8, ls=(0, (3, 2)), zorder=1)
    for row, (name, values) in enumerate(region.iterrows()):
        g = lad[lad.region.eq(name) & lad.hidden_share.notna()]
        jitter = rng.uniform(-.27, .27, len(g))
        ax.scatter(100 * g.hidden_share, row + jitter, s=4 + .32 * g.high, facecolor="#C9C9C9", edgecolor="white",
                   linewidths=.25, alpha=.9, zorder=2)
        six = g[g.ladcd.isin(na.SIX)]
        ax.scatter(100 * six.hidden_share, row + jitter[g.ladcd.isin(na.SIX).to_numpy()], s=4 + .32 * six.high,
                   facecolor="none", edgecolor=DARK, linewidths=.8, zorder=4)
        ax.scatter(100 * values.share, row, marker="D", s=30, facecolor=ORANGE, edgecolor=HIDDEN_OUTLINE, linewidths=.7, zorder=5)
        ax.text(101.5, row, f"{100 * values.share:.0f}%", va="center", ha="left", fontsize=6.6, color="#8A5700", clip_on=False)
    ax.set_yticks(range(len(region)), [na.REGION_SHORT[r] for r in region.index])
    ax.set_xlim(0, 100); ax.set_ylim(-.6, len(region) - .4)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Hidden share of high-exposure\nneighbourhoods (%)")
    ax.text(100 * england, len(region) - .32, f"England {100 * england:.1f}%", ha="center", va="bottom", fontsize=6.4, color="#444444")
    ax.tick_params(axis="y", length=0)
    clean_axes(ax, "x")
    ax.legend(handles=[Line2D([0], [0], marker="D", color="none", markerfacecolor=ORANGE, markeredgecolor=HIDDEN_OUTLINE,
                              markersize=5, label="Region"),
                       Line2D([0], [0], marker="o", color="none", markerfacecolor="#C9C9C9", markeredgecolor="white",
                              markersize=5, label="Local authority"),
                       Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=DARK,
                              markersize=5, label="Six case authorities")],
              loc="upper center", bbox_to_anchor=(.30, -.255), ncol=3, frameon=False, handletextpad=.2, columnspacing=.9,
              fontsize=6.4)
    panel_label(ax, "b", x=-.62, title="Regions and local authorities", title_dx=.13)

    ax = fig.add_subplot(grid[2])
    g = lad[lad.hidden_share.notna()]
    x = 100 * g.official_iqr
    ax.scatter(x, 100 * g.hidden_share, s=4 + .32 * g.high, facecolor="#C9C9C9", edgecolor="white", linewidths=.25, alpha=.9, zorder=2)
    bins = np.quantile(x, np.linspace(0, 1, 9))
    centres, medians = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (x >= lo) & (x <= hi)
        centres.append(float(np.median(x[m]))); medians.append(float(np.median(100 * g.hidden_share[m])))
    ax.plot(centres, medians, color=HIDDEN_OUTLINE, lw=1.3, zorder=3)
    six = g[g.ladcd.isin(na.SIX)]
    ax.scatter(100 * six.official_iqr, 100 * six.hidden_share, s=4 + .32 * six.high, facecolor="none", edgecolor=DARK,
               linewidths=.8, zorder=4)
    offsets = {"Bristol": (5, 3), "Manchester": (5, 2), "Liverpool": (5, -1), "Birmingham": (5, -6), "Solihull": (5, 3), "Westminster": (5, 4)}
    for row in six.itertuples():
        name = na.SIX[row.ladcd]
        ax.annotate(name, (100 * row.official_iqr, 100 * row.hidden_share), xytext=offsets[name], textcoords="offset points",
                    fontsize=6.0, color="#333333", va="center")
    rho = spearmanr(g.official_iqr, g.hidden_share).statistic
    ax.text(.05, .045, f"Spearman $\\rho$ = {rho:.2f}\n{len(g)} authorities".replace("-", "−"), transform=ax.transAxes, ha="left", va="bottom",
            fontsize=6.6, color="#333333")
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlim(left=0)
    ax.set_xlabel("Within-authority spread of official\nfuel-poverty rates (IQR, pp)")
    ax.set_ylabel("Hidden share (%)")
    clean_axes(ax, "y")
    panel_label(ax, "c", x=-.30, title="Flatter official maps", title_dx=.13)
    export(fig, output, "fig_03_hidden_exposure_divergence")


# ---------------------------------------------------------------------------------------------
# Figure 4. Geography
# ---------------------------------------------------------------------------------------------

def _shapes():
    import geopandas as gpd
    frame = na.neighbourhoods()
    shapes = gpd.read_file(na.BOUNDARIES, columns=["LSOA21CD"]).rename(columns={"LSOA21CD": "lsoa21cd"})
    shapes = shapes.merge(frame[["lsoa21cd", "ladcd", "group"]], on="lsoa21cd")
    cache = na.DERIVED / "authority-outlines.gpkg"
    if na.PUBLIC_DATA or cache.is_file():
        outline = gpd.read_file(cache)
    else:
        outline = shapes[["ladcd", "geometry"]].assign(geometry=shapes.geometry.buffer(0)).dissolve("ladcd").reset_index()
        outline["geometry"] = outline.geometry.simplify(150)
        outline.to_file(cache, driver="GPKG")
    return shapes, outline


def figure_4(output: Path) -> None:
    shapes, outline = _shapes()
    lad = na.authorities()
    moran = na.moran_by_authority()
    fig = plt.figure(figsize=(7.20, 5.95))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.55, .56], left=.01, right=.99, top=.962, bottom=.085, hspace=.30)
    top = outer[0].subgridspec(1, 2, width_ratios=[.82, 1.0], wspace=.02)

    ax = fig.add_subplot(top[0])
    geo = outline.merge(lad[["ladcd", "hidden_share", "high"]], on="ladcd", how="left")
    cmap = mpl.colormaps["YlOrBr"]
    norm = mpl.colors.Normalize(20, 90)
    geo.plot(ax=ax, color=NOT_ASSESSABLE, edgecolor="white", linewidth=.15)
    geo[geo.hidden_share.notna()].assign(value=lambda d: 100 * d.hidden_share).plot(
        ax=ax, column="value", cmap=cmap, norm=norm, edgecolor="white", linewidth=.15)
    for code, letter in SIX_LETTERS.items():
        shape = geo[geo.ladcd.eq(code)]
        shape.boundary.plot(ax=ax, color=DARK, linewidth=.75)
        point = shape.geometry.iloc[0].representative_point()
        dx, dy = {"b": (-52e3, -22e3), "c": (36e3, 30e3), "d": (-50e3, 12e3), "e": (-44e3, -30e3),
                  "f": (40e3, -34e3), "g": (48e3, 28e3)}[letter]
        ax.annotate(letter, (point.x, point.y), xytext=(point.x + dx, point.y + dy), fontsize=7.5, fontweight="bold",
                    ha="center", va="center", color=DARK,
                    arrowprops=dict(arrowstyle="-", color=DARK, lw=.6, shrinkA=3.5, shrinkB=1),
                    bbox=dict(boxstyle="circle,pad=0.18", facecolor="white", edgecolor=DARK, linewidth=.6))
    ax.set_aspect("equal"); ax.set_axis_off()
    cax = ax.inset_axes([.05, .50, .028, .30])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[20, 40, 60, 80], extend="both")
    bar.ax.tick_params(labelsize=6.4, length=2, width=.5)
    bar.outline.set_linewidth(.4)
    cax.set_title("Hidden share of\nhigh-exposure\nneighbourhoods (%)", fontsize=6.4, loc="left", pad=5)
    ax.text(.02, 1.0, "a", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
    ax.text(.09, .996, "Local authorities in England", transform=ax.transAxes, fontsize=8.2, fontweight="bold", va="top")

    cities = top[1].subgridspec(2, 3, wspace=.03, hspace=.10)
    colours = {"hidden": ORANGE, "visible": BLUE, "comparison": LIGHT_GREY, "mirror": LIGHT_GREY}
    for position, (code, letter) in enumerate(SIX_LETTERS.items()):
        ax = fig.add_subplot(cities[position // 3, position % 3])
        city = shapes[shapes.ladcd.eq(code)]
        ok = city[city.group.ne("not_assessable")]
        ok.plot(ax=ax, color=ok.group.map(colours), edgecolor="white", linewidth=.12)
        missing = city[city.group.eq("not_assessable")]
        if len(missing):
            missing.plot(ax=ax, color=NOT_ASSESSABLE, edgecolor="#999999", hatch="///", linewidth=.12)
        ax.set_aspect("equal"); ax.set_axis_off()
        ax.text(.0, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
        ax.text(.17, 1.03, na.SIX[code], transform=ax.transAxes, fontsize=8.0, fontweight="bold", va="bottom")
    fig.legend(handles=[Patch(facecolor=ORANGE, label="Hidden exposure"), Patch(facecolor=BLUE, label="Visible high exposure"),
                        Patch(facecolor=LIGHT_GREY, label="Other assessable neighbourhood"),
                        Patch(facecolor=NOT_ASSESSABLE, edgecolor="#999999", hatch="///", linewidth=.4, label="Not assessable")],
               loc="upper center", bbox_to_anchor=(.715, outer[0].get_position(fig).y0 - .004), ncol=4, frameon=False, handlelength=1.3,
               columnspacing=1.1, fontsize=6.6)

    ax = fig.add_subplot(outer[1])
    box = ax.get_position()
    ax.set_position([.075, box.y0, .90, box.height])
    tested = moran[moran.moran_i.notna()].copy()
    shown = tested[tested.p_adjusted < .05].copy()
    if not shown.ladcd.isin(na.SIX).sum() == len(na.SIX):
        raise ValueError("A case authority is no longer among the authorities with significant clustering")
    step = .0125
    shown["bin"] = np.floor(shown.moran_i / step).astype(int)
    shown["case"] = shown.ladcd.isin(na.SIX)
    shown = shown.sort_values(["bin", "case", "moran_i"])
    shown["stack"] = shown.groupby("bin").cumcount() + 1
    shown["x"] = (shown.bin + .5) * step
    plain, case = shown[~shown.case], shown[shown.case]
    ax.scatter(plain.x, plain["stack"], s=20, facecolor="#B9B9B9", edgecolor="white", linewidths=.35, zorder=2)
    ax.scatter(case.x, case["stack"], s=27, facecolor=ORANGE, edgecolor=HIDDEN_OUTLINE, linewidths=.7, zorder=4)
    top_of_bin = case.groupby("bin")["stack"].transform("max")
    for row, top in zip(case.itertuples(), top_of_bin):
        above = row.stack == top
        ax.annotate(SIX_LETTERS[row.ladcd], (row.x, row.stack), xytext=(0, 5.0) if above else (-5.5, 0), textcoords="offset points",
                    ha="center" if above else "right", va="bottom" if above else "center", fontsize=6.6, fontweight="bold", color="#8A5700",
                    zorder=6, path_effects=[mpl.patheffects.withStroke(linewidth=1.8, foreground="white")])
    ax.set_xlim(.10, max(.66, shown.moran_i.max() + .025))
    ax.set_ylim(.3, shown["stack"].max() + 2.4)
    ax.set_yticks([])
    ax.set_xlabel("Moran's $I$ of the exposure–visibility gap within each local authority")
    clean_axes(ax)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor="#B9B9B9", markeredgecolor="white", markersize=5.0,
                              label="Local authority with significant clustering"),
                       Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markeredgecolor=HIDDEN_OUTLINE, markersize=5.4,
                              label="Case authorities b–g")],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=6.6, handletextpad=.2, columnspacing=1.4,
              borderaxespad=0)
    ax.text(-.065, 1.035, "h", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    ax.text(-.030, 1.045, "Spatial clustering of the gap", transform=ax.transAxes, fontsize=8.2, fontweight="bold", va="bottom")
    export(fig, output, "fig_04_spatial_misalignment")


# ---------------------------------------------------------------------------------------------
# Figure 6. Membership of the hidden group under single-fuel stress
# ---------------------------------------------------------------------------------------------

PROFILE_PANELS = [("electric_heating", "Electric heating", "% of homes", 100), ("flats", "Flats", "% of homes", 100),
                  ("built_after_1990", "Built after 1990", "% of homes", 100), ("low_efficiency", "Low efficiency", "% of homes", 100),
                  ("private_renting", "Private renting", "% of homes", 100), ("income_p10", "Lower-end income", "£ thousands / year", 1e-3),
                  ("increment_gas_common", "Gas cost increment", "£ / year", 1), ("increment_electricity_common", "Electricity cost increment", "£ / year", 1)]
MEMBER_STYLE = {"retained": dict(marker="o", color=ORANGE, mfc=ORANGE), "entering": dict(marker="^", color=GREEN, mfc=GREEN),
                "exiting": dict(marker="o", color=ORANGE, mfc="white"), "below_both": dict(marker="D", color="#7A7A7A", mfc="#7A7A7A")}
MEMBER_LABEL = {"retained": "Retained", "entering": "Entering", "exiting": "Exiting", "below_both": "Comparison"}


def profile_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Neighbourhood profile variables; those requiring the extension are NaN until it is present."""
    out = pd.DataFrame(index=frame.index)
    out["electric_heating"] = frame.electric_heating_share
    out["flats"] = frame.flat_share
    out["income_p10"] = frame.income_p10
    n = frame.core_properties.where(frame.core_properties.gt(0))
    def share(prefix, values):
        columns = [f"n__{prefix}__{v}" for v in values if f"n__{prefix}__{v}" in frame]
        return frame[columns].sum(axis=1) / n if columns else np.nan
    out["built_after_1990"] = share("construction_age", ["1991_2011", "2012_plus"])
    out["low_efficiency"] = share("epc_band", ["E", "F", "G"])
    out["private_renting"] = share("tenure_proxy", ["private_rented"])
    out["social_renting"] = share("tenure_proxy", ["social_rented"])
    out["owner_occupied"] = share("tenure_proxy", ["owner_occupied"])
    for column in ("increment_gas_common", "increment_electricity_common", "income_mean", "floor_area"):
        out[column] = frame[column] if column in frame else np.nan
    return out


def bootstrap_means(table: pd.DataFrame, group: str, columns: list[str], strata: str = "ladcd", cluster: str = "msoa21cd",
                    draws: int = 1000, seed: int = na.SEED) -> pd.DataFrame:
    """Equal-neighbourhood means with whole-MSOA bootstrap intervals, resampling within authorities."""
    table = table.dropna(subset=columns, how="all")
    groups = sorted(table[group].unique())
    sums = table.groupby([strata, cluster, group])[columns].sum().unstack(group)
    counts = table.groupby([strata, cluster, group]).size().unstack(group).reindex(sums.index).fillna(0)
    sums = sums.fillna(0)
    rng = np.random.default_rng(seed)
    strata_index = sums.index.get_level_values(0).to_numpy()
    blocks = [np.flatnonzero(strata_index == s) for s in pd.unique(strata_index)]
    S = {c: sums[c][groups].to_numpy(float) for c in columns}
    N = counts[groups].to_numpy(float)
    point = {c: S[c].sum(axis=0) / N.sum(axis=0) for c in columns}
    sims = {c: np.empty((draws, len(groups))) for c in columns}
    for d in range(draws):
        pick = np.concatenate([rng.choice(b, len(b)) for b in blocks])
        total = N[pick].sum(axis=0)
        for c in columns:
            sims[c][d] = S[c][pick].sum(axis=0) / np.where(total > 0, total, np.nan)
    rows = []
    for c in columns:
        lo, hi = np.nanpercentile(sims[c], [2.5, 97.5], axis=0)
        for j, g in enumerate(groups):
            rows.append({"variable": c, "group": g, "mean": point[c][j], "low": lo[j], "high": hi[j], "n": int(N[:, j].sum())})
    return pd.DataFrame(rows)


def figure_6(output: Path) -> None:
    frame = na.neighbourhoods()
    a = frame[frame.assessable].copy()
    lad = na.authorities(frame)
    if na.PUBLIC_DATA:
        stats = pd.read_csv(na.DERIVED / "electricity-transition-profiles.csv")
        available = PROFILE_PANELS
    else:
        profiles = profile_columns(a)
        available = [p for p in PROFILE_PANELS if profiles[p[0]].notna().any()]
    full = len(available) == len(PROFILE_PANELS)
    fig = plt.figure(figsize=(7.20, 7.20 if full else 6.10))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, .98 if full else .46], left=.075, right=.985, top=.925, bottom=.06, hspace=.50 if full else .62)
    top = outer[0].subgridspec(1, 3, width_ratios=[1.50, 1, 1], wspace=.36)

    ax = fig.add_subplot(top[0])
    region = lad.groupby("region")[["hidden", "gas_3x_hidden", "gas_3x_entering", "electricity_3x_hidden", "electricity_3x_entering"]].sum()
    region = region.reindex(na.REGIONS)
    height = .34
    for row, (name, v) in enumerate(region.iterrows()):
        for offset, key, tag in ((-.19, "electricity_3x", "E"), (.19, "gas_3x", "G")):
            entering, state_hidden = v[key + "_entering"], v[key + "_hidden"]
            retained = state_hidden - entering
            exiting = v.hidden - retained
            y = row + offset
            ax.barh(y, retained, height=height, color=ORANGE, edgecolor="none", zorder=2)
            ax.barh(y, entering, left=retained, height=height, color=GREEN, edgecolor="none", zorder=2)
            ax.barh(y, -exiting, height=height, facecolor="white", edgecolor=ORANGE, hatch="////", linewidth=.6, zorder=2)
            ax.text(max(state_hidden, v.hidden) + 14, y, thousands(state_hidden), va="center", ha="left", fontsize=5.8, color="#333333")
            ax.text(-exiting - 9, y, f"−{thousands(exiting)}", va="center", ha="right", fontsize=5.8, color="#8A5700")
            ax.text(-.012, y, tag, transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=5.6, color="#555555")
        ax.plot([v.hidden] * 2, [row - .40, row + .40], color=DARK, lw=1.1, zorder=4)
    ax.axvline(0, color=DARK, lw=.6, zorder=3)
    ax.set_yticks(range(len(region)), [na.REGION_SHORT[r] for r in region.index])
    ax.tick_params(axis="y", length=0, pad=11)
    ax.invert_yaxis()
    limit = max(region.hidden.max(), region.electricity_3x_hidden.max(), region.gas_3x_hidden.max())
    ax.set_xlim(-.56 * limit, 1.22 * limit)
    ticks = [t for t in (-400, -200, 0, 200, 400, 600, 800) if -.5 * limit < t < 1.2 * limit]
    ax.set_xticks(ticks, [str(abs(t)) for t in ticks])
    ax.set_xlabel("Neighbourhoods (LSOAs)")
    clean_axes(ax, "x")
    ax.legend(handles=[Patch(facecolor=ORANGE, label="Retained from reference"), Patch(facecolor=GREEN, label="Entering"),
                       Patch(facecolor="white", edgecolor=ORANGE, hatch="////", linewidth=.6, label="Exiting reference areas"),
                       Line2D([0], [0], color=DARK, lw=1.1, label="Reference hidden count")],
              loc="upper center", bbox_to_anchor=(.36, -.165), ncol=2, frameon=False, fontsize=6.2, handlelength=1.4, columnspacing=1.0,
              labelspacing=.3)
    ax.text(1.0, 1.012, "E electricity ×3    G gas ×3", transform=ax.transAxes, fontsize=6.2, color="#555555", va="bottom", ha="right")
    panel_label(ax, "a", x=-.36, y=1.075, title="Retained, exiting and entering areas", title_dx=.10)

    below = a[~a.official_high]
    lim = (0.09, 6.5)
    for position, (key, letter, heading, marker) in enumerate((("gas_3x", "b", "Gas ×3", "s"), ("electricity_3x", "c", "Electricity ×3", "*"))):
        ax = fig.add_subplot(top[1 + position])
        x = (below.fpar90 / below.cut_exposure).clip(*lim)
        y = (below["p90_" + key] / below["cut_" + key]).clip(*lim)
        member = below[key + "_membership"]
        other = member.eq("below_both")
        ax.scatter(x[other], y[other], s=2.0, color="#BDBDBD", alpha=.45, linewidths=0, rasterized=True, zorder=1)
        m = member.eq("retained")
        ax.scatter(x[m], y[m], s=3.6, color=ORANGE, alpha=.75, linewidths=0, rasterized=True, zorder=3)
        m = member.eq("exiting")
        ax.scatter(x[m], y[m], s=5.0, facecolor="white", edgecolor=ORANGE, linewidths=.45, rasterized=True, zorder=4)
        m = member.eq("entering")
        ax.scatter(x[m], y[m], s=5.5, marker="^", color=GREEN, alpha=.85, linewidths=0, rasterized=True, zorder=5)
        ax.axvline(1, color="#333333", lw=.7, ls=(0, (3, 2)), zorder=6)
        ax.axhline(1, color="#333333", lw=.7, ls=(0, (3, 2)), zorder=6)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*lim); ax.set_ylim(*lim)
        ticks = [0.1, 0.25, 0.5, 1, 2, 4]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks]); ax.set_yticks(ticks, [f"{t:g}" for t in ticks]); ax.minorticks_off()
        counts = member.value_counts()
        corner = dict(transform=ax.transAxes, fontsize=6.6, fontweight="bold", linespacing=1.05, zorder=9,
                      bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=.82))
        ax.text(.03, .97, f"Entering\n{thousands(counts.get('entering', 0))}", ha="left", va="top", color=GREEN, **corner)
        ax.text(.975, .97, f"Retained\n{thousands(counts.get('retained', 0))}", ha="right", va="top", color="#8A5700", **corner)
        ax.text(.975, .03, f"Exiting\n{thousands(counts.get('exiting', 0))}", ha="right", va="bottom", color="#8A5700", **corner)
        ax.set_xlabel("Reference exposure ÷ cut-off")
        if position == 0:
            ax.set_ylabel("Single-fuel P90 burden ÷ cut-off")
        clean_axes(ax)
        ax.plot(.05, 1.045, marker=marker, color=DARK, markersize=5.5 if marker == "*" else 4.2,
                transform=ax.transAxes, clip_on=False)
        ax.text(.11, 1.045, heading, transform=ax.transAxes, fontsize=7.6, fontweight="bold", va="center")
        ax.text(-.27, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.text(.755, .962, "Exposure relative to the local upper-quarter cut-offs", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    names = [p[0] for p in available]
    if not na.PUBLIC_DATA:
        below = below.assign(**profiles.loc[below.index])
        stats = bootstrap_means(below, "electricity_3x_membership", names)
    ncols = 4
    nrows = int(np.ceil(len(available) / ncols))
    bottom = outer[1].subgridspec(nrows, ncols, wspace=.34, hspace=.95)
    order = ["retained", "entering", "exiting", "below_both"]
    for index, (name, title, unit, scale) in enumerate(available):
        ax = fig.add_subplot(bottom[index // ncols, index % ncols])
        s = stats[stats.variable.eq(name)].set_index("group")
        for row, key in enumerate(order):
            style = MEMBER_STYLE[key]
            ax.plot([scale * s.at[key, "low"], scale * s.at[key, "high"]], [row, row], color=style["color"], lw=1.1, zorder=2)
            ax.plot(scale * s.at[key, "mean"], row, marker=style["marker"], color=style["color"], markerfacecolor=style["mfc"],
                    markeredgewidth=.9, markersize=4.4, zorder=3)
        ax.set_ylim(len(order) - .45, -.55)
        ax.set_yticks(range(len(order)), [MEMBER_LABEL[k] for k in order] if index % ncols == 0 else [""] * len(order))
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 1.14 * scale * s.high.max())
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3, min_n_ticks=3))
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel(unit, fontsize=6.8)
        ax.set_title(title, fontsize=7.4, fontweight="bold", pad=5)
        clean_axes(ax, "y")
        ax.spines["left"].set_visible(False)
    n = stats[stats.variable.eq(names[0])].set_index("group").n
    anchor = fig.add_subplot(outer[1]); anchor.set_axis_off()
    anchor.text(-.075, 1.145 if full else 1.31, "d", transform=anchor.transAxes, fontsize=10, fontweight="bold", va="bottom")
    anchor.text(-.03, 1.15 if full else 1.32, "Housing, income and cost transmission of the electricity ×3 transition groups",
                transform=anchor.transAxes, fontsize=8.2, fontweight="bold", va="bottom")
    handles = [Line2D([0], [0], marker=MEMBER_STYLE[k]["marker"], color="none", markerfacecolor=MEMBER_STYLE[k]["mfc"],
                      markeredgecolor=MEMBER_STYLE[k]["color"], markeredgewidth=.9, markersize=5,
                      label=f"{MEMBER_LABEL[k]} ({thousands(n[k])})") for k in order]
    anchor.legend(handles=handles, loc="lower left", bbox_to_anchor=(-.04, 1.045 if full else 1.12), ncol=4, frameon=False,
                  fontsize=6.8, handletextpad=.2, columnspacing=1.4)
    export(fig, output, "fig_06_hidden_membership_transition")


# ---------------------------------------------------------------------------------------------
# Figure 1. Two-fuel price surface for England and its nine regions
# ---------------------------------------------------------------------------------------------

def _tabulations() -> pd.DataFrame:
    return pd.read_csv(na.EXTENSION / "regional-tabulations.csv")


def figure_1(output: Path) -> None:
    frame = na.neighbourhoods()
    surface = pd.read_csv(na.EXTENSION / "price-surface-by-region.csv")
    surface = surface[surface.standing_increment.eq(0)]
    core = frame.groupby("region").core_properties.sum()
    tabs = _tabulations()
    weights = tabs[tabs.table.eq("tariff_region")].groupby(["region", "row"]).value.sum()
    path = na.tariff_path().set_index(["ofgem_region", "scenario_id"])
    panels = [("England", None)] + [(na.REGION_SHORT[r], r) for r in na.REGIONS]
    fig, axes = plt.subplots(2, 5, figsize=(7.20, 3.95), sharex=True, sharey=True)
    fig.subplots_adjust(left=.062, right=.905, top=.915, bottom=.20, wspace=.16, hspace=.30)
    levels = np.linspace(0, 100, 26)
    for letter, ax, (title, region) in zip("abcdefghij", axes.flat, panels):
        sub = surface if region is None else surface[surface.region.eq(region)]
        grid = sub.groupby(["gas_multiplier", "electricity_multiplier"]).high_burden_properties.sum().unstack()
        n = core.sum() if region is None else core[region]
        share = 100 * grid / n
        mesh = ax.contourf(share.columns, share.index, share.to_numpy(), levels=levels, cmap="cividis", vmin=0, vmax=100)
        mesh.set_rasterized(True)
        lines = ax.contour(share.columns, share.index, share.to_numpy(), levels=[25, 50, 75], colors="white", linewidths=.55)
        ax.clabel(lines, fmt="%d%%", fontsize=5.2, inline_spacing=1)
        w = weights.groupby(level="row").sum() if region is None else weights[region]
        w = w / w.sum()
        point = {s: (float((path.xs(s, level="scenario_id").electricity.reindex(w.index) * w).sum()),
                     float((path.xs(s, level="scenario_id").gas.reindex(w.index) * w).sum()))
                 for s in ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c", "S6d", "S7")}
        crisis = np.array([point[s] for s in ("S0", "S1", "S2", "S3")])
        ax.plot(crisis[:, 0], crisis[:, 1], color=DARK, lw=2.0, solid_capstyle="round", zorder=4)
        ax.plot(crisis[:, 0], crisis[:, 1], color="white", lw=1.0, marker="o", markersize=2.3, markerfacecolor="white",
                markeredgecolor=DARK, markeredgewidth=.5, zorder=5)
        ax.plot(*point["S4"], marker="D", markersize=3.6, markerfacecolor="white", markeredgecolor=GREEN, markeredgewidth=.9, zorder=6)
        recent = np.array([point[s] for s in ("S6a", "S6b", "S6c", "S6d", "S7")])
        ax.plot(recent[:, 0], recent[:, 1], color="#56B4E9", lw=.7, ls=(0, (2, 1.5)), zorder=5)
        ax.plot(recent[:-1, 0], recent[:-1, 1], ls="none", marker="^", markersize=3.0, markerfacecolor="white", markeredgecolor=BLUE,
                markeredgewidth=.8, zorder=6)
        ax.plot(recent[-1, 0], recent[-1, 1], ls="none", marker="^", markersize=4.6, markerfacecolor=BLUE, markeredgecolor="white",
                markeredgewidth=.5, zorder=7)
        ax.plot(1, 3, marker="s", markersize=4.2, color=DARK, clip_on=False, zorder=7)
        ax.plot(3, 1, marker="*", markersize=6.0, color=DARK, clip_on=False, zorder=7)
        ax.set_xlim(1, 3); ax.set_ylim(1, 4.5)
        ax.set_xticks([1, 2, 3]); ax.set_yticks([1, 2, 3, 4])
        ax.text(-.02, 1.045, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
        ax.text(.04, 1.05, title, transform=ax.transAxes, fontsize=7.0, fontweight="bold", va="bottom")
        ax.text(.05, .95, f"$n$ = {n / 1e6:.2f} m", transform=ax.transAxes, fontsize=5.6, color="white", va="top", zorder=8)
        for spine in ax.spines.values():
            spine.set_linewidth(.5)
    fig.text(.012, .56, "Gas unit-price multiplier", rotation=90, va="center", fontsize=7.8)
    fig.text(.485, .118, "Electricity unit-price multiplier", ha="center", fontsize=7.8)
    cax = fig.add_axes([.925, .24, .014, .63])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 100), cmap="cividis"), cax=cax, ticks=[0, 25, 50, 75, 100])
    bar.ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    bar.set_label("Properties with P90 burden at or above 10%", fontsize=7)
    bar.outline.set_linewidth(.4)
    fig.legend(handles=[Line2D([0], [0], marker="s", color="none", markerfacecolor=DARK, markeredgecolor=DARK, markersize=4.4, label="Gas-only ×3"),
                        Line2D([0], [0], marker="*", color="none", markerfacecolor=DARK, markeredgecolor=DARK, markersize=6.4, label="Electricity-only ×3"),
                        Line2D([0], [0], color=DARK, lw=1.6, marker="o", markersize=3, markerfacecolor="white", markeredgecolor=DARK,
                               label="S0–S3 unit-rate path"),
                        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=GREEN, markeredgewidth=.9,
                               markersize=4.2, label="S4 buffered point"),
                        Line2D([0], [0], marker="^", color="#56B4E9", lw=.7, ls=(0, (2, 1.5)), markerfacecolor="white", markeredgecolor=BLUE,
                               markeredgewidth=.8, markersize=4, label="S6a–S6d: 2026 Q1–Q4"),
                        Line2D([0], [0], marker="^", color="none", markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=.5,
                               markersize=5.6, label="S7: January–March 2027")],
               loc="lower center", bbox_to_anchor=(.485, .0), ncol=6, frameon=False, fontsize=6.4, columnspacing=1.1, handletextpad=.4)
    export(fig, output, "fig_01_parametric_price_response")


# ---------------------------------------------------------------------------------------------
# Figure 2. Complete tariffs on the fixed baseline
# ---------------------------------------------------------------------------------------------

def figure_2(output: Path) -> None:
    numbers = na.summary_numbers()
    tabs = _tabulations()
    fig, axes = plt.subplots(2, 2, figsize=(7.20, 5.55))
    fig.subplots_adjust(left=.085, right=.975, top=.94, bottom=.085, wspace=.40, hspace=.48)

    ax = axes[0, 0]
    frame = na.neighbourhoods()
    states = ["S0", "S3", "S4", "S6c", "S7"]
    labels = ["S0\nApr–Sep 21\nreference", "S3\nOct–Dec 22\nunmitigated", "S4\nOct–Dec 22\nguarantee", "S6c\nJul–Sep 26",
              "S7\nJan–Mar 27\nannounced"]
    values = [100 * frame["above10_" + s].sum() / frame.core_properties.sum() for s in states]
    ax.bar(range(5), values, width=.64, color=["#7A7A7A", "#D55E00", "#8E6BB1", "#56B4E9", BLUE], zorder=2)
    for x, v in enumerate(values):
        ax.text(x, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.set_xticks(range(5), labels, fontsize=6.2)
    ax.set_ylim(0, 104); ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_ylabel("Share with P90 burden at/above 10%")
    clean_axes(ax, "y")
    panel_label(ax, "a", x=-.20, title="Full-tariff states on a fixed baseline", title_dx=.16)

    ax = axes[0, 1]
    crisis = ["S0", "S1", "S2", "S3"]
    cumulative = np.array([100 * numbers["reach_" + s] for s in crisis])
    first = np.diff(np.concatenate([[0], cumulative]))
    ax.bar(range(4), first, width=.62, color="#DEB992", edgecolor="#B5733B", linewidth=.7, zorder=2, label="First at/above 10%")
    ax.plot(range(4), cumulative, color=BLUE, marker="o", markersize=3.6, lw=1.3, zorder=3, label="Cumulative at/above 10%")
    for x, (f, c) in enumerate(zip(first, cumulative)):
        ax.text(x, c + 3.2, f"{c:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=BLUE)
        if x:
            ax.text(x, f + 1.2, f"+{f:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#8A4B14")
    ax.set_xticks(range(4), ["S0\nApr–Sep 21", "S1\nOct 21–Mar 22", "S2\nApr–Sep 22", "S3\nOct–Dec 22\nunmitigated"])
    ax.set_ylim(0, 104); ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_ylabel("Share of core properties")
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], loc="upper left", frameon=False, fontsize=6.4)
    clean_axes(ax, "y")
    panel_label(ax, "b", x=-.20, title="Price stress expands above-threshold exposure", title_dx=.16)

    ax = axes[1, 0]
    fifth = tabs[tabs.table.eq("baseline_fifth")].groupby(["row", "column"]).value.sum().unstack()
    palette = ["#56B4E9", GREEN, ORANGE, "#D55E00", "#7F1D1D"]
    names = ["Q1: lowest 20%", "Q2: 20-40%", "Q3: 40-60%", "Q4: 60-80%", "Q5: highest 20%"]
    for q, colour, name in zip(range(1, 6), palette, names):
        row = fifth.loc[f"Q{q}"]
        ax.plot(range(4), [100 * row["mass_" + s] / row["properties"] for s in crisis], color=colour, marker="o", markersize=3.2,
                lw=1.3, label=name)
    ax.set_xticks(range(4), ["S0\nApr–Sep 21", "S1\nOct 21–Mar 22", "S2\nApr–Sep 22", "S3\nOct–Dec 22\nunmitigated"])
    ax.set_ylabel("Mean probability of burden above 10%")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(title="S0 P90-burden group", title_fontsize=6.4, loc="upper left", ncol=2, frameon=False, fontsize=6.2, columnspacing=1.0)
    clean_axes(ax, "y")
    panel_label(ax, "c", x=-.20, title="Fixed S0 risk groups respond asymmetrically", title_dx=.16)

    ax = axes[1, 1]
    bands = ["lt5", "5to10", "10to20", "ge20"]
    band_names = ["<5%", "5-<10%", "10-<20%", "≥20%"]
    matrix = tabs[tabs.table.eq("band_transition_S0_S3")].groupby(["row", "column"]).value.sum().unstack().reindex(
        index=bands, columns=bands).fillna(0).to_numpy()
    totals = matrix.sum(axis=1, keepdims=True)
    share = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
    image = ax.imshow(100 * share, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{100 * share[i, j]:.1f}%\n{matrix[i, j]:,.0f}", ha="center", va="center", fontsize=5.6,
                    color="white" if share[i, j] > .55 else "#333333")
    ax.set_xticks(range(4), band_names)
    ax.set_yticks(range(4), [f"{name}\n(n={total:,.0f})" for name, total in zip(band_names, totals[:, 0])], fontsize=6.2)
    ax.set_xlabel("S3 P90 burden band"); ax.set_ylabel("S0 P90 burden band")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=.046, pad=.03, ticks=[0, 20, 40, 60, 80, 100])
    bar.ax.set_yticklabels([f"{v}%" for v in (0, 20, 40, 60, 80, 100)])
    bar.set_label("Share of S0 band", fontsize=6.8)
    bar.outline.set_linewidth(.4)
    panel_label(ax, "d", x=-.34, title="S0-to-S3 burden-band transitions", title_dx=.22)
    export(fig, output, "fig_02_dynamic_stress_response")


# ---------------------------------------------------------------------------------------------
# Figure 5. Income and housing configurations of hidden exposure
# ---------------------------------------------------------------------------------------------

GROUP_STYLE = {"hidden": dict(marker="o", color=ORANGE), "visible": dict(marker="s", color=BLUE),
               "comparison": dict(marker="D", color="#7A7A7A")}
BLOCK_COLOURS = {"income_tail": ORANGE, "housing_need_fabric": GREEN, "fuel_price_transmission": BLUE,
                 "tenure_limited_control_proxy": PURPLE}


REGION_TWO_LINES = {"North East": "North\nEast", "North West": "North\nWest", "Yorkshire and The Humber": "Yorkshire\n& Humber",
                    "East Midlands": "East\nMidlands", "West Midlands": "West\nMidlands", "East of England": "East of\nEngland",
                    "London": "London", "South East": "South\nEast", "South West": "South\nWest"}
MATRIX_ROWS = [("income_mean", "Average income"), ("income_p10", "Lower-end income"), ("floor_area", "Home size"),
               ("low_efficiency", "Low efficiency"), ("private_renting", "Private renting")]


def _pale(colour, weight=.58):
    """Blend a colour towards white."""
    rgb = np.array(mpl.colors.to_rgb(colour))
    return tuple(rgb + (1 - rgb) * weight)


def regional_profile_statistics():
    """Regional group means and pooled neighbourhood standard deviations for Figure 5."""
    if na.PUBLIC_DATA:
        profiles = pd.read_csv(na.DERIVED / "regional-profiles.csv")
        point = profiles.pivot(index=["region", "group"], columns="variable", values="mean")
        spread = pd.read_csv(na.DERIVED / "housing-profile-standard-deviations.csv").set_index("variable")["sd"]
        return point, spread
    frame = na.neighbourhoods()
    a = frame[frame.assessable & frame.group.isin(["hidden", "visible", "comparison"])].copy()
    profiles = profile_columns(a)
    profiles["regional_price_effect"] = (a[["increment_gas_actual", "increment_electricity_actual", "increment_standing_actual"]].sum(axis=1)
                                         - a[["increment_gas_common", "increment_electricity_common", "increment_standing_common"]].sum(axis=1))
    a = a.assign(**profiles)
    variables = [v for v, _ in MATRIX_ROWS] + ["increment_gas_common", "increment_electricity_common", "regional_price_effect"]
    point = a.groupby(["region", "group"])[variables].mean()      # equal weight to neighbourhoods within each region and group
    spread = a[[v for v, _ in MATRIX_ROWS]].std()
    return point, spread


def figure_5(output: Path) -> None:
    point, spread = regional_profile_statistics()
    regions = na.REGIONS

    fig = plt.figure(figsize=(7.20, 5.45))
    left, width = .158, .827

    # a, standardised differences between hidden areas and the two reference groups
    cmap = mpl.colors.LinearSegmentedColormap.from_list("difference", ["#0B5C8C", "#7DB8D8", "#F7F7F7", "#F2C36B", "#C77F00"])
    norm = mpl.colors.Normalize(-1.0, 1.0)
    for reference, heading, bottom in (("comparison", "Relative to\ncomparison areas", .660), ("visible", "Relative to\nvisible areas", .422)):
        ax = fig.add_axes([left, bottom, width, .182])
        values = np.array([[(point.at[(region, "hidden"), variable] - point.at[(region, reference), variable]) / spread[variable]
                            for region in regions] for variable, _ in MATRIX_ROWS])
        ax.pcolormesh(np.arange(len(regions) + 1), np.arange(len(MATRIX_ROWS) + 1), values, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.4)
        ax.set_xlim(0, len(regions)); ax.set_ylim(len(MATRIX_ROWS), 0)
        ax.set_yticks(np.arange(len(MATRIX_ROWS)) + .5, [label for _, label in MATRIX_ROWS], fontsize=6.6)
        ax.set_xticks([])
        ax.tick_params(axis="both", length=0, pad=4)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(.012, bottom + .189, heading, fontsize=6.8, fontweight="bold", va="bottom", linespacing=1.1)
        if reference == "comparison":
            for j, region in enumerate(regions):
                ax.text(j + .5, -.12, REGION_TWO_LINES[region], ha="center", va="bottom", fontsize=6.2, linespacing=1.05, clip_on=False)
    fig.text(.012, .978, "a", fontsize=10, fontweight="bold", va="top")
    fig.text(.042, .975, "Income and housing in hidden areas", fontsize=8.2, fontweight="bold", va="top")
    cax = fig.add_axes([.780, .945, .140, .017])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[-1, 0, 1], extend="both")
    bar.ax.set_xticklabels(["−1 s.d.", "0", "+1 s.d."])
    bar.ax.tick_params(labelsize=6.0, length=2, width=.5, pad=1.5)
    bar.outline.set_linewidth(.4)
    fig.text(.766, .9535, "Lower in hidden areas", fontsize=6.2, va="center", ha="right")
    fig.text(.934, .9535, "Higher", fontsize=6.2, va="center", ha="left")

    # b, fuel-cost increments by region and group, in the same region columns
    ax = fig.add_axes([left, .092, width, .232])
    order = [("hidden", ORANGE, -.27), ("visible", BLUE, 0), ("comparison", "#8A8A8A", .27)]
    for j, region in enumerate(regions):
        for group, colour, offset in order:
            gas = point.at[(region, group), "increment_gas_common"]
            electricity = point.at[(region, group), "increment_electricity_common"]
            x = j + .5 + offset
            ax.bar(x, gas, width=.24, color=colour, zorder=2)
            ax.bar(x, electricity, bottom=gas, width=.24, color=_pale(colour), zorder=2)
            actual = gas + electricity + point.at[(region, group), "regional_price_effect"]
            ax.plot([x - .135, x + .135], [actual, actual], color=DARK, lw=1.0, zorder=4)
    ax.set_xlim(0, len(regions)); ax.set_ylim(0, 1560)
    ax.set_xticks(np.arange(len(regions)) + .5, [REGION_TWO_LINES[r] for r in regions], fontsize=6.2)
    ax.set_yticks([0, 500, 1000, 1500], ["0", "500", "1,000", "1,500"])
    ax.set_ylabel("Cost increment (£ / year)")
    ax.tick_params(axis="x", length=0, pad=3)
    clean_axes(ax, "y")
    box = ax.get_position()
    fig.text(.012, box.y1 + .028, "b", fontsize=10, fontweight="bold", va="bottom")
    fig.text(.042, box.y1 + .031, "Fuel costs and regional prices", fontsize=8.2, fontweight="bold", va="bottom")
    fig.legend(handles=[Patch(facecolor=ORANGE, label="Hidden"), Patch(facecolor=BLUE, label="Visible"), Patch(facecolor="#8A8A8A", label="Comparison"),
                        Patch(facecolor="#5E5E5E", label="Gas"), Patch(facecolor=_pale("#5E5E5E"), label="Electricity"),
                        Line2D([0], [0], color=DARK, lw=1.0, label="With regional tariffs")],
               loc="lower right", bbox_to_anchor=(.985, box.y1 + .026), ncol=6, frameon=False, fontsize=6.4, handlelength=1.2, columnspacing=1.1,
               handletextpad=.4, borderaxespad=0)
    export(fig, output, "fig_05_associative_structure")


# ---------------------------------------------------------------------------------------------
# Figure 7. Conditions for recurrence: the mechanism plane and the heating mixes of other systems
# ---------------------------------------------------------------------------------------------

# Heating-mix groups in which the observed authorities are summarised in panel b (share of homes with electric main heating).
AUTHORITY_MIX_EDGES = [0, .05, .08, .11, .14, .18, .24, 1]
REORDER_STYLE = {"gas": dict(color=DARK, ls=(0, (4, 2)), marker="s", size=3.4, label="Gas ×3"),
                 "electricity": dict(color=GREEN, ls="-", marker="*", size=5.6, label="Electricity ×3"),
                 "current": dict(color=BLUE, ls=(0, (1, 1.2)), marker="D", size=3.2, label="January–March 2027 tariffs")}


def authority_mix_groups(observed: pd.DataFrame | None = None) -> pd.DataFrame:
    """Observed authorities grouped by heating mix: mean and interquartile range of the replaced share under each stress."""
    observed = na.authority_reordering() if observed is None else observed
    groups = observed.groupby(pd.cut(observed.electric_heating_share, AUTHORITY_MIX_EDGES), observed=True)
    table = groups.agg(authorities=("ladcd", "size"), share=("electric_heating_share", "mean"))
    for key in na.REORDER_STATES:
        column = groups["replaced_" + key]
        table[key], table[key + "_low"], table[key + "_high"] = column.mean(), column.quantile(.25), column.quantile(.75)
    return table.reset_index(drop=True)


def figure_7(output: Path) -> None:
    frame = na.neighbourhoods()
    core = frame[frame.core_properties.gt(0)]
    a = frame[frame.assessable]
    reference = pd.read_csv(na.EXTENSION / "england-reference-tariff.csv").set_index(["scenario_id", "fuel"])["unit_rate_p_per_kwh_inc_vat"]
    g7 = reference[("S7", "gas")] / reference[("S0", "gas")]
    e7 = reference[("S7", "electricity")] / reference[("S0", "electricity")]
    fig = plt.figure(figsize=(7.20, 3.75))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.16], left=.075, right=.988, top=.80, bottom=.155, wspace=.27)

    ax = fig.add_subplot(grid[0])
    ax.hexbin(core.electricity_share_s0.clip(.01, .99), core.p90_S0, gridsize=58, yscale="log", bins="log", cmap="Greys", mincnt=1,
              linewidths=0, rasterized=True, vmax=2500)
    s = np.linspace(0, 1, 300)
    ax.axhline(.10, color="#555555", lw=.7, ls=":")
    ax.plot(s, .10 / (1 + 2 * (1 - s)), color=DARK, lw=1.2, ls=(0, (4, 2)))
    ax.plot(s, .10 / (1 + 2 * s), color=GREEN, lw=1.2)
    ax.plot(s, .10 / (g7 * (1 - s) + e7 * s), color=BLUE, lw=1.2, ls=(0, (1, 1.2)))
    ax.text(.985, .104, "burden of 10%", ha="right", va="bottom", fontsize=6.0, color="#555555")
    for share, label in ((.10, "gas-heated\nneighbourhood"), (.72, "electrically heated\nneighbourhood")):
        start = .034
        for dx, factor, marker, colour, size in ((-.022, 1 + 2 * (1 - share), "s", DARK, 4.0), (.022, 1 + 2 * share, "*", GREEN, 6.0)):
            ax.annotate("", xy=(share + dx, start * factor), xytext=(share + dx, start),
                        arrowprops=dict(arrowstyle="-", color=colour, lw=1.0, shrinkA=0, shrinkB=0), zorder=6)
            ax.plot(share + dx, start * factor, marker=marker, color=colour, markersize=size, zorder=7)
        ax.plot(share, start * (g7 * (1 - share) + e7 * share), marker="D", markersize=3.8, markerfacecolor="white", markeredgecolor=BLUE,
                markeredgewidth=.9, zorder=7)
        ax.plot(share, start, marker="o", markersize=4.2, markerfacecolor="white", markeredgecolor=DARK, markeredgewidth=.9, zorder=8)
        ax.text(share + (.03 if share < .5 else 0), start * .84, label, ha="center", va="top", fontsize=5.8, color="#333333", linespacing=.95)
    below = a[~a.official_high]
    for key, style in (("retained", dict(marker="o", mfc=ORANGE, mec=HIDDEN_OUTLINE)), ("entering", dict(marker="^", mfc=GREEN, mec="#00664D")),
                       ("exiting", dict(marker="o", mfc="white", mec=ORANGE))):
        g = below[below.electricity_3x_membership.eq(key)]
        ax.plot(g.electricity_share_s0.median(), g.p90_S0.median(), ls="none", markersize=5.2, markeredgewidth=.9, zorder=9, **style)
    ax.set_xlim(0, 1); ax.set_ylim(.014, .32)
    ax.set_yticks([.02, .05, .10, .20], ["2%", "5%", "10%", "20%"]); ax.minorticks_off()
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Electricity share of required energy cost (%)")
    ax.set_ylabel("Lower-end burden at 2021 prices")
    clean_axes(ax)
    ax.legend(handles=[Line2D([0], [0], marker="s", color=DARK, lw=1.1, ls=(0, (4, 2)), markersize=3.8, label="Gas ×3"),
                       Line2D([0], [0], marker="*", color=GREEN, lw=1.1, markersize=5.6, label="Electricity ×3"),
                       Line2D([0], [0], marker="D", color=BLUE, lw=1.1, ls=(0, (1, 1.2)), markerfacecolor="white", markeredgecolor=BLUE, markersize=3.8,
                              label="January–March 2027 unit rates"),
                       Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markeredgecolor=HIDDEN_OUTLINE, markersize=4.6, label="Retained (median)"),
                       Line2D([0], [0], marker="^", color="none", markerfacecolor=GREEN, markeredgecolor="#00664D", markersize=4.6, label="Entering (median)"),
                       Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=ORANGE, markersize=4.6, label="Exiting (median)")],
              loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False, fontsize=6.0, columnspacing=1.0, handletextpad=.4, labelspacing=.3)
    ax.text(-.19, 1.30, "a", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
    ax.text(-.09, 1.295, "Price shocks lift neighbourhoods by fuel share", transform=ax.transAxes, fontsize=8.2, fontweight="bold", va="top")

    # Panel b: each authority, county or departement is a housing system; the two facets are the two threefold stresses.
    import other_systems
    cell = grid[1].subgridspec(2, 1, hspace=.10)
    systems = na.assembled_systems("matched")
    centre, low, high = (systems[systems.case.eq(name)].set_index("target_share") for name in ("median", "low", "high"))
    elsewhere = other_systems.load()[0]
    sources = [(authority_mix_groups(), dict(marker="o", markersize=3.9, markerfacecolor="white", markeredgecolor="#333333"), "#333333", "English authorities"),
               (other_systems.groups(elsewhere, "united_states"), dict(marker="s", markersize=3.5, markerfacecolor=BLUE, markeredgecolor=BLUE), BLUE, "United States counties"),
               (other_systems.groups(elsewhere, "france"), dict(marker="^", markersize=4.3, markerfacecolor=PURPLE, markeredgecolor=PURPLE), PURPLE, "French départements")]
    top = 56
    # National shares of homes with electric main heating; neighbouring systems share one column and one label.
    columns = [([name for name, _ in na.NATIONAL_ELECTRIC_HEATING[:3]], [value for _, value in na.NATIONAL_ELECTRIC_HEATING[:3]], "center")]
    columns += [([name], [value], align) for (name, value), align in zip(na.NATIONAL_ELECTRIC_HEATING[3:], ("right", "left", "center"))]
    facets = []
    for row, key in enumerate(("electricity", "gas")):
        ax = fig.add_subplot(cell[row])
        facets.append(ax)
        style = REORDER_STYLE[key]
        for names, shares, align in columns:
            ax.axvspan(min(shares) - .9, max(shares) + .9, color="#E4EAF1", lw=0, zorder=0)
            if row == 0:
                anchor = {"center": np.mean(shares), "right": max(shares) + .9, "left": min(shares) - .9}[align]
                ax.text(anchor, top * 1.04, "\n".join(name.replace("United States", "United\nStates") for name in names), ha=align, va="bottom",
                        fontsize=6.2, color=DARK, linespacing=1.05, clip_on=False)
        ax.fill_between(100 * low.index, 100 * low["replaced_" + key], 100 * high["replaced_" + key], color=style["color"], alpha=.13, lw=0, zorder=1)
        ax.plot(100 * centre.index, 100 * centre["replaced_" + key], color=style["color"], ls=style["ls"], lw=1.2, zorder=3)
        for table, marker, colour, _ in sources:
            ax.errorbar(100 * table.share, 100 * table[key], yerr=[100 * (table[key] - table[key + "_low"]).clip(lower=0),
                                                                  100 * (table[key + "_high"] - table[key]).clip(lower=0)],
                        fmt="none", ecolor=colour, elinewidth=.7, zorder=5)
            ax.plot(100 * table.share, 100 * table[key], ls="none", markeredgewidth=.9, zorder=6, **marker)
        ax.plot(3.2, top * .915, ls="none", marker=style["marker"], markersize=style["size"] + .2, color=style["color"], zorder=6)
        ax.text(5.6, top * .915, style["label"], ha="left", va="center", fontsize=7.0, fontweight="bold", color=DARK)
        ax.set_xlim(0, 92); ax.set_ylim(0, top)
        ax.set_xticks([0, 20, 40, 60, 80]); ax.set_yticks([0, 20, 40])
        clean_axes(ax, "y")
    facets[0].tick_params(axis="x", labelbottom=False)
    facets[1].set_xlabel("Homes with electric main heating in the housing system (%)")
    frame_axis = fig.add_subplot(grid[1], frameon=False)
    frame_axis.set_xticks([]); frame_axis.set_yticks([])
    frame_axis.set_ylabel("Most exposed quarter replaced (%)", labelpad=17)
    handles = [Line2D([0], [0], color="#555555", lw=1.2, label="Assembled systems"),
               Patch(facecolor="#777777", alpha=.24, lw=0, label="Range of authority conditions")]
    handles += [Line2D([0], [0], color=colour, lw=.7, label=label, **marker) for _, marker, colour, label in sources]
    facets[0].legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.345), ncol=3, frameon=False, fontsize=6.0, columnspacing=.9,
                     handlelength=1.8, handletextpad=.4, labelspacing=.25, borderpad=0, borderaxespad=0)
    frame_axis.text(-.17, 1.30, "b", transform=frame_axis.transAxes, fontsize=10, fontweight="bold", va="top")
    frame_axis.text(-.08, 1.295, "Heating mix sets which shock reorders exposure", transform=frame_axis.transAxes, fontsize=8.2, fontweight="bold", va="top")
    export(fig, output, "fig_07_recurrence_conditions")


FIGURES = {1: figure_1, 2: figure_2, 3: figure_3, 4: figure_4, 5: figure_5, 6: figure_6, 7: figure_7}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", type=int, nargs="*")
    args = parser.parse_args()
    configure_style()
    for number, function in FIGURES.items():
        if not args.only or number in args.only:
            function(args.output)
            print("figure", number)
