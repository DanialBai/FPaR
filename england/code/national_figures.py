"""Figure styling, spatial data and profile statistics for the restated analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import national_analysis as na

GREY, LIGHT_GREY, DARK = "#8C8C8C", "#E6E6E6", "#222222"

ORANGE, HIDDEN_OUTLINE, PALE_ORANGE = "#E69F00", "#8C510A", "#F7DDAF"

BLUE, PALE_BLUE, GREEN, PURPLE = "#0072B2", "#DCE6EC", "#009E73", "#CC79A7"

NOT_ASSESSABLE = "#F2F2F2"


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

PROFILE_PANELS = [("electric_heating", "Electric heating", "% of homes", 100), ("flats", "Flats", "% of homes", 100),
                  ("built_after_1990", "Built after 1990", "% of homes", 100), ("low_efficiency", "Low efficiency", "% of homes", 100),
                  ("private_renting", "Private renting", "% of homes", 100), ("income_p10", "Lower-end income", "£ thousands / year", 1e-3),
                  ("increment_gas_common", "Gas cost increment", "£ / year", 1), ("increment_electricity_common", "Electricity cost increment", "£ / year", 1)]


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

MATRIX_ROWS = [("income_mean", "Average income"), ("income_p10", "Lower-end income"), ("floor_area", "Home size"),
               ("low_efficiency", "Low efficiency"), ("private_renting", "Private renting")]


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


def threshold_panel(output: Path) -> None:
    """Draw the baseline-burden threshold panel used at the left of Figure 4."""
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
    # Standing charges stay fixed when unit rates change; curves use the median fixed share of S0 burden.
    phi = float((core.burden_fixed_s0.fillna(0) / core.p90_S0).median()) if "burden_fixed_s0" in core else 0.0
    s = np.linspace(0, 1 - phi, 300)
    ax.axhline(.10, color="#555555", lw=.7, ls=":")
    ax.plot(s, .10 / (1 + 2 * (1 - s - phi)), color=DARK, lw=1.2, ls=(0, (4, 2)))
    ax.plot(s, .10 / (1 + 2 * s), color=GREEN, lw=1.2)
    ax.plot(s, .10 / (g7 * (1 - s - phi) + e7 * s + phi), color=BLUE, lw=1.2, ls=(0, (1, 1.2)))
    ax.text(.985, .104, "burden of 10%", ha="right", va="bottom", fontsize=6.0, color="#555555")
    for share, label in ((.10, "gas-heated\nneighbourhood"), (.72, "electrically heated\nneighbourhood")):
        start = .034
        for dx, factor, marker, colour, size in ((-.022, 1 + 2 * (1 - share - phi), "s", DARK, 4.0), (.022, 1 + 2 * share, "*", GREEN, 6.0)):
            ax.annotate("", xy=(share + dx, start * factor), xytext=(share + dx, start),
                        arrowprops=dict(arrowstyle="-", color=colour, lw=1.0, shrinkA=0, shrinkB=0), zorder=6)
            ax.plot(share + dx, start * factor, marker=marker, color=colour, markersize=size, zorder=7)
        ax.plot(share, start * (g7 * (1 - share - phi) + e7 * share + phi), marker="D", markersize=3.8, markerfacecolor="white", markeredgecolor=BLUE,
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

    # The manuscript places the left 249 points of this drawing on a prescribed canvas.
    # These inch coordinates retain its origin and vertical padding at the printed scale.
    from matplotlib.transforms import Bbox
    canvas = Bbox.from_bounds(-0.00945668135, 0.20487847222, 249 / 72, 3.56074652778)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "threshold-panel.pdf", dpi=300, bbox_inches=canvas)
    plt.close(fig)
