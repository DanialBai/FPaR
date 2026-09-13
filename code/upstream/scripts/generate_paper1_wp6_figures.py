"""Generate Paper 1 Figures 3--5 and Supplementary Figures S4, S7 and S10.

The script resolves the WP5 canonical pointer rather than accepting an arbitrary
run directory.  It exports editable SVG/PDF files, a 300-dpi PNG review copy, a
300-dpi TIFF, compact source-data tables, and a provenance/QA
manifest for each manuscript or supplementary figure. The former main-text
exposure landscape is retained as Figure S4 after the dynamic-response result
was promoted to main-text Figure 2. Figure 3 shows the primary hidden-exposure
classification; the fixed-group S0--S3 threshold-entry paths are reported only in
the Supplementary Information table. Figure 4 maps the same fixed
hidden/visible/other classes, while Figure 5 presents associative structure with
thresholded profiles as supporting evidence. Figure S7 maps first high-burden
entry outside the locally high official fuel-poverty band. Full threshold-class
sensitivity remains in Supplementary Fig. S3. Figure S10 preserves the continuous
gap maps. Both spatial-statistics panels test the continuous gap, not map classes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
DYNAMIC_ROOT = ANALYSIS_ROOT / "outputs" / "six_area_dynamic_stress_response_v2"
DEFAULT_WRITING_ROOT = ANALYSIS_ROOT.parent / "Household Fuel Price Risk Paper"
WP5_ROOT = ANALYSIS_ROOT / "outputs" / "six_area_hidden_fuel_price_exposure_v2"
GEOMETRY_PATH = (
    ANALYSIS_ROOT
    / "data"
    / "spatial"
    / "ons_lsoa_2021_bgc_v5"
    / "LSOA_2021_EW_BGC_V5.gpkg"
)
GEOMETRY_LAYER = "LSOA_2021_EW_BGC_V5"

LAD_ORDER = [
    "Bristol, City of",
    "Manchester",
    "Liverpool",
    "Birmingham",
    "Solihull",
    "Westminster",
]
LAD_SHORT = {
    "Bristol, City of": "Bristol",
    "Manchester": "Manchester",
    "Liverpool": "Liverpool",
    "Birmingham": "Birmingham",
    "Solihull": "Solihull",
    "Westminster": "Westminster",
}
LAD_COLORS = {
    "Bristol, City of": "#0072B2",
    "Manchester": "#E69F00",
    "Liverpool": "#009E73",
    "Birmingham": "#D55E00",
    "Solihull": "#CC79A7",
    "Westminster": "#56B4E9",
}

GREY = "#8C8C8C"
LIGHT_GREY = "#E6E6E6"
DARK = "#222222"
ORANGE = "#E69F00"
HIDDEN_OUTLINE = "#8C510A"
PALE_ORANGE = "#F7DDAF"
RED = "#A50026"
BLUE = "#0072B2"
PALE_BLUE = "#DCE6EC"
STAGE_ORDER = ["already_at_S0", "first_at_S1", "first_at_S2", "first_at_S3", "below_through_S3"]
SCENARIO_ORDER = ["S0", "S1", "S2", "S3"]
HIDDEN_GROUP_ORDER = ["hidden_high_fpar", "visible_high_fpar", "other_below_high_official"]
HIDDEN_GROUP_LABELS = {
    "hidden_high_fpar": "Hidden high-FPaR",
    "visible_high_fpar": "Visible high-FPaR",
    "other_below_high_official": "Comparison",
}
HIDDEN_GROUP_COLORS = {
    "hidden_high_fpar": ORANGE,
    "visible_high_fpar": BLUE,
    "other_below_high_official": GREY,
}
SPATIAL_CLASS_LABELS = {
    "hidden_high_fpar": "Hidden fuel-price exposure",
    "visible_high_fpar": "Visible high FPaR",
    "other_assessable": "Other assessable LSOA",
    "not_assessable": "Not assessable",
}
SPATIAL_CLASS_COLORS = {
    "hidden_high_fpar": ORANGE,
    "visible_high_fpar": BLUE,
    "other_assessable": LIGHT_GREY,
    "not_assessable": "#F2F2F2",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.5,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.65,
            "axes.edgecolor": DARK,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "lines.linewidth": 1.0,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )


def clean_axes(ax: mpl.axes.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#D9D9D9", linewidth=0.45, alpha=0.8)
        ax.set_axisbelow(True)


def panel_label(ax: mpl.axes.Axes, label: str, x: float = -0.11, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=DARK,
    )


def resolve_inputs() -> tuple[dict, Path, dict, Path, dict[str, Path]]:
    pointer_path = WP5_ROOT / "canonical_run.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("qa_status") != "PASS":
        raise RuntimeError(f"WP5 canonical pointer is not PASS: {pointer}")
    run_dir = WP5_ROOT / pointer["relative_path"]
    dynamic_pointer_path = DYNAMIC_ROOT / "canonical_run.json"
    dynamic_pointer = json.loads(dynamic_pointer_path.read_text(encoding="utf-8"))
    if dynamic_pointer.get("qa_status") != "PASS":
        raise RuntimeError(f"Dynamic canonical pointer is not PASS: {dynamic_pointer}")
    dynamic_run_dir = DYNAMIC_ROOT / dynamic_pointer["relative_path"]
    dynamic_manifest = dynamic_run_dir / "qa" / "run_manifest.json"
    if sha256(dynamic_manifest) != dynamic_pointer["run_manifest_sha256"]:
        raise RuntimeError("Dynamic canonical manifest hash differs from pointer")
    analytical = run_dir / "analytical"
    paths = {
        "pointer": pointer_path,
        "dynamic_pointer": dynamic_pointer_path,
        "dynamic_manifest": dynamic_manifest,
        "lsoa_core": analytical / "lsoa_hidden_exposure_core.csv",
        "lsoa_crisis_reach": dynamic_run_dir / "analytical" / "lsoa_crisis_reach.csv",
        "lsoa_mechanism": analytical / "lsoa_mechanism_profile.csv",
        "lad_summary": analytical / "lad_hidden_exposure_summary.csv",
        "mechanisms": analytical / "mechanism_association_results.csv",
        "sensitivity": analytical / "classification_sensitivity_summary.csv",
        "spatial": analytical / "spatial_autocorrelation_summary.csv",
        "archetype": analytical / "archetype_hidden_exposure_summary.csv",
        "geometry": GEOMETRY_PATH,
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing canonical figure inputs: " + ", ".join(missing))
    return pointer, run_dir, dynamic_pointer, dynamic_run_dir, paths


def load_data(paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    return {
        "crisis": pd.read_csv(paths["lsoa_crisis_reach"]),
        "core": pd.read_csv(paths["lsoa_core"]),
        "mechanism": pd.read_csv(paths["lsoa_mechanism"]),
        "lad": pd.read_csv(paths["lad_summary"]),
        "association": pd.read_csv(paths["mechanisms"]),
        "sensitivity": pd.read_csv(paths["sensitivity"]),
        "spatial": pd.read_csv(paths["spatial"]),
        "archetype": pd.read_csv(paths["archetype"]),
    }


def export_figure(fig: mpl.figure.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix, dpi, kwargs in [
        (".svg", 300, {}),
        (".pdf", 300, {}),
        (".png", 300, {}),
        # Vector PDF/SVG files are the submission masters.  The colour TIFF is
        # retained as a 300-dpi journal-compatible fallback because the local
        # Pillow/libtiff build exits while invoking compressed TIFF codecs.
        (".tiff", 300, {}),
    ]:
        target = output_dir / f"{stem}{suffix}"
        fig.savefig(target, dpi=dpi, bbox_inches="tight", pad_inches=0.04, **kwargs)
        if suffix == ".svg":
            clean_svg = "\n".join(line.rstrip() for line in target.read_text(encoding="utf-8").splitlines()) + "\n"
            target.write_text(clean_svg, encoding="utf-8")
        outputs.append(target)
    plt.close(fig)
    return outputs


def derive_hidden_dynamics(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Derive fixed-group crisis reach without modifying canonical outputs."""
    core = data["core"].copy()
    crisis = data["crisis"].copy()
    if core["lsoa21cd"].duplicated().any() or crisis["lsoa21cd"].duplicated().any():
        raise RuntimeError("LSOA dynamic join keys are not unique")

    lsoa = crisis.merge(
        core[["lsoa21cd", "official_FP_P75_threshold"]],
        on="lsoa21cd",
        how="left",
        validate="one_to_one",
    )
    assessable = lsoa["hidden_exposure_assessability_status"].ne("hidden_exposure_not_assessable")
    if lsoa.loc[assessable, "official_FP_P75_threshold"].isna().any():
        raise RuntimeError("Assessable dynamic LSOAs are missing official-fuel-poverty thresholds")
    high_fpar = lsoa["high_future_risk"].eq(True)
    hidden = lsoa["hidden_fuel_price_exposure_broad"].eq(True)
    official_high = lsoa["official_fuel_poverty_rate_2024"].ge(lsoa["official_FP_P75_threshold"])

    lsoa["official_high_band"] = official_high
    lsoa["hidden_group_id"] = pd.Series(pd.NA, index=lsoa.index, dtype="object")
    lsoa.loc[assessable & hidden, "hidden_group_id"] = "hidden_high_fpar"
    lsoa.loc[assessable & high_fpar & official_high, "hidden_group_id"] = "visible_high_fpar"
    lsoa.loc[assessable & ~high_fpar & ~official_high, "hidden_group_id"] = "other_below_high_official"
    lsoa.loc[assessable & ~high_fpar & official_high, "hidden_group_id"] = "high_official_not_high_fpar"

    expected_group_counts = {
        "hidden_high_fpar": 182,
        "visible_high_fpar": 259,
        "other_below_high_official": 1131,
        "high_official_not_high_fpar": 182,
    }
    observed_group_counts = lsoa.loc[assessable, "hidden_group_id"].value_counts().to_dict()
    if observed_group_counts != expected_group_counts:
        raise RuntimeError(f"Unexpected fixed LSOA groups: {observed_group_counts}")

    group_records: list[dict[str, object]] = []
    for group_id in HIDDEN_GROUP_ORDER:
        subset = lsoa[lsoa["hidden_group_id"].eq(group_id)]
        group_count = len(subset)
        for scenario_id in SCENARIO_ORDER:
            reached_count = int(subset[f"mean_burden_p90_{scenario_id}"].ge(0.10).sum())
            group_records.append(
                {
                    "group_id": group_id,
                    "group_label": HIDDEN_GROUP_LABELS[group_id],
                    "group_lsoa_count": group_count,
                    "scenario_id": scenario_id,
                    "reached_count": reached_count,
                    "cumulative_reached_share": reached_count / group_count,
                }
            )
    group_summary = pd.DataFrame(group_records)

    outside_high_official = assessable & ~official_high
    visibility_records: list[dict[str, object]] = []
    for scenario_id in SCENARIO_ORDER:
        reached = lsoa[f"mean_burden_p90_{scenario_id}"].ge(0.10)
        gap_count = int((outside_high_official & reached).sum())
        all_reached_count = int((assessable & reached).sum())
        visibility_records.append(
            {
                "scenario_id": scenario_id,
                "visibility_gap_lsoa_count": gap_count,
                "outside_high_official_lsoa_count": int(outside_high_official.sum()),
                "share_of_outside_high_official": gap_count / int(outside_high_official.sum()),
                "all_reached_assessable_lsoa_count": all_reached_count,
                "share_of_all_reached_assessable": gap_count / all_reached_count,
            }
        )
    visibility_summary = pd.DataFrame(visibility_records)

    stage_labels = {
        "already_at_S0": "Reached at S0",
        "first_at_S1": "First at S1",
        "first_at_S2": "First at S2",
        "first_at_S3": "First at S3",
        "below_through_S3": "Below through S3",
    }
    lsoa["entry_map_class"] = "Not assessable"
    lsoa.loc[assessable & official_high, "entry_map_class"] = "High official FP band"
    for stage_id, label in stage_labels.items():
        lsoa.loc[outside_high_official & lsoa["first_crossing_stage"].eq(stage_id), "entry_map_class"] = label
    lsoa["bounded_support"] = lsoa["hidden_exposure_assessability_status"].eq(
        "hidden_exposure_assessable_bounded_support"
    )

    return {
        "hidden_group_summary": group_summary,
        "visibility_gap_summary": visibility_summary,
        "visibility_entry_lsoa": lsoa,
    }



def make_figure_2(data: dict[str, pd.DataFrame], output_dir: Path, source_dir: Path) -> list[Path]:
    core = data["core"].copy()
    mech = data["mechanism"].copy()
    arch = data["archetype"].copy()
    assessable = core[core["hidden_exposure_assessability_status"] != "hidden_exposure_not_assessable"].copy()

    source_cols = [
        "lsoa21cd",
        "ladnm",
        "mean_property_FPaR_P90_core_eligible",
        "high_future_risk",
        "hidden_exposure_assessability_status",
    ]
    assessable[source_cols].to_csv(source_dir / "fig_s04a_lsoa_fpar_distribution.csv", index=False)
    mech_cols = [
        "lsoa21cd",
        "ladnm",
        "core_mean_property_baseline_burden_P90",
        "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
        "property_count",
    ]
    mech[mech_cols].to_csv(source_dir / "fig_s04b_burden_components.csv", index=False)

    parsed = arch["archetype"].str.split("|", expand=True)
    arch = arch.assign(
        dwelling=parsed[0], epc=parsed[1], tenure=parsed[2], fuel=parsed[3]
    )
    tail = arch[
        (arch["dwelling"] == "house")
        & (arch["epc"] == "E_G")
        & (arch["fuel"] == "mains_gas")
        & (arch["tenure"].isin(["owner_occupied", "private_rented", "social_rented"]))
        & (arch["archetype_publication_status"] == "publishable")
    ].copy()
    tail[
        [
            "ladnm",
            "tenure",
            "property_count",
            "mean_property_FPaR_P90",
            "archetype_publication_status",
        ]
    ].to_csv(source_dir / "fig_s04c_eg_gas_house_archetypes.csv", index=False)

    fig = plt.figure(figsize=(7.20, 4.75), constrained_layout=False)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.03, 1.0], height_ratios=[1, 1], hspace=0.52, wspace=0.34)
    ax_a = fig.add_subplot(grid[:, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 1])

    # a: LAD-specific LSOA distributions.
    positions = np.arange(len(LAD_ORDER))
    values = [
        assessable.loc[assessable["ladnm"] == lad, "mean_property_FPaR_P90_core_eligible"].dropna().to_numpy()
        for lad in LAD_ORDER
    ]
    violins = ax_a.violinplot(values, positions=positions, vert=False, widths=0.72, showextrema=False)
    for body, lad in zip(violins["bodies"], LAD_ORDER):
        body.set_facecolor(LAD_COLORS[lad])
        body.set_edgecolor("none")
        body.set_alpha(0.30)
    for pos, vals, lad in zip(positions, values, LAD_ORDER):
        q25, med, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
        beyond = int((vals > 0.50).sum())
        ax_a.plot([q25, q75], [pos, pos], color=LAD_COLORS[lad], lw=3.3, solid_capstyle="butt")
        ax_a.plot(med, pos, marker="o", ms=4.2, color="white", markeredgecolor=LAD_COLORS[lad], mew=1.1)
        ax_a.text(
            0.505,
            pos,
            f"n={len(vals)}" + (f"; {beyond}>50%" if beyond else ""),
            va="center",
            ha="right",
            fontsize=6.2,
            color="#555555",
        )
        if beyond:
            ax_a.plot(0.513, pos, marker=">", ms=3.2, color=LAD_COLORS[lad], clip_on=False)
    ax_a.set_yticks(positions, [LAD_SHORT[lad] for lad in LAD_ORDER])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.04, 0.52)
    ax_a.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_a.set_xlabel("LSOA mean Fuel Price-at-Risk, P90")
    ax_a.set_title("Within-area distributions", loc="left", fontweight="bold")
    clean_axes(ax_a, "x")
    panel_label(ax_a, "a", x=-0.18, y=1.015)

    # b: baseline burden and stress amplification.
    x = mech["core_mean_property_baseline_burden_P90"]
    y = mech["mean_property_BurdenUpliftAtRisk_P90_core_eligible"]
    ax_b.scatter(x, y, s=7, color="#B3B3B3", alpha=0.42, linewidths=0, rasterized=True)
    core_high = core.set_index("lsoa21cd")["high_future_risk"]
    high = mech["lsoa21cd"].map(core_high).eq(True)
    ax_b.scatter(x[high], y[high], s=9, color=ORANGE, alpha=0.68, linewidths=0, rasterized=True)
    ax_b.axvline(0.10, color="#666666", lw=0.7, ls=(0, (3, 2)))
    ax_b.set_xlim(0, min(0.42, np.nanquantile(x, 0.995) * 1.05))
    ax_b.set_ylim(0, min(0.45, np.nanquantile(y, 0.995) * 1.05))
    ax_b.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_b.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_b.set_xlabel("Baseline burden, P90")
    ax_b.set_ylabel("Burden uplift at risk, P90")
    ax_b.set_title("Baseline exposure and shock amplification", loc="left", fontweight="bold")
    b_legend = ax_b.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markeredgecolor="none", markersize=4, label="Within-LAD upper-risk quartile"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#B3B3B3", markeredgecolor="none", markersize=4, label="Other assessable LSOA"),
        ],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.025),
        handletextpad=0.4,
        borderpad=0,
        borderaxespad=0,
    )
    clean_axes(ax_b, "both")
    panel_label(ax_b, "b", x=-0.14, y=1.04)

    # Keep the in-panel legend in a genuinely empty part of the scatter, not
    # merely at a nominal corner that can conceal LSOA observations.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_box = b_legend.get_window_extent(renderer=renderer)
    display_points = ax_b.transData.transform(np.column_stack([x.to_numpy(), y.to_numpy()]))
    finite = np.isfinite(display_points).all(axis=1)
    margin = 3.0
    covered = finite & (
        (display_points[:, 0] >= legend_box.x0 - margin)
        & (display_points[:, 0] <= legend_box.x1 + margin)
        & (display_points[:, 1] >= legend_box.y0 - margin)
        & (display_points[:, 1] <= legend_box.y1 + margin)
    )
    if covered.any():
        raise RuntimeError(
            "Figure 2b legend overlaps "
            f"{int(covered.sum())} plotted LSOA point(s)"
        )

    # c: recurring high-risk archetype across tenure proxies.
    tenure_order = ["owner_occupied", "private_rented", "social_rented"]
    tenure_labels = ["Owner-occupied", "Private rented", "Social rented"]
    heat = (
        tail.pivot(index="ladnm", columns="tenure", values="mean_property_FPaR_P90")
        .reindex(index=LAD_ORDER, columns=tenure_order)
    )
    im = ax_c.imshow(heat.to_numpy(), cmap="YlOrRd", norm=Normalize(0.20, 0.43), aspect="auto")
    ax_c.set_xticks(np.arange(3), tenure_labels, rotation=24, ha="right", rotation_mode="anchor")
    ax_c.set_yticks(np.arange(6), [LAD_SHORT[lad] for lad in LAD_ORDER])
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            value = heat.iloc[i, j]
            if pd.notna(value):
                ax_c.text(j, i, f"{100 * value:.1f}%", ha="center", va="center", fontsize=6.5, color="white" if value > 0.32 else DARK)
    ax_c.set_title("EPC E--G mains-gas houses", loc="left", fontweight="bold")
    ax_c.tick_params(length=0)
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.035, pad=0.025)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    cbar.set_label("Mean FPaR P90", fontsize=6.8)
    panel_label(ax_c, "c", x=-0.14, y=1.04)

    return export_figure(fig, output_dir, "fig_s04_exposure_landscape")


def make_figure_3(data: dict[str, pd.DataFrame], output_dir: Path, source_dir: Path) -> list[Path]:
    core = data["core"].copy()
    cols = [
        "lsoa21cd",
        "ladnm",
        "official_fuel_poverty_rate_2024",
        "mean_property_FPaR_P90_core_eligible",
        "hidden_exposure_assessability_status",
        "risk_P75_threshold",
        "official_FP_P75_threshold",
        "robust_visibility_misalignment",
        "high_future_risk",
        "hidden_fuel_price_exposure_broad",
        "threshold_stability_status",
    ]
    (
        core[cols]
        .rename(columns={"hidden_fuel_price_exposure_broad": "hidden_fuel_price_exposure"})
        .to_csv(source_dir / "fig_03_hidden_exposure_divergence.csv", index=False)
    )
    # The former panel g (fixed-group S0--S3 threshold-entry bars) was removed on
    # 2026-09-13; its values remain in Supplementary Table S26 and
    # table_hidden_fixed_group_entry.csv.  Remove the stale panel Source Data.
    (source_dir / "fig_03g_hidden_group_threshold_entry.csv").unlink(missing_ok=True)

    fig = plt.figure(figsize=(7.20, 4.90), constrained_layout=False)
    grid = fig.add_gridspec(
        3,
        3,
        height_ratios=[1.0, 1.0, 0.13],
        hspace=0.30,
        wspace=0.22,
    )
    axes = [fig.add_subplot(grid[idx // 3, idx % 3]) for idx in range(6)]
    xmin, xmax = 0.03, 0.31
    ymin, ymax = 0.03, 0.58

    for idx, (ax, lad) in enumerate(zip(axes, LAD_ORDER)):
        subset = core[
            (core["ladnm"] == lad)
            & (core["hidden_exposure_assessability_status"] != "hidden_exposure_not_assessable")
        ].copy()
        hidden = subset["hidden_fuel_price_exposure_broad"].eq(True)
        high_fpar = subset["high_future_risk"].eq(True)
        visible_high = high_fpar & ~hidden
        ordinary = ~high_fpar
        bounded = subset["hidden_exposure_assessability_status"].eq(
            "hidden_exposure_assessable_bounded_support"
        )

        risk_cut = float(subset["risk_P75_threshold"].iloc[0])
        fp75 = float(subset["official_FP_P75_threshold"].iloc[0])
        hidden_ymin = np.clip((risk_cut - ymin) / (ymax - ymin), 0.0, 1.0)
        ax.axvspan(
            xmin,
            fp75,
            ymin=hidden_ymin,
            ymax=1.0,
            color=PALE_ORANGE,
            alpha=0.32,
            linewidth=0,
            zorder=0,
        )

        x = subset["official_fuel_poverty_rate_2024"]
        y = subset["mean_property_FPaR_P90_core_eligible"]
        ax.scatter(x[ordinary], y[ordinary], s=9, color="#B8B8B8", alpha=0.58, linewidths=0, zorder=1)
        ax.scatter(x[visible_high], y[visible_high], s=14, color=PALE_BLUE, edgecolors=BLUE, alpha=0.90, linewidths=0.45, zorder=2)
        ax.scatter(x[hidden], y[hidden], s=16, color=PALE_ORANGE, edgecolors=ORANGE, alpha=0.98, linewidths=0.55, zorder=3)
        ax.scatter(x[bounded], y[bounded], s=24, facecolors="none", edgecolors="#666666", linewidths=0.65, zorder=4)

        ax.axhline(risk_cut, color=DARK, lw=0.75, ls=(0, (4, 2)), zorder=5)
        ax.axvline(fp75, color=DARK, lw=0.75, ls=(0, (4, 2)), zorder=5)
        ax.text(
            0.035,
            0.955,
            "Hidden\nexposure",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.8,
            fontweight="bold",
            color="#8A5700",
            linespacing=0.95,
        )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(LAD_SHORT[lad], loc="left", fontweight="bold")
        clean_axes(ax, "both")
        panel_label(ax, chr(ord("a") + idx), x=-0.16, y=1.04)
        if idx % 3 == 0:
            ax.set_ylabel("Prospective exposure")
        if idx >= 3:
            ax.set_xlabel("Official fuel poverty (2024)")

    legend_ax = fig.add_subplot(grid[2, :])
    legend_ax.set_axis_off()
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALE_ORANGE, markeredgecolor=ORANGE, markeredgewidth=0.6, markersize=4.8, label="Hidden fuel-price exposure"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALE_BLUE, markeredgecolor=BLUE, markeredgewidth=0.6, markersize=4.8, label="Visible high FPaR"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#B8B8B8", markeredgecolor="none", markersize=4.5, label="Other assessable LSOA"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#666666", markeredgewidth=0.8, markersize=5.2, label="Bounded support"),
    ]
    legend_ax.legend(
        handles=handles,
        loc="center",
        ncol=4,
        frameon=False,
        columnspacing=1.35,
        handletextpad=0.40,
    )

    fig.subplots_adjust(left=0.075, right=0.99, top=0.965, bottom=0.095)
    return export_figure(fig, output_dir, "fig_03_hidden_exposure_divergence")


PROFILE_LABELS = {
    "core_mean_property_baseline_burden_P90": "Baseline burden, P90",
    "mean_property_BurdenUpliftAtRisk_P90_core_eligible": "Stress burden uplift, P90",
    "mean_property_new_threshold_crossing_prob_gt_10_core_eligible": "New threshold crossing",
    "income_log_q90_q10_ratio": "Income P90/P10 ratio (log)",
    "income_q10_share_of_mean": "Q10 income / mean income",
    "tenure_proxy__social_rented": "Social-rented share",
    "tenure_proxy__private_rented": "Private-rented share",
    "epc_band__E_G": "EPC E–G share",
    "stock__energy_consumption_current__mean": "Modelled energy consumption",
    "stock__total_floor_area__mean": "Floor area",
    "mean_unit_gas_burden_contribution": "Gas-unit-price contribution",
    "mean_standing_total_burden_contribution": "Standing-charge contribution",
}

ASSOCIATION_BLOCK_LABELS = {
    "income_tail": "Income tail",
    "tenure_limited_control_proxy": "Tenure proxy",
    "housing_need_fabric": "Housing / fabric",
    "fuel_price_transmission": "Fuel transmission",
}
PROFILE_BLOCK_COLORS = {
    "exact_accounting": "#666666",
    "income_tail": ORANGE,
    "tenure_limited_control_proxy": "#CC79A7",
    "housing_need_fabric": "#009E73",
    "fuel_price_transmission": BLUE,
}


def make_figure_5_associative(data: dict[str, pd.DataFrame], output_dir: Path, source_dir: Path) -> list[Path]:
    """Publish the city-centred Figure 5 from its verified saved analysis."""
    from generate_paper1_city_mechanisms import RUN, publish
    return publish(RUN, output_dir.parents[1], verify_non_target=False)


def _make_figure_5_with_maintext_sensitivity_legacy(
    data: dict[str, pd.DataFrame],
    paths: dict[str, Path],
    output_dir: Path,
    source_dir: Path,
) -> tuple[list[Path], int, int]:
    """Retain the former main-text sensitivity layout for audit only."""
    core = data["core"].copy()
    sens = data["sensitivity"].copy()
    spatial = data["spatial"].copy()

    geometry = gpd.read_file(paths["geometry"], layer=GEOMETRY_LAYER)
    geometry = geometry[geometry["LSOA21CD"].isin(core["lsoa21cd"])][["LSOA21CD", "geometry"]].copy()
    joined = geometry.merge(
        core[
            [
                "lsoa21cd",
                "ladnm",
                "robust_visibility_misalignment",
                "hidden_exposure_assessability_status",
                "hidden_fuel_price_exposure_broad",
                "hidden_fuel_price_exposure_strict",
            ]
        ],
        left_on="LSOA21CD",
        right_on="lsoa21cd",
        how="right",
        validate="one_to_one",
    )
    missing_geometry = int(joined["geometry"].isna().sum())
    invalid_geometry = int((~joined.geometry.is_valid & joined.geometry.notna()).sum())
    if missing_geometry or invalid_geometry:
        raise RuntimeError(f"Geometry QA failed: missing={missing_geometry}, invalid={invalid_geometry}")

    core[
        [
            "lsoa21cd",
            "ladnm",
            "robust_visibility_misalignment",
            "hidden_exposure_assessability_status",
            "hidden_fuel_price_exposure_broad",
            "hidden_fuel_price_exposure_strict",
        ]
    ].to_csv(source_dir / "fig_05a_spatial_misalignment.csv", index=False)

    selected_ids = [
        "msoa_lower",
        "msoa_upper",
        "equal_lad_pool",
        "common_reference",
        "prepayment",
        "standard_credit",
        "valid10",
        "support_p80",
        "support_p90",
        "risk_p70",
        "risk_p80",
        "fp_not_high_p70",
        "fp_not_high_p80",
        "fp_strict_low_p20",
        "fp_strict_low_p30",
    ]
    s = sens[sens["sensitivity_id"].isin(selected_ids)].copy()
    s.to_csv(source_dir / "fig_05b_classification_sensitivity.csv", index=False)
    spatial.to_csv(source_dir / "fig_05c_spatial_autocorrelation.csv", index=False)

    fig = plt.figure(figsize=(7.20, 6.60), constrained_layout=False)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.05, 1.05, 0.92], hspace=0.18)
    maps = outer[:2, 0].subgridspec(
        2,
        4,
        width_ratios=[1.0, 1.0, 1.0, 0.40],
        hspace=0.18,
        wspace=0.10,
    )
    map_axes: list[mpl.axes.Axes] = []
    norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=3.0)
    cmap = mpl.colormaps["PuOr_r"].copy()
    cmap.set_bad("#E8E8E8")

    for idx, lad in enumerate(LAD_ORDER):
        ax = fig.add_subplot(maps[idx // 3, idx % 3])
        map_axes.append(ax)
        subset = joined[joined["ladnm"] == lad].copy()
        subset.plot(
            column="robust_visibility_misalignment",
            ax=ax,
            cmap=cmap,
            norm=norm,
            linewidth=0.10,
            edgecolor="white",
            missing_kwds={"color": "#E8E8E8", "edgecolor": "white", "hatch": "///", "linewidth": 0.12},
        )
        broad = subset[subset["hidden_fuel_price_exposure_broad"].eq(True)]
        strict = subset[subset["hidden_fuel_price_exposure_strict"].eq(True)]
        if not broad.empty:
            broad.boundary.plot(ax=ax, color=ORANGE, linewidth=0.42)
        if not strict.empty:
            strict.boundary.plot(ax=ax, color=RED, linewidth=0.95)
        # GeoPandas defaults to an equal aspect with ``adjustable='box'``.
        # That shrinks each map axis to a different width according to the
        # LAD geometry and breaks the intended 3 x 2 row/column alignment.
        # Keep equal map scale while adjusting data limits inside fixed cells.
        ax.set_aspect("equal", adjustable="datalim", anchor="C")
        ax.set_axis_off()
        ax.set_title(
            f"{LAD_SHORT[lad]} ({len(broad)}/{len(strict)})",
            loc="left",
            fontweight="bold",
            pad=1.5,
        )
        panel_label(ax, chr(ord("a") + idx), x=-0.10, y=1.00)

    annotation_ax = fig.add_subplot(maps[:, 3])
    annotation_ax.set_axis_off()
    annotation_ax.legend(
        handles=[
            Patch(facecolor="none", edgecolor=ORANGE, linewidth=0.8, label="Broad boundary"),
            Patch(facecolor="none", edgecolor=RED, linewidth=1.2, label="Strict boundary"),
            Patch(facecolor="#E8E8E8", edgecolor="#999999", hatch="///", linewidth=0.4, label="Not assessable"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 0.99),
        borderaxespad=0.0,
        frameon=False,
        ncol=1,
        handlelength=1.4,
    )
    cbar_ax = annotation_ax.inset_axes([0.08, 0.08, 0.17, 0.60])
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
    cbar.set_label("Robust visibility misalignment", fontsize=6.8)

    # Reserve a left gutter for panel g's long category labels.  The labels
    # occupy that gutter rather than extending the bottom row beyond the map
    # rows, so the two visual blocks share the same full-width footprint.
    bottom_shell = outer[2, 0].subgridspec(
        1,
        3,
        width_ratios=[0.45, 2.20, 0.04],
        wspace=0.0,
    )
    bottom = bottom_shell[0, 1].subgridspec(1, 2, width_ratios=[1.45, 0.75], wspace=0.40)
    ax_g = fig.add_subplot(bottom[0, 0])
    ax_h = fig.add_subplot(bottom[0, 1])

    # g: sensitivity Jaccard indices.
    label_map = {
        "msoa_lower": "Lower income anchor",
        "msoa_upper": "Upper income anchor",
        "equal_lad_pool": "Equal-LAD income pooling",
        "common_reference": "Common price geography",
        "prepayment": "Prepayment",
        "standard_credit": "Standard credit",
        "valid10": "10-year-valid EPC sample",
        "support_p80": "Core support ≥80%",
        "support_p90": "Core support ≥90%",
        "risk_p70": "Risk threshold P70",
        "risk_p80": "Risk threshold P80",
        "fp_not_high_p70": "Not-high FP threshold P70",
        "fp_not_high_p80": "Not-high FP threshold P80",
        "fp_strict_low_p20": "Strict low-FP threshold P20",
        "fp_strict_low_p30": "Strict low-FP threshold P30",
    }
    ordered = [
        "msoa_lower",
        "equal_lad_pool",
        "msoa_upper",
        "risk_p70",
        "risk_p80",
        "valid10",
        "support_p90",
        "support_p80",
        "fp_not_high_p80",
        "fp_not_high_p70",
        "common_reference",
        "prepayment",
        "standard_credit",
    ]
    plot_s = s.set_index("sensitivity_id").reindex(ordered).dropna(subset=["broad_jaccard", "strict_jaccard"], how="all")
    yy = np.arange(len(plot_s))
    ax_g.hlines(yy, plot_s["broad_jaccard"], plot_s["strict_jaccard"], color="#BFBFBF", lw=0.8)
    ax_g.scatter(plot_s["broad_jaccard"], yy, s=18, color=ORANGE, label="Broad class", zorder=2)
    ax_g.scatter(plot_s["strict_jaccard"], yy, s=24, facecolors="none", edgecolors=RED, linewidths=0.9, label="Strict class", zorder=2)
    ax_g.set_yticks(yy, [label_map[idx] for idx in plot_s.index])
    ax_g.invert_yaxis()
    ax_g.set_xlim(0, 1.03)
    ax_g.set_xlabel("Jaccard overlap with central classification")
    ax_g.set_title("Classification robustness", loc="left", fontweight="bold")
    g_legend = ax_g.legend(
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.025),
        borderaxespad=0.0,
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    clean_axes(ax_g, "x")
    panel_label(ax_g, "g", x=-0.34, y=1.03)

    # h: within-LAD spatial autocorrelation.
    spatial_plot = spatial.set_index("ladnm").reindex(LAD_ORDER)
    yy = np.arange(len(LAD_ORDER))
    ax_h.scatter(spatial_plot["moran_i"], yy, s=24, color=BLUE)
    ax_h.hlines(yy, 0, spatial_plot["moran_i"], color=BLUE, lw=1.0)
    ax_h.set_yticks(yy, [LAD_SHORT[lad] for lad in LAD_ORDER])
    ax_h.invert_yaxis()
    ax_h.set_xlim(0, 0.58)
    ax_h.set_xlabel("Moran's $I$")
    ax_h.set_title("Within-area spatial clustering", loc="left", fontweight="bold")
    for value, ypos, pval in zip(spatial_plot["moran_i"], yy, spatial_plot["permutation_p_bh_six_lads"]):
        ax_h.text(value + 0.018, ypos, f"BH $p$={pval:.3f}", va="center", fontsize=6.0, color="#555555")
    clean_axes(ax_h, "x")
    panel_label(ax_h, "h", x=-0.30, y=1.03)

    fig.subplots_adjust(left=0.04, right=0.93, top=0.985, bottom=0.075)

    # Render-time layout guards: map cells must align exactly by row/column,
    # the top and bottom visual blocks must share their outer footprint, and
    # the classification legend must remain outside the data axes.
    fig.canvas.draw()
    map_positions = [ax.get_position() for ax in map_axes]
    for row in (map_positions[:3], map_positions[3:]):
        if not np.allclose(
            [(box.y0, box.height) for box in row],
            [(row[0].y0, row[0].height)] * 3,
            atol=1e-10,
        ):
            raise RuntimeError("Figure 5 map-row alignment failed")
    for col in range(3):
        if not np.allclose(
            (map_positions[col].x0, map_positions[col].width),
            (map_positions[col + 3].x0, map_positions[col + 3].width),
            atol=1e-10,
        ):
            raise RuntimeError("Figure 5 map-column alignment failed")

    renderer = fig.canvas.get_renderer()
    top_boxes = [
        artist.get_tightbbox(renderer)
        for artist in [*map_axes, annotation_ax, cbar_ax]
        if artist.get_tightbbox(renderer) is not None
    ]
    bottom_boxes = [
        artist.get_tightbbox(renderer)
        for artist in [ax_g, ax_h]
        if artist.get_tightbbox(renderer) is not None
    ]
    top_left = min(box.x0 for box in top_boxes)
    top_right = max(box.x1 for box in top_boxes)
    bottom_left = min(box.x0 for box in bottom_boxes)
    bottom_right = max(box.x1 for box in bottom_boxes)
    if max(abs(top_left - bottom_left), abs(top_right - bottom_right)) > 8.0:
        raise RuntimeError(
            "Figure 5 row-width alignment failed: "
            f"top=({top_left:.1f}, {top_right:.1f}), "
            f"bottom=({bottom_left:.1f}, {bottom_right:.1f})"
        )
    if g_legend.get_window_extent(renderer).overlaps(ax_g.bbox):
        raise RuntimeError("Figure 5 classification legend overlaps panel g data")

    return export_figure(fig, output_dir, "fig_05_spatial_pattern_robustness"), len(joined), invalid_geometry


def derive_spatial_classes(core: pd.DataFrame) -> pd.DataFrame:
    """Reuse Figure 3a--f membership, including all assessable Other areas."""
    result = core.copy()
    assessable = result["hidden_exposure_assessability_status"].ne("hidden_exposure_not_assessable")
    hidden = result["hidden_fuel_price_exposure_broad"].eq(True)
    high_fpar = result["high_future_risk"].eq(True)
    result["map_class_id"] = "not_assessable"
    result.loc[assessable & ~high_fpar, "map_class_id"] = "other_assessable"
    result.loc[assessable & high_fpar & ~hidden, "map_class_id"] = "visible_high_fpar"
    result.loc[assessable & hidden, "map_class_id"] = "hidden_high_fpar"
    result["map_class_label"] = result["map_class_id"].map(SPATIAL_CLASS_LABELS)
    result["map_fill_colour"] = result["map_class_id"].map(SPATIAL_CLASS_COLORS)
    return result


def make_figure_4_spatial(
    data: dict[str, pd.DataFrame],
    paths: dict[str, Path],
    output_dir: Path,
    source_dir: Path,
    *,
    continuous: bool = False,
) -> tuple[list[Path], int, int, int]:
    """Map fixed categories in Figure 4 and retain continuous evidence in S10."""
    core = derive_spatial_classes(data["core"])
    spatial = data["spatial"].copy()

    all_geometry = gpd.read_file(paths["geometry"], layer=GEOMETRY_LAYER)
    if "england_outline" in paths:
        # Exact published locator outline, stored separately to keep the bundle small.
        england_outline = gpd.read_file(paths["england_outline"], layer="england_outline")
    else:
        england_outline = all_geometry.loc[
            all_geometry["LSOA21CD"].astype(str).str.startswith("E"), ["geometry"]
        ].dissolve()
        england_outline["geometry"] = england_outline.geometry.simplify(1_000, preserve_topology=True)
    geometry = all_geometry[all_geometry["LSOA21CD"].isin(core["lsoa21cd"])][
        ["LSOA21CD", "geometry"]
    ].copy()
    joined = geometry.merge(
        core[
            [
                "lsoa21cd",
                "ladnm",
                "robust_visibility_misalignment",
                "hidden_exposure_assessability_status",
                "hidden_fuel_price_exposure_broad",
                "map_class_id",
                "map_fill_colour",
            ]
        ],
        left_on="LSOA21CD",
        right_on="lsoa21cd",
        how="right",
        validate="one_to_one",
    )
    missing_geometry = int(joined["geometry"].isna().sum())
    invalid_geometry = int((~joined.geometry.is_valid & joined.geometry.notna()).sum())
    if missing_geometry or invalid_geometry:
        raise RuntimeError(f"Geometry QA failed: missing={missing_geometry}, invalid={invalid_geometry}")

    locator_areas = (
        joined[["ladnm", "geometry"]]
        .dissolve(by="ladnm", as_index=False)
        .set_index("ladnm")
        .reindex(LAD_ORDER)
        .reset_index()
    )
    locator_points = locator_areas.copy()
    locator_points["geometry"] = locator_areas.geometry.representative_point()
    locator_points["panel"] = [chr(ord("a") + idx) for idx in range(len(locator_points))]
    locator_points["study_area"] = locator_points["ladnm"].map(LAD_SHORT)
    locator_points["bng_e"] = locator_points.geometry.x
    locator_points["bng_n"] = locator_points.geometry.y
    if len(locator_points) != len(LAD_ORDER) or locator_points["geometry"].isna().any():
        raise RuntimeError("England locator does not contain exactly six valid study-area points")

    source_columns = [
        "lsoa21cd", "ladnm", "robust_visibility_misalignment",
        "hidden_exposure_assessability_status", "hidden_fuel_price_exposure_broad",
    ]
    if not continuous:
        source_columns.extend([
            "high_future_risk", "official_fuel_poverty_rate_2024",
            "mean_property_FPaR_P90_core_eligible", "official_FP_P75_threshold",
            "risk_P75_threshold", "map_class_id", "map_class_label", "map_fill_colour",
        ])
    prefix = "fig_s10" if continuous else "fig_04"
    map_source_name = "fig_s10a_continuous_misalignment.csv" if continuous else "fig_04a_spatial_misalignment.csv"
    core[source_columns].to_csv(source_dir / map_source_name, index=False)
    spatial.to_csv(source_dir / f"{prefix}b_spatial_autocorrelation.csv", index=False)
    locator_points[["panel", "ladnm", "study_area", "bng_e", "bng_n"]].to_csv(
        source_dir / f"{prefix}c_study_area_locator.csv", index=False
    )

    fig = plt.figure(figsize=(7.20, 5.75 if continuous else 6.05), constrained_layout=False)
    if continuous:
        outer = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 0.90], hspace=0.18)
        maps = outer[:2, 0].subgridspec(
            2, 4, width_ratios=[1.0, 1.0, 1.0, 0.24], hspace=0.18, wspace=0.10,
        )
    else:
        outer = fig.add_gridspec(3, 1, height_ratios=[2.18, 0.12, 0.90], hspace=0.20)
        maps = outer[0, 0].subgridspec(2, 3, hspace=0.18, wspace=0.10)
    map_axes: list[mpl.axes.Axes] = []
    norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=3.0)
    cmap = mpl.colormaps["PuOr_r"].copy()
    cmap.set_bad("#E8E8E8")

    for idx, lad in enumerate(LAD_ORDER):
        ax = fig.add_subplot(maps[idx // 3, idx % 3])
        map_axes.append(ax)
        subset = joined[joined["ladnm"] == lad].copy()
        if continuous:
            subset.plot(
                column="robust_visibility_misalignment", ax=ax, cmap=cmap,
                norm=norm, linewidth=0.10, edgecolor="white",
                missing_kwds={"color": "#E8E8E8", "edgecolor": "white", "hatch": "///", "linewidth": 0.12},
            )
        else:
            assessable = subset[subset["map_class_id"].ne("not_assessable")]
            assessable.plot(ax=ax, color=assessable["map_fill_colour"], edgecolor="white", linewidth=0.12)
            missing = subset[subset["map_class_id"].eq("not_assessable")]
            if not missing.empty:
                missing.plot(
                    ax=ax, color=SPATIAL_CLASS_COLORS["not_assessable"],
                    edgecolor="#999999", hatch="///", linewidth=0.12,
                )
        hidden_outline = subset[subset["hidden_fuel_price_exposure_broad"].eq(True)]
        if continuous and not hidden_outline.empty:
            hidden_clusters = hidden_outline[["geometry"]].dissolve()
            hidden_clusters.boundary.plot(
                ax=ax,
                color="white",
                linewidth=1.8,
                zorder=4,
            )
            hidden_clusters.boundary.plot(
                ax=ax,
                color=HIDDEN_OUTLINE,
                linewidth=0.9,
                zorder=5,
            )
        ax.set_aspect("equal", adjustable="datalim", anchor="C")
        ax.set_axis_off()
        ax.set_title(LAD_SHORT[lad], loc="left", fontweight="bold", pad=1.5)
        panel_label(ax, chr(ord("a") + idx), x=-0.10, y=1.00)

    annotation_ax = fig.add_subplot(maps[:, 3] if continuous else outer[1, 0])
    annotation_ax.set_axis_off()
    if continuous:
        legend_handles = [
            Patch(
                facecolor="none",
                edgecolor=HIDDEN_OUTLINE,
                linewidth=1.3,
                label="Hidden exposure LSOAs",
            ),
            Patch(facecolor="#E8E8E8", edgecolor="#999999", hatch="///", linewidth=0.4, label="Not assessable"),
        ]
    else:
        legend_handles = [
            Patch(
                facecolor=SPATIAL_CLASS_COLORS[class_id],
                edgecolor="#999999" if class_id == "not_assessable" else "none",
                hatch="///" if class_id == "not_assessable" else None,
                linewidth=0.4, label=label,
            )
            for class_id, label in SPATIAL_CLASS_LABELS.items()
        ]
    map_legend = annotation_ax.legend(
        handles=legend_handles,
        loc="upper left" if continuous else "center",
        bbox_to_anchor=(0.0, 0.99) if continuous else (0.5, 0.5),
        borderaxespad=0.0,
        frameon=False,
        ncol=1 if continuous else 4,
        handlelength=1.4,
        columnspacing=1.2,
    )
    if continuous:
        cbar_ax = annotation_ax.inset_axes([0.12, 0.08, 0.28, 0.60])
        cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
        cbar.set_label("Exposure–visibility gap, $D_l$", fontsize=6.8)

    bottom = outer[2, 0].subgridspec(
        1,
        3,
        width_ratios=[0.25, 0.15, 1.0],
        wspace=0.05,
    )
    ax_g = fig.add_subplot(bottom[0, 2])
    spatial_plot = spatial.set_index("ladnm").reindex(LAD_ORDER)
    yy = np.arange(len(LAD_ORDER))
    statistic_colour = BLUE if continuous else "#555555"
    ax_g.scatter(spatial_plot["moran_i"], yy, s=25, color=statistic_colour)
    ax_g.hlines(yy, 0, spatial_plot["moran_i"], color=statistic_colour, lw=1.0)
    ax_g.set_yticks(yy, [LAD_SHORT[lad] for lad in LAD_ORDER])
    ax_g.invert_yaxis()
    # Data-driven upper limit so that the largest statistic (Bristol, 0.635)
    # and its BH p-value label stay inside the axis instead of being clipped.
    moran_axis_max = float(np.ceil((np.nanmax(spatial_plot["moran_i"]) + 0.12) * 20) / 20)
    ax_g.set_xlim(0, max(0.60, moran_axis_max))
    ax_g.set_xlabel("Moran's $I$")
    ax_g.set_title("Within-LAD clustering of the continuous gap, $D_l$", loc="left", fontweight="bold")
    for value, ypos, pval in zip(
        spatial_plot["moran_i"],
        yy,
        spatial_plot["permutation_p_bh_six_lads"],
    ):
        ax_g.text(value + 0.018, ypos, f"BH $p$={pval:.3f}", va="center", fontsize=6.0, color="#555555")
    clean_axes(ax_g, "x")
    panel_label(ax_g, "g", x=-0.05, y=1.03)

    locator_ax = fig.add_subplot(bottom[0, 0])
    england_outline.plot(
        ax=locator_ax,
        facecolor="#F2F2F2",
        edgecolor="#777777",
        linewidth=0.55,
        zorder=1,
    )
    locator_points.plot(
        ax=locator_ax,
        color=HIDDEN_OUTLINE,
        edgecolor="white",
        linewidth=0.35,
        markersize=14,
        zorder=3,
    )
    locator_offsets = {
        "Bristol, City of": (-9, -1),
        "Manchester": (9, 6),
        "Liverpool": (-9, 0),
        "Birmingham": (-9, 4),
        "Solihull": (9, -6),
        "Westminster": (9, -1),
    }
    for row in locator_points.itertuples(index=False):
        locator_ax.annotate(
            row.panel,
            xy=(row.geometry.x, row.geometry.y),
            xytext=locator_offsets[row.ladnm],
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=6.0,
            fontweight="bold",
            color="white",
            bbox={
                "boxstyle": "circle,pad=0.18",
                "facecolor": HIDDEN_OUTLINE,
                "edgecolor": "white",
                "linewidth": 0.4,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": HIDDEN_OUTLINE,
                "linewidth": 0.45,
                "shrinkA": 2.0,
                "shrinkB": 1.5,
            },
            zorder=4,
        )
    locator_ax.margins(x=0.01, y=0.01)
    locator_ax.set_aspect("equal", adjustable="datalim", anchor="C")
    locator_ax.set_axis_off()
    locator_ax.set_title(
        "Study areas in England",
        loc="left",
        fontsize=7.0,
        fontweight="bold",
        pad=1.0,
    )

    fig.subplots_adjust(left=0.04, right=0.94, top=0.985, bottom=0.085)
    panel_g_original_position = ax_g.get_position().frozen()
    panel_g_target_bounds = (
        panel_g_original_position.x0 + 0.050,
        panel_g_original_position.y0 + 0.012,
        panel_g_original_position.width - 0.050,
        panel_g_original_position.height - 0.024,
    )
    ax_g.set_position(panel_g_target_bounds)
    locator_position = locator_ax.get_position().frozen()
    locator_ax.set_position(
        [
            locator_position.x0,
            locator_position.y0 - 0.065,
            locator_position.width + 0.035,
            locator_position.height + 0.080,
        ]
    )
    if not np.allclose(
        ax_g.get_position().bounds,
        panel_g_target_bounds,
        atol=1e-12,
    ):
        raise RuntimeError("Figure 4 panel g did not retain the requested smaller right-shifted layout")
    fig.canvas.draw()
    map_positions = [ax.get_position() for ax in map_axes]
    for row in (map_positions[:3], map_positions[3:]):
        if not np.allclose(
            [(box.y0, box.height) for box in row],
            [(row[0].y0, row[0].height)] * 3,
            atol=1e-10,
        ):
            raise RuntimeError("Figure 4 map-row alignment failed")
    for col in range(3):
        if not np.allclose(
            (map_positions[col].x0, map_positions[col].width),
            (map_positions[col + 3].x0, map_positions[col + 3].width),
            atol=1e-10,
        ):
            raise RuntimeError("Figure 4 map-column alignment failed")

    renderer = fig.canvas.get_renderer()
    locator_box = locator_ax.get_tightbbox(renderer)
    panel_g_box = ax_g.get_tightbbox(renderer)
    if not continuous:
        legend_box = map_legend.get_window_extent(renderer)
        for ax in [*map_axes, ax_g, locator_ax]:
            if legend_box.overlaps(ax.get_tightbbox(renderer)):
                raise RuntimeError("Figure 4 shared legend overlaps a map, locator or statistic panel")
    if locator_box is not None and panel_g_box is not None and locator_box.overlaps(panel_g_box):
        raise RuntimeError("Figure 4 England locator overlaps panel g")
    panel_d_box = map_axes[3].get_tightbbox(renderer)
    if locator_box is not None and panel_d_box is not None and locator_box.overlaps(panel_d_box):
        raise RuntimeError("Figure 4 England locator overlaps panel d")

    return (
        export_figure(fig, output_dir, "fig_s10_continuous_spatial_misalignment" if continuous else "fig_04_spatial_misalignment"),
        len(joined),
        invalid_geometry,
        len(locator_points),
    )


def make_figure_s7_visibility_entry(
    data: dict[str, pd.DataFrame],
    paths: dict[str, Path],
    output_dir: Path,
    source_dir: Path,
) -> tuple[list[Path], int, int]:
    """Map first high-burden entry outside the locally high official FP band."""
    lsoa = data["visibility_entry_lsoa"].copy()
    source_cols = [
        "lsoa21cd",
        "ladnm",
        "official_fuel_poverty_rate_2024",
        "official_FP_P75_threshold",
        "official_high_band",
        "first_crossing_stage",
        "entry_map_class",
        "hidden_exposure_assessability_status",
        "bounded_support",
        "mean_burden_p90_S0",
        "mean_burden_p90_S1",
        "mean_burden_p90_S2",
        "mean_burden_p90_S3",
    ]
    source_path = source_dir / "fig_s07_hidden_visibility_entry_stage.csv"
    lsoa[source_cols].to_csv(source_path, index=False)

    geometry = gpd.read_file(paths["geometry"], layer=GEOMETRY_LAYER)
    geometry = geometry[geometry["LSOA21CD"].isin(lsoa["lsoa21cd"])][["LSOA21CD", "geometry"]].copy()
    joined = geometry.merge(
        lsoa,
        left_on="LSOA21CD",
        right_on="lsoa21cd",
        how="right",
        validate="one_to_one",
    )
    missing_geometry = int(joined["geometry"].isna().sum())
    invalid_geometry = int((~joined.geometry.is_valid & joined.geometry.notna()).sum())
    if missing_geometry or invalid_geometry:
        raise RuntimeError(f"Figure S7 geometry QA failed: missing={missing_geometry}, invalid={invalid_geometry}")

    class_order = [
        "Reached at S0",
        "First at S1",
        "First at S2",
        "First at S3",
        "Below through S3",
        "High official FP band",
        "Not assessable",
    ]
    class_colors = {
        "Reached at S0": "#7F0000",
        "First at S1": "#D55E00",
        "First at S2": "#E69F00",
        "First at S3": "#F6D27A",
        "Below through S3": "#D9D9D9",
        "High official FP band": "#B8C7D1",
        "Not assessable": "#FFFFFF",
    }

    fig = plt.figure(figsize=(7.20, 4.70), constrained_layout=False)
    grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.22], hspace=0.16, wspace=0.10)
    map_axes: list[mpl.axes.Axes] = []
    for idx, lad in enumerate(LAD_ORDER):
        ax = fig.add_subplot(grid[idx // 3, idx % 3])
        map_axes.append(ax)
        subset = joined[joined["ladnm"].eq(lad)].copy()
        for class_id in class_order:
            layer = subset[subset["entry_map_class"].eq(class_id)]
            if layer.empty:
                continue
            if class_id == "Not assessable":
                layer.plot(
                    ax=ax,
                    color=class_colors[class_id],
                    edgecolor="#8C8C8C",
                    linewidth=0.18,
                    hatch="////",
                )
            else:
                layer.plot(
                    ax=ax,
                    color=class_colors[class_id],
                    edgecolor="white",
                    linewidth=0.10,
                )
        bounded = subset[subset["bounded_support"]]
        if not bounded.empty:
            bounded.boundary.plot(ax=ax, color=DARK, linewidth=0.38, linestyle=(0, (1.2, 1.2)))
        ax.set_aspect("equal", adjustable="datalim", anchor="C")
        ax.set_axis_off()
        ax.set_title(LAD_SHORT[lad], loc="left", fontweight="bold", pad=1.5)
        panel_label(ax, chr(ord("a") + idx), x=-0.10, y=1.00)

    legend_ax = fig.add_subplot(grid[2, :])
    legend_ax.set_axis_off()
    handles = [
        Patch(
            facecolor=class_colors[class_id],
            edgecolor="#8C8C8C" if class_id == "Not assessable" else "white",
            hatch="////" if class_id == "Not assessable" else None,
            linewidth=0.4,
            label=class_id,
        )
        for class_id in class_order
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color=DARK,
            lw=0.8,
            ls=(0, (1.2, 1.2)),
            label="Bounded-support outline",
        )
    )
    legend_ax.legend(
        handles=handles,
        loc="center",
        ncol=4,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.5,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.025, right=0.99, top=0.985, bottom=0.04)
    return (
        export_figure(fig, output_dir, "fig_s07_hidden_visibility_entry_stage"),
        len(joined),
        invalid_geometry,
    )




def write_hidden_visibility_table(
    data: dict[str, pd.DataFrame],
    table_dir: Path,
    source_dir: Path,
) -> tuple[Path, list[Path]]:
    """Write the fixed-group and state-specific visibility summaries for SI."""
    table_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    group_summary = data["hidden_group_summary"].copy()
    visibility = data["visibility_gap_summary"].copy()
    group_source = source_dir / "table_hidden_fixed_group_entry.csv"
    visibility_source = source_dir / "table_dynamic_visibility_gap.csv"
    group_summary.to_csv(group_source, index=False)
    visibility.to_csv(visibility_source, index=False)

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Threshold entry in fixed visibility groups and the state-specific visibility gap.}",
        r"\label{tab:supp-hidden-dynamic-visibility}",
        r"\textit{a, Cumulative LSOA reach in groups fixed by the primary FPaR comparison.}\par\smallskip",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Fixed group & LSOAs & S0 & S1 & S2 & S3 \\",
        r" & & \multicolumn{4}{c}{Cumulative LSOAs at mean P90 burden $\geq10\%$, n (\% of group)} \\",
        r"\midrule",
    ]
    for group_id in HIDDEN_GROUP_ORDER:
        subset = group_summary[group_summary["group_id"].eq(group_id)].set_index("scenario_id").reindex(SCENARIO_ORDER)
        cells = [
            f"{int(row.reached_count):,} ({100 * row.cumulative_reached_share:.1f})"
            for row in subset.itertuples(index=False)
        ]
        lines.append(
            f"{HIDDEN_GROUP_LABELS[group_id]} & {int(subset['group_lsoa_count'].iloc[0]):,} & "
            + " & ".join(cells)
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textit{b, State-specific visibility gap outside the locally high official fuel poverty band.}\par\smallskip",
            r"\begin{tabular}{@{}lrrrr@{}}",
            r"\toprule",
            r"State & Gap LSOAs & Outside-band share (\%) & All reached LSOAs & Share of all reached (\%) \\",
            r"\midrule",
        ]
    )
    for row in visibility.itertuples(index=False):
        lines.append(
            f"{row.scenario_id} & {int(row.visibility_gap_lsoa_count):,} & "
            f"{100 * row.share_of_outside_high_official:.1f} & "
            f"{int(row.all_reached_assessable_lsoa_count):,} & "
            f"{100 * row.share_of_all_reached_assessable:.1f} "
            + r"\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} Panel a fixes groups using the primary within-LAD FPaR and official fuel poverty comparison; groups are not reclassified at each price state. Because FPaR is constructed from the equal-weight S1--S3 stress set, the panel is a descriptive connection between the prospective classification and exact scenario burden, not an out-of-sample validation. Panel b counts assessable LSOAs whose mean property P90 burden is at least 10\% while official fuel poverty remains below its LAD-specific P75. The outside-band denominator is 1,313 LSOAs. Values describe modelled deterministic states and LSOAs, not observed transitions or household counts.\end{minipage}",
            r"\end{table}",
        ]
    )
    path = table_dir / "dynamic_hidden_visibility.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, [group_source, visibility_source]


def validate_and_manifest(
    pointer: dict,
    run_dir: Path,
    dynamic_pointer: dict,
    dynamic_run_dir: Path,
    paths: dict[str, Path],
    data: dict[str, pd.DataFrame],
    outputs: list[Path],
    source_paths: list[Path],
    table_outputs: list[Path],
    output_dir: Path,
    spatial_geometry_join_count: int,
    spatial_invalid_geometry_count: int,
    spatial_locator_count: int,
    entry_geometry_join_count: int,
    entry_invalid_geometry_count: int,
) -> None:
    core = data["core"]
    group_summary = data["hidden_group_summary"]
    visibility = data["visibility_gap_summary"]
    group_counts = {
        group_id: (
            group_summary[group_summary["group_id"].eq(group_id)]
            .set_index("scenario_id")
            .reindex(SCENARIO_ORDER)["reached_count"]
            .astype(int)
            .tolist()
        )
        for group_id in HIDDEN_GROUP_ORDER
    }
    visibility_counts = (
        visibility.set_index("scenario_id")
        .reindex(SCENARIO_ORDER)["visibility_gap_lsoa_count"]
        .astype(int)
        .tolist()
    )
    map_source = pd.read_csv(output_dir / "source_data" / "fig_04a_spatial_misalignment.csv").set_index("lsoa21cd")
    scatter_source = pd.read_csv(output_dir / "source_data" / "fig_03_hidden_exposure_divergence.csv").set_index("lsoa21cd")
    assessable_scatter = scatter_source["hidden_exposure_assessability_status"].ne("hidden_exposure_not_assessable")
    scatter_hidden = scatter_source["hidden_fuel_price_exposure"].eq(True)
    scatter_high = scatter_source["high_future_risk"].eq(True)
    expected_members = {
        "hidden_high_fpar": set(scatter_source.index[assessable_scatter & scatter_hidden]),
        "visible_high_fpar": set(scatter_source.index[assessable_scatter & scatter_high & ~scatter_hidden]),
        "other_assessable": set(scatter_source.index[assessable_scatter & ~scatter_high]),
        "not_assessable": set(scatter_source.index[~assessable_scatter]),
    }
    expected_counts = {"hidden_high_fpar": 182, "visible_high_fpar": 259, "other_assessable": 1313, "not_assessable": 27}
    observed_counts = map_source["map_class_id"].value_counts().to_dict()
    mirror = assessable_scatter & ~scatter_high & scatter_source["official_fuel_poverty_rate_2024"].ge(scatter_source["official_FP_P75_threshold"])
    continuous_source = pd.read_csv(output_dir.parent / "supplementary" / "source_data" / "fig_s10a_continuous_misalignment.csv").set_index("lsoa21cd")
    checks = [
        ("canonical_pointer_pass", pointer.get("qa_status") == "PASS", pointer.get("qa_status")),
        (
            "dynamic_pointer_pass",
            dynamic_pointer.get("qa_status") == "PASS",
            dynamic_pointer.get("qa_status"),
        ),
        ("lsoa_row_count", len(core) == 1781, len(core)),
        (
            "classifiable_lsoa_count",
            int((core["hidden_exposure_assessability_status"] != "hidden_exposure_not_assessable").sum()) == 1754,
            int((core["hidden_exposure_assessability_status"] != "hidden_exposure_not_assessable").sum()),
        ),
        (
            "primary_hidden_class_count",
            int(core["hidden_fuel_price_exposure_broad"].sum()) == 182,
            int(core["hidden_fuel_price_exposure_broad"].sum()),
        ),
        (
            "p25_visibility_sensitivity_count",
            int(core["hidden_fuel_price_exposure_strict"].sum()) == 43,
            int(core["hidden_fuel_price_exposure_strict"].sum()),
        ),
        (
            "p25_sensitivity_is_primary_subset",
            bool((~core["hidden_fuel_price_exposure_strict"].eq(True) | core["hidden_fuel_price_exposure_broad"].eq(True)).all()),
            "boolean subset check",
        ),
        (
            "hidden_group_reach_counts",
            group_counts["hidden_high_fpar"] == [88, 121, 182, 182],
            group_counts["hidden_high_fpar"],
        ),
        (
            "visible_group_reach_counts",
            group_counts["visible_high_fpar"] == [189, 235, 259, 259],
            group_counts["visible_high_fpar"],
        ),
        (
            "other_below_official_reach_counts",
            group_counts["other_below_high_official"] == [5, 55, 953, 1114],
            group_counts["other_below_high_official"],
        ),
        (
            "dynamic_visibility_gap_counts",
            visibility_counts == [93, 176, 1135, 1296],
            visibility_counts,
        ),
        (
            "outside_high_official_denominator",
            bool(visibility["outside_high_official_lsoa_count"].eq(1313).all()),
            visibility["outside_high_official_lsoa_count"].unique().tolist(),
        ),
        (
            "spatial_geometry_join_count",
            spatial_geometry_join_count == 1781,
            spatial_geometry_join_count,
        ),
        (
            "spatial_locator_count",
            spatial_locator_count == 6,
            spatial_locator_count,
        ),
        (
            "entry_geometry_join_count",
            entry_geometry_join_count == 1781,
            entry_geometry_join_count,
        ),
        (
            "invalid_geometry_count",
            spatial_invalid_geometry_count == 0 and entry_invalid_geometry_count == 0,
            [spatial_invalid_geometry_count, entry_invalid_geometry_count],
        ),
        ("spatial_lad_count", len(data["spatial"]) == 6, len(data["spatial"])),
        (
            "all_spatial_bh_significant",
            bool((data["spatial"]["permutation_p_bh_six_lads"] < 0.05).all()),
            float(data["spatial"]["permutation_p_bh_six_lads"].max()),
        ),
        ("map_class_counts", observed_counts == expected_counts, observed_counts),
        ("map_classes_match_figure3a_f", all(set(map_source.index[map_source["map_class_id"].eq(class_id)]) == members for class_id, members in expected_members.items()), "exact LSOA membership in all four display statuses"),
        ("map_source_unique_complete", map_source.index.is_unique and set(map_source.index) == set(core["lsoa21cd"]), len(map_source)),
        ("mirror_areas_retained_in_other", int(mirror.sum()) == 182 and map_source.loc[scatter_source.index[mirror], "map_class_id"].eq("other_assessable").all(), int(mirror.sum())),
        ("map_colours_match_declared_palette", map_source["map_fill_colour"].eq(map_source["map_class_id"].map(SPATIAL_CLASS_COLORS)).all(), "orange, blue, light grey; hatched support status"),
        ("continuous_map_values_preserved", continuous_source.sort_index().equals(map_source[continuous_source.columns].sort_index()), "Figure 4 and Figure S10 have identical continuous values and hidden membership"),
        ("figure_export_count", len(outputs) == 24, len(outputs)),
        ("source_data_count", len(source_paths) == 13, len(source_paths)),
        ("latex_table_count", len(table_outputs) == 1, len(table_outputs)),
        (
            "all_publication_outputs_nonempty",
            all(path.exists() and path.stat().st_size > 0 for path in outputs + source_paths + table_outputs),
            len(outputs + source_paths + table_outputs),
        ),
        (
            "editable_vector_exports",
            all(path.exists() for path in outputs if path.suffix in {".svg", ".pdf"}),
            "SVG and PDF",
        ),
    ]
    qa = pd.DataFrame(checks, columns=["check_id", "pass", "observed"])
    qa["status"] = np.where(qa["pass"], "PASS", "FAIL")
    qa.to_csv(output_dir / "wp6_figure_qa.csv", index=False)
    if not qa["pass"].all():
        raise RuntimeError("Figure QA failed:\n" + qa.loc[~qa["pass"]].to_string(index=False))

    manifest = {
        "publication_role": "Paper 1 Figures 3--5 and Supplementary exposure Figures S4, S7 and S10",
        "canonical_run_id": pointer["run_id"],
        "canonical_run_relative_path": pointer["relative_path"],
        "canonical_manifest_sha256": pointer["run_manifest_sha256"],
        "run_directory": run_dir.relative_to(ANALYSIS_ROOT).as_posix(),
        "canonical_dynamic_run_id": dynamic_pointer["run_id"],
        "canonical_dynamic_run_relative_path": dynamic_pointer["relative_path"],
        "canonical_dynamic_manifest_sha256": dynamic_pointer["run_manifest_sha256"],
        "dynamic_run_directory": dynamic_run_dir.relative_to(ANALYSIS_ROOT).as_posix(),
        "figure_contract": "Figure 3a--f defines the fixed reference classes: 182 hidden, 259 visible and 1,313 other assessable LSOAs. The former panel g (fixed-group S0--S3 threshold entry) was removed on 2026-09-13; its unchanged values remain in Supplementary Table S26 (table_hidden_fixed_group_entry.csv) and Supplementary Fig. S11c.",
        "base_figure_contract": "materials/phase-summaries/2026-08-04_wp6_canonical_claim_contract.md",
        "spatial_figure_contract": "materials/phase-summaries/2026-09-06_figure4_categorical_contract.md",
        "generator": "scripts/generate_paper1_wp6_figures.py",
        "spatial_classification": {
            "counts": observed_counts,
            "colours": SPATIAL_CLASS_COLORS,
            "reference": "Figure 3a--f; Other includes the 182 high-official/not-high-FPaR mirror areas",
            "spatial_test": "Moran's I is calculated on continuous D_l, not on nominal map categories",
            "continuous_map": "Figure S10",
        },
        "inputs": {
            name: {
                "path": path.relative_to(ANALYSIS_ROOT).as_posix(),
                "sha256": sha256(path),
            }
            for name, path in paths.items()
        },
        "outputs": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path in outputs},
        "source_data": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path in source_paths},
        "latex_tables": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path in table_outputs},
        "qa": {"pass": int(qa["pass"].sum()), "fail": int((~qa["pass"]).sum())},
        "interpretation_limits": [
            "structural required-energy cost is not an observed bill",
            "S1--S3 is an equal-weight deterministic stress set, not a forecast",
            "the primary hidden-exposure class is a within-LAD construct-divergence diagnostic, not demonstrated policy exclusion",
            "the P25 official-visibility restriction is retained only as a Supplementary Information sensitivity",
            "fixed hidden-group crisis reach is descriptive because FPaR itself is constructed from S1--S3, and is reported only in the Supplementary Information",
            "the state-specific visibility gap is not a reclassification of FPaR and does not represent observed propagation",
            "Figure 4 maps the fixed Figure 3a--f classes without scenario reclassification; grey does not mean low risk",
            "the 1313-area Other map class differs from the 1131-area Comparison group used in Figures 5d and 6 and in Supplementary Table S26",
            "Figure 4g and Figure S10g test continuous D_l, not clustering of the three map classes",
            "counts and shares describe LSOAs rather than households",
            "class-comparator profiles and block decompositions are associative, not causal",
        ],
    }
    city_manifest = output_dir / "figure5_city_mechanism_manifest.json"
    if city_manifest.exists():
        city = json.loads(city_manifest.read_text(encoding="utf-8"))
        if city["analysis"]["qa"]["fail"]:
            raise RuntimeError("City-mechanism extension has failed QA")
        manifest["city_mechanism_extension"] = {
            "manifest": city_manifest.name, "sha256": sha256(city_manifest),
            "qa": city["analysis"]["qa"],
        }
    (output_dir / "wp6_figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--writing-root",
        type=Path,
        default=DEFAULT_WRITING_ROOT,
        help="Household Fuel Price Risk Paper repository root",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--spatial-only", action="store_true", help="Rebuild Figure 4 and S10, reusing hash-verified existing non-spatial exports")
    mode.add_argument("--results-labels-only", action="store_true", help="Rebuild Figures 3 and 5 plus their display labels, reusing hash-verified other exports")
    args = parser.parse_args()

    configure_style()
    pointer, run_dir, dynamic_pointer, dynamic_run_dir, paths = resolve_inputs()
    data = load_data(paths)
    data.update(derive_hidden_dynamics(data))
    writing_root = args.writing_root.resolve()
    output_dir = writing_root / "paper1" / "figures"
    source_dir = output_dir / "source_data"
    si_source_dir = writing_root / "paper1" / "supplementary" / "source_data"
    table_dir = writing_root / "paper1" / "supplementary" / "sections" / "tables"
    source_dir.mkdir(parents=True, exist_ok=True)
    si_source_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    if args.spatial_only or args.results_labels_only:
        previous = json.loads((output_dir / "wp6_figure_manifest.json").read_text(encoding="utf-8"))
        if previous["qa"]["fail"] != 0 or any(sha256(path) != previous["inputs"][name]["sha256"] for name, path in paths.items()):
            raise RuntimeError("Selective reuse requires unchanged canonical inputs and a passing figure package")
        for name, record in previous["outputs"].items():
            path = output_dir / name
            if sha256(path) != record["sha256"]:
                raise RuntimeError(f"Existing figure export differs from manifest: {name}")
            target_prefixes = ("fig_04_", "fig_s10_") if args.spatial_only else ("fig_03_hidden_", "fig_05_associative_")
            if not name.startswith(target_prefixes):
                outputs.append(path)
        for name, record in previous["source_data"].items():
            candidates = [source_dir / name, si_source_dir / name]
            if not any(path.exists() and sha256(path) == record["sha256"] for path in candidates):
                raise RuntimeError(f"Existing Source Data differs from manifest: {name}")
        for name, record in previous["latex_tables"].items():
            if sha256(table_dir / name) != record["sha256"]:
                raise RuntimeError(f"Existing table differs from manifest: {name}")
    else:
        outputs.extend(make_figure_2(data, output_dir, source_dir))
        outputs.extend(make_figure_3(data, output_dir, source_dir))
    if args.results_labels_only:
        outputs.extend(make_figure_3(data, output_dir, source_dir))
        # Reuse the spatial coverage already checked in the unchanged package.
        spatial_geometry_join_count = len(pd.read_csv(source_dir / "fig_04a_spatial_misalignment.csv"))
        spatial_locator_count = len(pd.read_csv(source_dir / "fig_04c_study_area_locator.csv"))
        spatial_invalid_geometry_count = 0
    else:
        (
            fig4_outputs,
            spatial_geometry_join_count,
            spatial_invalid_geometry_count,
            spatial_locator_count,
        ) = make_figure_4_spatial(data, paths, output_dir, source_dir)
        outputs.extend(fig4_outputs)
        s10_outputs, s10_join_count, s10_invalid_count, s10_locator_count = make_figure_4_spatial(
            data, paths, output_dir, si_source_dir, continuous=True
        )
        if (s10_join_count, s10_invalid_count, s10_locator_count) != (spatial_geometry_join_count, spatial_invalid_geometry_count, spatial_locator_count):
            raise RuntimeError("Figure 4 and S10 geometry coverage differs")
        outputs.extend(s10_outputs)
    if args.spatial_only:
        # These exact assets and their canonical inputs passed the reuse checks above.
        entry_geometry_join_count, entry_invalid_geometry_count = len(data["visibility_entry_lsoa"]), 0
        table_path = table_dir / "dynamic_hidden_visibility.tex"
        table_source_paths = [si_source_dir / "table_hidden_fixed_group_entry.csv", si_source_dir / "table_dynamic_visibility_gap.csv"]
    else:
        outputs.extend(make_figure_5_associative(data, output_dir, source_dir))
        if args.results_labels_only:
            entry_geometry_join_count, entry_invalid_geometry_count = len(data["visibility_entry_lsoa"]), 0
        else:
            s7_outputs, entry_geometry_join_count, entry_invalid_geometry_count = make_figure_s7_visibility_entry(
                data, paths, output_dir, si_source_dir
            )
            outputs.extend(s7_outputs)
        table_path, table_source_paths = write_hidden_visibility_table(data, table_dir, si_source_dir)
    source_paths = [
        source_dir / "fig_03_hidden_exposure_divergence.csv",
        source_dir / "fig_04a_spatial_misalignment.csv",
        source_dir / "fig_04b_spatial_autocorrelation.csv",
        source_dir / "fig_04c_study_area_locator.csv",
        source_dir / "fig_05a_block_contributions.csv",
        source_dir / "fig_05b_city_housing_income.csv",
        source_dir / "fig_05c_common_price_costs.csv",
        si_source_dir / "fig_s07_hidden_visibility_entry_stage.csv",
        si_source_dir / "fig_s10a_continuous_misalignment.csv",
        si_source_dir / "fig_s10b_spatial_autocorrelation.csv",
        si_source_dir / "fig_s10c_study_area_locator.csv",
        *table_source_paths,
    ]
    validate_and_manifest(
        pointer,
        run_dir,
        dynamic_pointer,
        dynamic_run_dir,
        paths,
        data,
        outputs,
        source_paths,
        [table_path],
        output_dir,
        spatial_geometry_join_count,
        spatial_invalid_geometry_count,
        spatial_locator_count,
        entry_geometry_join_count,
        entry_invalid_geometry_count,
    )
    print(f"Generated {len(outputs)} figure exports in {output_dir}")
    print(f"Canonical WP5 run: {pointer['run_id']}")
    print(f"Canonical dynamic run: {dynamic_pointer['run_id']}")
    print("Figure QA: PASS")


if __name__ == "__main__":
    main()
