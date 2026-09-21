"""Generate the Paper 1 parametric response main and SI figures."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WRITING_ROOT = ANALYSIS_ROOT.parent / "Household Fuel Price Risk Paper"
PARAMETRIC_ROOT = ANALYSIS_ROOT / "outputs/six_area_parametric_price_response_v2"
REVISION_ROOT = ANALYSIS_ROOT / "outputs/six_area_price_space_revision_v1"
DARK = "#222222"
ORANGE = "#D55E00"
BLUE = "#0072B2"
TEAL = "#009E73"
LAD_ORDER = [
    "Bristol, City of", "Manchester", "Liverpool",
    "Birmingham", "Solihull", "Westminster",
]
DISPLAY_NAMES = {"Bristol, City of": "Bristol"}
CASE_STRESSES = {
    "gas_3x": {
        "marker": "s", "label": "Gas-only ×3", "marker_size": 5.8,
        "electricity_multiplier": 1.0, "gas_multiplier": 3.0,
    },
    "electricity_3x": {
        "marker": "*", "label": "Electricity-only ×3", "marker_size": 8.0,
        "electricity_multiplier": 3.0, "gas_multiplier": 1.0,
    },
}


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_run() -> tuple[dict, Path]:
    pointer_path = PARAMETRIC_ROOT / "canonical_run.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("qa_status") != "PASS":
        raise RuntimeError("parametric response pointer is not PASS")
    run_dir = PARAMETRIC_ROOT / pointer["relative_path"]
    manifest = run_dir / "qa/run_manifest.json"
    if sha256_file(manifest) != pointer["run_manifest_sha256"]:
        raise RuntimeError("parametric response manifest hash differs from pointer")
    return pointer, run_dir


def load_data(run_dir: Path) -> dict[str, pd.DataFrame]:
    analytical = run_dir / "analytical"
    revision = json.loads((REVISION_ROOT / "canonical_run.json").read_text())
    revision_run = REVISION_ROOT / revision["relative_path"]
    if revision["qa_status"] != "PASS" or sha256_file(revision_run / "qa/run_manifest.json") != revision["run_manifest_sha256"]:
        raise RuntimeError("unverified price-space revision")
    return {
        "surface": pd.read_csv(
            analytical / "parametric_price_response_surface.csv"
        ),
        "benchmark": pd.read_csv(
            analytical / "proportional_invariance_benchmark.csv"
        ),
        "critical": pd.read_csv(
            analytical / "lsoa_structural_critical_multipliers.csv"
        ),
        "coordinates": pd.read_csv(
            revision_run / "analytical/historical_price_state_coordinates.csv"
        ),
        "weights": pd.read_csv(
            analytical / "fpar_weight_sensitivity_summary.csv"
        ),
    }


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 7.4,
        "axes.titlesize": 8.1, "axes.labelsize": 7.7,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "legend.fontsize": 6.4, "axes.linewidth": 0.65,
        "axes.edgecolor": DARK, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def panel_label(ax: mpl.axes.Axes, label: str) -> None:
    ax.text(
        -0.15, 1.035, label, transform=ax.transAxes, fontsize=9.5,
        fontweight="bold", va="bottom",
    )


def export_figure(
    fig: mpl.figure.Figure, output_dir: Path, stem: str
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    # Rasterize only filled response fields at 600 dpi. Axes, contours, labels
    # and scenario markers stay vector, avoiding PDF polygon stitching seams.
    for ax in fig.axes:
        for artist in ax.collections:
            if getattr(artist, "filled", False):
                artist.set_zorder(-10)
                ax.set_rasterization_zorder(0)
    for suffix in (".svg", ".pdf", ".png", ".tiff"):
        path = output_dir / f"{stem}{suffix}"
        kwargs = {"dpi": 600}
        if suffix in {".png", ".tiff"}:
            kwargs["dpi"] = 600
        if suffix == ".tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path, **kwargs)
        if suffix == ".svg":
            text = "\n".join(
                line.rstrip()
                for line in path.read_text(encoding="utf-8").splitlines()
            ) + "\n"
            path.write_text(text, encoding="utf-8")
        outputs.append(path)
    plt.close(fig)
    return outputs


def contour_label_positions(
    contours,
    path_x: np.ndarray,
    path_y: np.ndarray,
    marker_x: np.ndarray,
    marker_y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    edge_margin: float = 0.05,
    min_clearance: float = 0.15,
) -> list[tuple[float, float]]:
    """Return one label position per contour level.

    Each position is the contour vertex with the largest distance, measured in
    normalised axis units, from the scenario path polyline and from the scenario
    markers, subject to a margin from the axes edges. This keeps the inline
    labels legible where the S0-S3 path crosses a contour. A level whose
    contour never leaves the edge margin (for example a 25% contour hugging
    the lower axis) is left unlabelled rather than clipped, as is a level whose
    best position would still sit within ``min_clearance`` of the path or a
    marker annotation.
    """
    x_span = xlim[1] - xlim[0]
    y_span = ylim[1] - ylim[0]
    qx = (np.asarray(path_x, float) - xlim[0]) / x_span
    qy = (np.asarray(path_y, float) - ylim[0]) / y_span
    mx = (np.asarray(marker_x, float) - xlim[0]) / x_span
    my = (np.asarray(marker_y, float) - ylim[0]) / y_span

    def clearance(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        px_n = (px - xlim[0]) / x_span
        py_n = (py - ylim[0]) / y_span
        distance = np.full(px_n.shape, np.inf)
        for i in range(len(qx) - 1):
            dx, dy = qx[i + 1] - qx[i], qy[i + 1] - qy[i]
            length2 = dx * dx + dy * dy
            if length2 > 0:
                t_par = np.clip(((px_n - qx[i]) * dx + (py_n - qy[i]) * dy) / length2, 0, 1)
            else:
                t_par = np.zeros_like(px_n)
            cx, cy = qx[i] + t_par * dx, qy[i] + t_par * dy
            distance = np.minimum(distance, np.hypot(px_n - cx, py_n - cy))
        for x0, y0 in zip(mx, my):
            distance = np.minimum(distance, np.hypot(px_n - x0, py_n - y0))
        return distance

    positions: list[tuple[float, float]] = []
    x_margin, y_margin = edge_margin * x_span, edge_margin * y_span
    for level_path in contours.get_paths():
        vertices = np.asarray(level_path.vertices, float)
        if vertices.size == 0:
            continue
        inside = (
            (vertices[:, 0] > xlim[0] + x_margin)
            & (vertices[:, 0] < xlim[1] - x_margin)
            & (vertices[:, 1] > ylim[0] + y_margin)
            & (vertices[:, 1] < ylim[1] - y_margin)
        )
        if not inside.any():
            continue
        candidates = vertices[inside]
        scores = clearance(candidates[:, 0], candidates[:, 1])
        best = int(np.argmax(scores))
        if scores[best] < min_clearance:
            continue
        positions.append((float(candidates[best, 0]), float(candidates[best, 1])))
    return positions


def make_main_figure(
    data: dict[str, pd.DataFrame], figure_dir: Path, source_dir: Path,
    *, write_source_data: bool = True,
) -> list[Path]:
    surface = data["surface"].loc[
        data["surface"]["scope_dimension"].eq("lad")
        & data["surface"][
            "annual_standing_increment_per_active_meter_gbp"
        ].eq(0)
    ].copy()
    coordinates = data["coordinates"].loc[
        data["coordinates"]["coordinate_scope"].eq(
            "locked LAD contribution"
        )
    ].copy()
    if write_source_data:
        source_dir.mkdir(parents=True, exist_ok=True)
        surface.to_csv(
            source_dir / "fig_03a_f_parametric_surface.csv", index=False
        )
        coordinates.to_csv(
            source_dir / "fig_03a_f_historical_coordinates.csv", index=False
        )

    fig, axes = plt.subplots(2, 3, figsize=(7.20, 5.40))
    levels = np.linspace(0, 1.00, 21)
    panel_ids = list("abcdef")
    mappable = None
    for position, (ax, lad) in enumerate(zip(axes.flat, LAD_ORDER)):
        subset = surface.loc[surface["scope_level"].eq(lad)]
        pivot = subset.pivot(
            index="gas_unit_price_multiplier",
            columns="electricity_unit_price_multiplier",
            values="share_property_p90_ge_10",
        ).sort_index().sort_index(axis=1)
        mappable = ax.contourf(
            pivot.columns.to_numpy(float), pivot.index.to_numpy(float),
            pivot.to_numpy(float), levels=levels, cmap="cividis",
            vmin=0, vmax=1.00, extend="neither",
        )
        contours = ax.contour(
            pivot.columns.to_numpy(float), pivot.index.to_numpy(float),
            pivot.to_numpy(float), levels=[0.25, 0.50, 0.75],
            colors="white", linewidths=0.55, alpha=0.85,
        )
        path = coordinates.loc[
            coordinates["scope_level"].eq(lad)
            & coordinates["scenario_id"].isin(["S0", "S1", "S2", "S3"])
        ].assign(
            order=lambda frame: frame["scenario_id"].map(
                {"S0": 0, "S1": 1, "S2": 2, "S3": 3}
            )
        ).sort_values("order")
        ax.plot(
            path["electricity_unit_price_multiplier"],
            path["gas_unit_price_multiplier"],
            color=DARK, linewidth=2.3, zorder=7,
        )
        ax.plot(
            path["electricity_unit_price_multiplier"],
            path["gas_unit_price_multiplier"],
            color="white", linewidth=1.0, marker="o", markersize=3.2,
            markeredgecolor=DARK, markeredgewidth=0.55, zorder=8,
        )
        for scenario, offset in (("S0", (4, 4)), ("S3", (4, -10))):
            point = path.loc[path["scenario_id"].eq(scenario)].iloc[0]
            ax.annotate(
                scenario,
                (point["electricity_unit_price_multiplier"],
                 point["gas_unit_price_multiplier"]),
                xytext=offset, textcoords="offset points", fontsize=5.8,
                color=DARK, zorder=10,
                bbox={"facecolor": "white", "edgecolor": "none",
                      "alpha": 0.78, "pad": 0.4},
            )
        secondary = coordinates.loc[coordinates["scope_level"].eq(lad)]
        s4 = secondary.loc[secondary["scenario_id"].eq("S4")]
        s6 = secondary.loc[
            secondary["scenario_id"].isin(["S6a", "S6b", "S6c"])
        ].sort_values("scenario_id")
        ax.scatter(
            s4["electricity_unit_price_multiplier"],
            s4["gas_unit_price_multiplier"], marker="D", s=20,
            facecolors="white", edgecolors=TEAL, linewidths=1.0, zorder=9,
        )
        ax.plot(
            s6["electricity_unit_price_multiplier"],
            s6["gas_unit_price_multiplier"], color=BLUE,
            linewidth=0.75, linestyle=(0, (2, 2)), zorder=7,
        )
        ax.scatter(
            s6["electricity_unit_price_multiplier"],
            s6["gas_unit_price_multiplier"], marker="^", s=19,
            facecolors="white", edgecolors=BLUE, linewidths=0.9, zorder=9,
        )
        # Contour labels are placed at the contour vertex farthest from the
        # S0-S3 path and the S4/S6 markers so the path cannot occlude them
        # (previously a crossing path could make "75%" read as "5%").
        label_positions = contour_label_positions(
            contours,
            path_x=path["electricity_unit_price_multiplier"].to_numpy(float),
            path_y=path["gas_unit_price_multiplier"].to_numpy(float),
            marker_x=np.concatenate([
                s4["electricity_unit_price_multiplier"].to_numpy(float),
                s6["electricity_unit_price_multiplier"].to_numpy(float),
            ]),
            marker_y=np.concatenate([
                s4["gas_unit_price_multiplier"].to_numpy(float),
                s6["gas_unit_price_multiplier"].to_numpy(float),
            ]),
            xlim=(1.0, 3.0),
            ylim=(1.0, 4.5),
        )
        if label_positions:
            ax.clabel(
                contours, fmt=lambda value: f"{100 * value:.0f}%",
                fontsize=5.7, inline=True, inline_spacing=2,
                manual=label_positions, zorder=11,
            )
        count = int(subset["property_count"].iloc[0])
        name = DISPLAY_NAMES.get(lad, lad)
        ax.set_title(f"{name} ($n$={count:,})", loc="left", fontweight="bold")
        ax.set_xlim(1.0, 3.0)
        ax.set_ylim(1.0, 4.5)
        ax.set_xticks([1, 2, 3])
        ax.set_yticks([1, 2, 3, 4, 4.5])
        for state, case in CASE_STRESSES.items():
            x, y = case["electricity_multiplier"], case["gas_multiplier"]
            # Preserve exact boundary coordinates while drawing complete symbols.
            marker, = ax.plot(
                [x], [y], linestyle="none", marker=case["marker"],
                markersize=case["marker_size"], markerfacecolor=DARK,
                markeredgecolor="white", markeredgewidth=0.75,
                zorder=12, clip_on=False,
            )
            marker.set_gid(f"stress-case-{state}-{panel_ids[position]}")
            if position == 0:
                ax.annotate(
                    case["label"], (x, y),
                    xytext=(7, 7) if state == "gas_3x" else (-7, 7),
                    textcoords="offset points",
                    ha="left" if state == "gas_3x" else "right",
                    va="bottom", fontsize=6.0, fontweight="bold",
                    color=DARK, zorder=13,
                    bbox={"facecolor": "white", "edgecolor": "none",
                          "alpha": 0.85, "pad": 0.6},
                )
        if position >= 3:
            ax.set_xlabel("Electricity unit-price multiplier")
        if position % 3 == 0:
            ax.set_ylabel("Gas unit-price multiplier")
        ax.tick_params(length=2.2, width=0.55)
        panel_label(ax, panel_ids[position])

    fig.subplots_adjust(
        left=0.08, right=0.89, top=0.95, bottom=0.17,
        wspace=0.24, hspace=0.30,
    )
    color_ax = fig.add_axes([0.91, 0.19, 0.018, 0.69])
    colorbar = fig.colorbar(mappable, cax=color_ax)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    colorbar.set_ticks([0, .25, .5, .75, 1])
    colorbar.set_label("Properties with P90 burden at or above 10%")
    legend = [
        Line2D([0], [0], color=DARK, marker="o", markerfacecolor="white",
               markersize=4, linewidth=1.2, label="S0-S3 unit-rate path"),
        Line2D([0], [0], color=TEAL, marker="D", markerfacecolor="white",
               linestyle="none", markersize=4, label="S4 buffered point"),
        Line2D([0], [0], color=BLUE, marker="^", markerfacecolor="white",
               linestyle=(0, (2, 2)), markersize=4, label="S6a-S6c: 2026 Q1-Q3"),
    ]
    case_legend = [
        Line2D([0], [0], color=DARK, marker=case["marker"],
               markerfacecolor=DARK, markeredgecolor="white",
               markeredgewidth=0.75, markersize=case["marker_size"],
               linestyle="none", label=case["label"])
        for case in CASE_STRESSES.values()
    ]
    fig.legend(
        handles=case_legend, loc="lower center", bbox_to_anchor=(0.49, 0.060),
        ncol=2, frameon=False, handlelength=1.4, columnspacing=2.2,
    )
    fig.legend(
        handles=legend, loc="lower center", bbox_to_anchor=(0.49, 0.016),
        ncol=3, frameon=False, handlelength=2.0, columnspacing=1.8,
    )
    return export_figure(
        fig, figure_dir, "fig_03_parametric_price_response"
    )


def _clean_axes(ax: mpl.axes.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(
            axis=grid_axis, color="#D9D9D9", linewidth=0.45, alpha=0.8
        )
        ax.set_axisbelow(True)


def make_si_figure(
    data: dict[str, pd.DataFrame], figure_dir: Path, source_dir: Path
) -> list[Path]:
    source_dir.mkdir(parents=True, exist_ok=True)
    surface = data["surface"]
    pooled = surface.loc[surface["scope_dimension"].eq("all_core")].copy()
    zero = pooled.loc[
        pooled["annual_standing_increment_per_active_meter_gbp"].eq(0)
    ]
    fixed = pooled.loc[
        pooled["annual_standing_increment_per_active_meter_gbp"].eq(100)
    ]
    keys = [
        "gas_unit_price_multiplier", "electricity_unit_price_multiplier"
    ]
    fixed_change = zero[keys + ["share_property_p90_ge_10"]].merge(
        fixed[keys + ["share_property_p90_ge_10"]],
        on=keys, suffixes=("_zero", "_gbp100"), validate="one_to_one",
    )
    fixed_change["share_change"] = (
        fixed_change["share_property_p90_ge_10_gbp100"]
        - fixed_change["share_property_p90_ge_10_zero"]
    )
    critical = data["critical"].copy()
    critical_summary = critical.groupby("ladnm", as_index=False).agg(
        lsoa_count=("lsoa21cd", "size"),
        baseline_high_count=("already_at_or_above_10_at_s0", "sum"),
        gas_q25=("gas_critical_multiplier", lambda x: x.quantile(0.25)),
        gas_median=("gas_critical_multiplier", "median"),
        gas_q75=("gas_critical_multiplier", lambda x: x.quantile(0.75)),
        electricity_q25=(
            "electricity_critical_multiplier", lambda x: x.quantile(0.25)
        ),
        electricity_median=("electricity_critical_multiplier", "median"),
        electricity_q75=(
            "electricity_critical_multiplier", lambda x: x.quantile(0.75)
        ),
        combined_median=("combined_critical_multiplier", "median"),
    )
    benchmark = data["benchmark"].loc[
        data["benchmark"]["scope_dimension"].eq("all_core")
    ].copy()
    weights = data["weights"].copy()
    fixed_change.to_csv(
        source_dir / "fig_s08a_fixed_charge_surface.csv", index=False
    )
    critical.to_csv(
        source_dir / "fig_s08b_lsoa_critical_multipliers.csv", index=False
    )
    benchmark.to_csv(
        source_dir / "fig_s08c_proportional_invariance.csv", index=False
    )
    weights.to_csv(
        source_dir / "fig_s08d_fpar_weight_sensitivity.csv", index=False
    )

    fig, axes = plt.subplots(2, 2, figsize=(7.20, 5.25))
    ax_a, ax_b, ax_c, ax_d = axes.flat
    pivot = fixed_change.pivot(
        index="gas_unit_price_multiplier",
        columns="electricity_unit_price_multiplier",
        values="share_change",
    ).sort_index().sort_index(axis=1)
    heat = ax_a.contourf(
        pivot.columns.to_numpy(float), pivot.index.to_numpy(float),
        pivot.to_numpy(float), levels=np.linspace(0.02, 0.10, 17),
        cmap="magma", extend="both",
    )
    bar = fig.colorbar(heat, ax=ax_a, fraction=0.048, pad=0.025)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    bar.set_label("Increase in high-burden share", fontsize=6.5)
    ax_a.set_xlabel("Electricity unit-price multiplier")
    ax_a.set_ylabel("Gas unit-price multiplier")
    ax_a.set_xticks([1, 2, 3])
    ax_a.set_yticks([1, 2, 3, 4, 4.5])
    ax_a.set_title(
        "Annual fixed-charge increment: GBP 100 per active meter",
        loc="left", fontweight="bold",
    )
    panel_label(ax_a, "a")

    critical_summary["order"] = critical_summary["ladnm"].map(
        {lad: index for index, lad in enumerate(LAD_ORDER)}
    )
    critical_summary = critical_summary.sort_values("order")
    y = np.arange(len(critical_summary))
    for prefix, color, marker, offset, label in (
        ("gas", ORANGE, "o", -0.10, "Gas price"),
        ("electricity", BLUE, "s", 0.10, "Electricity price"),
    ):
        median = critical_summary[f"{prefix}_median"].to_numpy(float)
        lower = median - critical_summary[f"{prefix}_q25"].to_numpy(float)
        upper = critical_summary[f"{prefix}_q75"].to_numpy(float) - median
        ax_b.errorbar(
            median, y + offset, xerr=np.vstack([lower, upper]), fmt=marker,
            color=color, ecolor=color, markersize=3.6, capsize=2.0,
            linewidth=0.9, label=label,
        )
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(
        [DISPLAY_NAMES.get(value, value)
         for value in critical_summary["ladnm"]]
    )
    ax_b.invert_yaxis()
    ax_b.set_xlim(1, 14)
    ax_b.set_xlabel("Critical unit-price multiplier")
    ax_b.set_title(
        "LSOA structural thresholds (median and IQR)",
        loc="left", fontweight="bold",
    )
    ax_b.legend(frameon=False, loc="lower right")
    _clean_axes(ax_b, "x")
    panel_label(ax_b, "b")

    ax_c.plot(
        benchmark["common_unit_price_multiplier"],
        benchmark["share_property_p90_ge_10"],
        color=DARK, linewidth=1.4, label="Exact proportional identity",
    )
    ax_c.scatter(
        benchmark["common_unit_price_multiplier"],
        benchmark["accepted_dynamic_share_property_p90_ge_10"],
        facecolors="white", edgecolors=ORANGE, s=14, linewidths=0.8,
        label="Accepted one-dimensional grid", zorder=3,
    )
    ax_c.set_xlim(1, 3)
    ax_c.set_ylim(0, 1.02)
    ax_c.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_c.set_xlabel("Common gas-electricity multiplier")
    ax_c.set_ylabel("Properties with P90 burden at or above 10%")
    ax_c.set_title(
        "Proportional-shock invariance benchmark",
        loc="left", fontweight="bold",
    )
    ax_c.text(
        0.04, 0.94, r"Rank $\rho=1$ exactly" + "\n"
        + r"max $|\Delta|=3.1\times10^{-11}$",
        transform=ax_c.transAxes, va="top", fontsize=6.4,
    )
    ax_c.legend(frameon=False, loc="lower right")
    _clean_axes(ax_c, "both")
    ax_c.text(
        -0.12, 1.045, "c", transform=ax_c.transAxes, fontsize=9.5,
        fontweight="bold", va="bottom",
    )

    variants = weights.loc[
        weights["scenario_weight_scheme"].ne("equal_weight")
    ].copy()
    label_map = {
        "S1_only": "S1 only", "S2_only": "S2 only", "S3_only": "S3 only",
        "leave_S1_out": "Leave S1 out", "leave_S2_out": "Leave S2 out",
        "leave_S3_out": "Leave S3 out", "S1_dominant": "S1 dominant",
        "S2_dominant": "S2 dominant", "S3_dominant": "S3 dominant",
    }
    variants["display"] = variants["scenario_weight_scheme"].map(label_map)
    y = np.arange(len(variants))
    ax_d.scatter(
        variants["lsoa_fpar_spearman_vs_equal"], y - 0.10,
        color=ORANGE, s=18, marker="o", label="LSOA FPaR Spearman",
    )
    ax_d.scatter(
        variants["broad_hidden_jaccard_vs_equal"], y + 0.10,
        color=BLUE, s=18, marker="s", label="Broad-class Jaccard",
    )
    ax_d.axvline(1, color="#777777", linewidth=0.7, linestyle=":")
    ax_d.set_yticks(y)
    ax_d.set_yticklabels(variants["display"])
    ax_d.invert_yaxis()
    ax_d.set_xlim(0.80, 1.005)
    ax_d.set_xlabel("Agreement with equal-weight centre")
    ax_d.set_title(
        "Scenario-design-weight sensitivity",
        loc="left", fontweight="bold",
    )
    ax_d.text(
        0.02, 0.03, "High-risk count = 441 in every scheme\n"
        "Broad hidden count = 179-183",
        transform=ax_d.transAxes, fontsize=6.2, va="bottom",
    )
    ax_d.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.24),
        ncol=2, columnspacing=1.4, handletextpad=0.5,
    )
    _clean_axes(ax_d, "x")
    panel_label(ax_d, "d")
    fig.subplots_adjust(
        left=0.10, right=0.98, top=0.94, bottom=0.16,
        wspace=0.38, hspace=0.38,
    )
    return export_figure(
        fig, figure_dir, "fig_s08_parametric_robustness"
    )


def write_tables(
    data: dict[str, pd.DataFrame], table_dir: Path
) -> list[Path]:
    table_dir.mkdir(parents=True, exist_ok=True)
    critical = data["critical"].groupby("ladnm", as_index=False).agg(
        lsoa_count=("lsoa21cd", "size"),
        baseline_high=("already_at_or_above_10_at_s0", "sum"),
        gas_q25=("gas_critical_multiplier", lambda x: x.quantile(0.25)),
        gas_median=("gas_critical_multiplier", "median"),
        gas_q75=("gas_critical_multiplier", lambda x: x.quantile(0.75)),
        elec_q25=("electricity_critical_multiplier", lambda x: x.quantile(0.25)),
        elec_median=("electricity_critical_multiplier", "median"),
        elec_q75=("electricity_critical_multiplier", lambda x: x.quantile(0.75)),
        common_median=("combined_critical_multiplier", "median"),
    )
    critical["order"] = critical["ladnm"].map(
        {lad: index for index, lad in enumerate(LAD_ORDER)}
    )
    critical = critical.sort_values("order")
    lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{LSOA structural critical unit-price multipliers.}",
        r"\label{tab:supp-parametric-critical}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Area & LSOAs & High at S0 & Gas median [IQR] & Electricity median [IQR] & Common median \\",
        r"\midrule",
    ]
    for row in critical.itertuples(index=False):
        name = DISPLAY_NAMES.get(row.ladnm, row.ladnm)
        lines.append(
            f"{name} & {int(row.lsoa_count):,} & {int(row.baseline_high):,} & "
            f"{row.gas_median:.2f} [{row.gas_q25:.2f}--{row.gas_q75:.2f}] & "
            f"{row.elec_median:.2f} [{row.elec_q25:.2f}--{row.elec_q75:.2f}] & "
            f"{row.common_median:.2f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} Each multiplier is the unit-price factor at which an LSOA's mean property P90 burden reaches 10\%, holding the other unit price at S0 and the standing-charge increment at zero. Values at or below one denote LSOAs already at or above the threshold at S0. The common multiplier is an algebraic proportional-shock reference. These are structural thresholds, not observed adaptive capacity.\end{minipage}",
        r"\end{table}",
    ])
    critical_path = table_dir / "parametric_critical_multipliers.tex"
    critical_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    weights = data["weights"]
    label_map = {
        "equal_weight": "Equal", "S1_only": "S1 only",
        "S2_only": "S2 only", "S3_only": "S3 only",
        "leave_S1_out": "Leave S1 out", "leave_S2_out": "Leave S2 out",
        "leave_S3_out": "Leave S3 out", "S1_dominant": "S1 dominant",
        "S2_dominant": "S2 dominant", "S3_dominant": "S3 dominant",
    }
    lines = [
        r"\begin{table}[!tbp]",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Sensitivity to S1--S3 analytical design weights.}",
        r"\label{tab:supp-fpar-weight-sensitivity}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccrrr}",
        r"\toprule",
        r"Scheme & $w_1$ & $w_2$ & $w_3$ & FPaR $\rho$ & High-risk Jaccard & Broad $n$ / Jaccard & Strict $n$ / Jaccard \\",
        r"\midrule",
    ]
    for row in weights.itertuples(index=False):
        lines.append(
            f"{label_map[row.scenario_weight_scheme]} & "
            f"{row.weight_s1:.2f} & {row.weight_s2:.2f} & {row.weight_s3:.2f} & "
            f"{row.lsoa_fpar_spearman_vs_equal:.3f} & "
            f"{row.high_future_risk_jaccard_vs_equal:.3f} & "
            f"{int(row.broad_hidden_lsoa_count)} / "
            f"{row.broad_hidden_jaccard_vs_equal:.3f} & "
            f"{int(row.strict_hidden_lsoa_count)} / "
            f"{row.strict_hidden_jaccard_vs_equal:.3f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} Correlations and Jaccard overlaps are calculated across the 1,754 assessable LSOAs against the equal-weight centre. All schemes retain 441 high-risk LSOAs because the within-LAD upper-quarter rule fixes the count, although membership changes. Weights define analytical emphasis and are not occurrence probabilities.\end{minipage}",
        r"\end{table}",
    ])
    weight_path = table_dir / "fpar_weight_sensitivity.tex"
    weight_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [critical_path, weight_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--writing-root", type=Path, default=DEFAULT_WRITING_ROOT
    )
    parser.add_argument(
        "--main-only", action="store_true",
        help="Refresh the main figure and manifest, retaining existing SI and Source Data files.",
    )
    args = parser.parse_args()
    writing_root = args.writing_root.resolve()
    figure_dir = writing_root / "paper1/figures"
    main_source = figure_dir / "source_data"
    si_source = writing_root / "paper1/supplementary/source_data"
    table_dir = writing_root / "paper1/supplementary/sections/tables"
    pointer, run_dir = resolve_run()
    data = load_data(run_dir)
    configure_style()
    outputs = make_main_figure(
        data, figure_dir, main_source, write_source_data=not args.main_only
    )
    if args.main_only:
        outputs.extend(
            figure_dir / f"fig_s08_parametric_robustness{suffix}"
            for suffix in (".svg", ".pdf", ".png", ".tiff")
        )
        table_outputs = [table_dir / "parametric_critical_multipliers.tex",
                         table_dir / "fpar_weight_sensitivity.tex"]
    else:
        outputs.extend(make_si_figure(data, figure_dir, si_source))
        table_outputs = write_tables(data, table_dir)
    source_paths = [
        main_source / "fig_03a_f_parametric_surface.csv",
        main_source / "fig_03a_f_historical_coordinates.csv",
        si_source / "fig_s08a_fixed_charge_surface.csv",
        si_source / "fig_s08b_lsoa_critical_multipliers.csv",
        si_source / "fig_s08c_proportional_invariance.csv",
        si_source / "fig_s08d_fpar_weight_sensitivity.csv",
    ]
    surface = data["surface"]
    pooled_zero = surface.loc[
        surface["scope_dimension"].eq("all_core")
        & surface["annual_standing_increment_per_active_meter_gbp"].eq(0)
    ]
    gas_only = float(pooled_zero.loc[
        pooled_zero["gas_unit_price_multiplier"].eq(3)
        & pooled_zero["electricity_unit_price_multiplier"].eq(1),
        "share_property_p90_ge_10",
    ].iloc[0])
    electricity_only = float(pooled_zero.loc[
        pooled_zero["gas_unit_price_multiplier"].eq(1)
        & pooled_zero["electricity_unit_price_multiplier"].eq(3),
        "share_property_p90_ge_10",
    ].iloc[0])
    diff_columns = [
        column for column in data["benchmark"].columns
        if column.startswith("difference_vs_accepted_dynamic_")
    ]
    max_diagonal_difference = float(
        data["benchmark"][diff_columns].abs().max().max()
    )
    primary_coordinates = data["coordinates"].loc[
        data["coordinates"]["scenario_id"].isin(["S0", "S1", "S2", "S3"])
    ]
    axes_ok = bool(
        primary_coordinates["gas_unit_price_multiplier"].between(1, 4.5).all()
        and primary_coordinates[
            "electricity_unit_price_multiplier"
        ].between(1, 3).all()
    )
    raster_dimensions = {}
    for path in outputs:
        if path.suffix in {".png", ".tiff"}:
            with Image.open(path) as image:
                raster_dimensions[path.name] = image.size
    checks = [
        ("parametric_pointer_pass", pointer["qa_status"] == "PASS",
         pointer["qa_status"]),
        ("figure_export_count", len(outputs) == 8, len(outputs)),
        ("source_data_count", len(source_paths) == 6, len(source_paths)),
        ("latex_table_count", len(table_outputs) == 2, len(table_outputs)),
        ("all_outputs_nonempty", all(
            path.exists() and path.stat().st_size > 0
            for path in outputs + source_paths + table_outputs
        ), len(outputs + source_paths + table_outputs)),
        ("main_surface_row_count", len(pd.read_csv(source_paths[0])) == 990,
         len(pd.read_csv(source_paths[0]))),
        ("main_coordinate_row_count", len(pd.read_csv(source_paths[1])) == 48,
         len(pd.read_csv(source_paths[1]))),
        ("primary_s0_s3_inside_axes", axes_ok, axes_ok),
        ("composition_response_not_degenerate", gas_only > electricity_only,
         {"gas_plus_200": gas_only, "electricity_plus_200": electricity_only}),
        ("proportional_diagonal_reconciles_dynamic",
         max_diagonal_difference < 5e-11, max_diagonal_difference),
        ("weight_schemes_complete", len(data["weights"]) == 10,
         len(data["weights"])),
        ("assessable_lsoa_contract",
         data["weights"]["assessable_lsoa_count"].eq(1754).all(),
         sorted(data["weights"]["assessable_lsoa_count"].unique())),
        ("high_risk_count_constant",
         data["weights"]["high_future_risk_lsoa_count"].eq(441).all(),
         sorted(data["weights"]["high_future_risk_lsoa_count"].unique())),
        ("broad_hidden_range",
         (int(data["weights"]["broad_hidden_lsoa_count"].min()),
          int(data["weights"]["broad_hidden_lsoa_count"].max())) == (179, 183),
         [int(data["weights"]["broad_hidden_lsoa_count"].min()),
          int(data["weights"]["broad_hidden_lsoa_count"].max())]),
        ("critical_lsoa_count", len(data["critical"]) == 1781,
         len(data["critical"])),
        ("raster_width_at_least_4000",
         all(width >= 4000 for width, _ in raster_dimensions.values()),
         raster_dimensions),
        ("figure_files_under_50mb",
         all(path.stat().st_size < 50 * 1024 * 1024 for path in outputs),
         {path.name: path.stat().st_size for path in outputs}),
        ("editable_vector_exports",
         sum(path.suffix in {".svg", ".pdf"} for path in outputs) == 4,
         "two SVG and two PDF files"),
    ]
    qa = pd.DataFrame(checks, columns=["check_id", "pass", "observed"])
    qa["status"] = np.where(qa["pass"], "PASS", "FAIL")
    if qa["status"].eq("FAIL").any():
        raise RuntimeError(qa.query("status == 'FAIL'").to_string(index=False))
    qa_path = figure_dir / "parametric_response_figure_qa.csv"
    qa.to_csv(qa_path, index=False, lineterminator="\n")
    manifest = {
        "publication_role":
            "Paper 1 gas-electricity parametric response and robustness figures",
        "canonical_parametric_run": pointer["run_id"],
        "coordinate_revision": json.loads((REVISION_ROOT / "canonical_run.json").read_text()),
        "canonical_parametric_manifest_sha256":
            pointer["run_manifest_sha256"],
        "figure_contract":
            "fuel-price composition changes the speed at which urban systems cross high burden; price-state coordinates anchor rather than validate the response space",
        "generator": "scripts/generate_paper1_parametric_price_response_figures.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "display": "main Figure 1; Supplementary Figure S8",
        "highlighted_stress_cases": CASE_STRESSES,
        "outputs": {
            path.name: {
                "sha256": sha256_file(path), "bytes": path.stat().st_size
            } for path in outputs
        },
        "source_data": {
            path.name: {
                "sha256": sha256_file(path), "bytes": path.stat().st_size
            } for path in source_paths
        },
        "latex_tables": {
            path.name: {
                "sha256": sha256_file(path), "bytes": path.stat().st_size
            } for path in table_outputs
        },
        "qa": {
            "pass": int(qa["pass"].sum()),
            "fail": int((~qa["pass"]).sum()),
        },
        "interpretation_limits": [
            "the grid is deterministic and is not a price forecast",
            "historical, contemporary and policy-counterfactual coordinates anchor the design and are not outcome observations",
            "surface coordinates exclude historical standing-charge changes",
            "S3 is an unmitigated underlying-cap counterfactual",
            "S4 is a constructed tariff-price-buffering comparison",
            "scenario design weights are not occurrence probabilities",
            "critical multipliers are not adaptive capacity or resilience",
        ],
    }
    manifest_path = figure_dir / "parametric_response_figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Generated {4 if args.main_only else len(outputs)} parametric figure exports")
    print(f"Figure QA: {int(qa['pass'].sum())} PASS / 0 FAIL")


if __name__ == "__main__":
    main()
