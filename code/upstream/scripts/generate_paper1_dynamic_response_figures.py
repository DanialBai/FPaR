"""Generate Paper 1 dynamic-response Figure 2 and Supplementary Figures S5--S6."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WRITING_ROOT = ANALYSIS_ROOT.parent / "Household Fuel Price Risk Paper"
DYNAMIC_ROOT = ANALYSIS_ROOT / "outputs/six_area_dynamic_stress_response_v2"
PRICE_ROOT = ANALYSIS_ROOT / "outputs/six_area_price_spine_v2"
REVISION_ROOT = ANALYSIS_ROOT / "outputs/six_area_price_space_revision_v1"
RISK_ROOT = ANALYSIS_ROOT / "outputs/six_area_income_linked_risk_v2"
DARK = "#222222"
GREY = "#D9D9D9"
QUINTILE_ORDER = ["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]
QUINTILE_DISPLAY = {
    "Q1 (lowest)": "Q1: lowest 20%",
    "Q2": "Q2: 20-40%",
    "Q3": "Q3: 40-60%",
    "Q4": "Q4: 60-80%",
    "Q5 (highest)": "Q5: highest 20%",
}
QUINTILE_COLORS = ["#56B4E9", "#009E73", "#E69F00", "#D55E00", "#8B1A1A"]
BAND_ORDER = ["<5%", "5-<10%", "10-<20%", ">=20%"]
BAND_DISPLAY = {
    "<5%": "<5%",
    "5-<10%": "5-<10%",
    "10-<20%": "10-<20%",
    ">=20%": "≥20%",
}
STAGE_ORDER = ["already_at_S0", "first_at_S1", "first_at_S2", "first_at_S3", "below_through_S3"]
STAGE_COLORS = ["#7F0000", "#D55E00", "#E69F00", "#0072B2", "#D9D9D9"]


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.4,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.65,
            "axes.edgecolor": DARK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def clean_axes(ax: mpl.axes.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#D9D9D9", linewidth=0.45, alpha=0.8)
        ax.set_axisbelow(True)


def panel_label(ax: mpl.axes.Axes, label: str, x: float = -0.13, y: float = 1.04) -> mpl.text.Text:
    return ax.text(x, y, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def export_figure(fig: mpl.figure.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in (".svg", ".pdf", ".png", ".tiff"):
        path = output_dir / f"{stem}{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
        if suffix == ".svg":
            clean_svg = "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n"
            path.write_text(clean_svg, encoding="utf-8")
        outputs.append(path)
    plt.close(fig)
    return outputs


def resolve_run(root: Path, publication_name: str) -> tuple[dict, Path]:
    pointer_path = root / "canonical_run.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("qa_status") != "PASS":
        raise RuntimeError(f"{publication_name} pointer is not PASS")
    run_dir = root / pointer["relative_path"]
    manifest_path = run_dir / "qa/run_manifest.json"
    if sha256_file(manifest_path) != pointer["run_manifest_sha256"]:
        raise RuntimeError(f"{publication_name} manifest hash differs from pointer")
    return pointer, run_dir


def load_data(dynamic_run: Path, price_run: Path, risk_run: Path) -> dict[str, pd.DataFrame]:
    analytical = dynamic_run / "analytical"
    price_analytical = price_run / "analytical"
    risk_analytical = risk_run / "analytical"
    return {
        "first": pd.read_csv(analytical / "first_crossing_by_group.csv"),
        "scenario": pd.read_csv(analytical / "scenario_response_by_group.csv"),
        "transition": pd.read_csv(analytical / "baseline_to_s3_transition.csv"),
        "rank": pd.read_csv(analytical / "rank_persistence.csv"),
        "unit": pd.read_csv(analytical / "unit_price_response_by_group.csv"),
        "standing": pd.read_csv(analytical / "standing_charge_response_by_group.csv"),
        "headroom": pd.read_csv(analytical / "structural_headroom_by_group.csv"),
        "pathways": pd.read_csv(analytical / "hidden_pathway_decomposition.csv"),
        "population": pd.read_csv(analytical / "classified_area_population_context.csv"),
        "cap_context": pd.read_csv(price_analytical / "contextual_cap_period_timeline.csv"),
        "common_prices": pd.read_csv(price_analytical / "six_lad_common_price_spine.csv"),
        "regional_prices": pd.read_csv(price_analytical / "regional_price_spine.csv"),
        "baseline": pd.read_parquet(
            risk_analytical / "property_baseline_burden_metrics.parquet",
            columns=["property_id", "baseline_burden_P90", "risk_estimability_status"],
        ),
    }


def derive_quintile_definitions(baseline: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the accepted deterministic S0 P90-burden grouping and its cutpoints."""
    core = baseline.loc[
        baseline["risk_estimability_status"].eq("core_risk_estimable"),
        ["property_id", "baseline_burden_P90"],
    ].copy()
    core = core.sort_values(["baseline_burden_P90", "property_id"], kind="mergesort").reset_index(drop=True)
    codes = np.floor(np.arange(len(core), dtype=float) * 5.0 / len(core)).astype(np.int8)
    core["quintile_id"] = [QUINTILE_ORDER[code] for code in codes]
    definitions = (
        core.groupby("quintile_id", sort=False, observed=True)
        .agg(
            property_count=("property_id", "size"),
            observed_min_p90_burden=("baseline_burden_P90", "min"),
            observed_max_p90_burden=("baseline_burden_P90", "max"),
            mean_p90_burden=("baseline_burden_P90", "mean"),
        )
        .reindex(QUINTILE_ORDER)
        .reset_index()
    )
    definitions["display_label"] = definitions["quintile_id"].map(QUINTILE_DISPLAY)
    definitions["rank_lower_percent"] = [0, 20, 40, 60, 80]
    definitions["rank_upper_percent"] = [20, 40, 60, 80, 100]
    definitions["sample_share"] = definitions["property_count"] / len(core)
    definitions["tie_rule"] = "burden value, then pseudonymous property identifier"
    return definitions[
        [
            "quintile_id",
            "display_label",
            "rank_lower_percent",
            "rank_upper_percent",
            "property_count",
            "sample_share",
            "observed_min_p90_burden",
            "observed_max_p90_burden",
            "mean_p90_burden",
            "tie_rule",
        ]
    ]


def prepare_price_context(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Build privacy-safe contextual price indices without altering accepted outputs."""
    context = data["cap_context"].copy()
    context["period_start"] = pd.to_datetime(context["period_start"])
    context["period_end"] = pd.to_datetime(context["period_end"])
    if len(context) != 38 or context[["period_start", "period_end"]].drop_duplicates().shape[0] != 19:
        raise ValueError("contextual cap timeline must contain 19 two-fuel periods")

    periods = context[["period_start", "period_end"]].drop_duplicates().sort_values("period_start")
    for fuel in ("electricity", "gas"):
        subset = context.loc[
            context["fuel"].eq(fuel),
            ["period_start", "period_end", "unit_rate_p_per_kwh_inc_vat", "standing_p_per_day_inc_vat"],
        ].rename(
            columns={
                "unit_rate_p_per_kwh_inc_vat": f"{fuel}_unit_rate_p_per_kwh_inc_vat",
                "standing_p_per_day_inc_vat": f"{fuel}_standing_p_per_day_inc_vat",
            }
        )
        periods = periods.merge(subset, on=["period_start", "period_end"], validate="one_to_one")
    periods["period_midpoint"] = periods["period_start"] + (periods["period_end"] - periods["period_start"]) / 2
    periods["period_days"] = (periods["period_end"] - periods["period_start"]).dt.days + 1
    scenario_by_start = {
        pd.Timestamp("2021-04-01"): "S0",
        pd.Timestamp("2021-10-01"): "S1",
        pd.Timestamp("2022-04-01"): "S2",
        pd.Timestamp("2022-10-01"): "S3",
        pd.Timestamp("2026-01-01"): "S6a",
        pd.Timestamp("2026-04-01"): "S6b",
        pd.Timestamp("2026-07-01"): "S6c",
    }
    periods["analytical_scenario_id"] = periods["period_start"].map(scenario_by_start).fillna("context only")
    periods["annualised_dual_fuel_gbp"] = (
        3_100 * periods["electricity_unit_rate_p_per_kwh_inc_vat"]
        + 12_000 * periods["gas_unit_rate_p_per_kwh_inc_vat"]
        + 365
        * (
            periods["electricity_standing_p_per_day_inc_vat"]
            + periods["gas_standing_p_per_day_inc_vat"]
        )
    ) / 100
    s0_mask = periods["period_start"].eq(pd.Timestamp("2021-04-01"))
    s3_mask = periods["period_start"].eq(pd.Timestamp("2022-10-01"))
    s0_row = periods.loc[s0_mask].iloc[0]
    periods["dual_fuel_index_s0_100"] = 100 * periods["annualised_dual_fuel_gbp"] / s0_row["annualised_dual_fuel_gbp"]

    unit_context = []
    standing_context = []
    for fuel in ("electricity", "gas"):
        unit_column = f"{fuel}_unit_rate_p_per_kwh_inc_vat"
        standing_column = f"{fuel}_standing_p_per_day_inc_vat"
        for frames, value_column, base_value, value_name in (
            (unit_context, unit_column, float(s0_row[unit_column]), "unit_rate_p_per_kwh_inc_vat"),
            (standing_context, standing_column, float(s0_row[standing_column]), "standing_p_per_day_inc_vat"),
        ):
            component = periods[
                ["period_start", "period_end", "period_midpoint", "period_days", "analytical_scenario_id", value_column]
            ].copy()
            component["fuel"] = fuel
            component = component.rename(columns={value_column: value_name})
            component["index_s0_100"] = 100 * component[value_name] / base_value
            frames.append(component)
    unit_context_df = pd.concat(unit_context, ignore_index=True)
    standing_context_df = pd.concat(standing_context, ignore_index=True)

    common = data["common_prices"].query(
        "row_role == 'common_reference' and payment_method == 'Direct Debit' and scenario_id in ['S0', 'S4']"
    ).copy()

    def annualised_common_cost(scenario_id: str) -> float:
        subset = common.loc[common["scenario_id"].eq(scenario_id)].set_index("fuel")
        return float(
            (
                3_100 * subset.loc["electricity", "unit_rate_p_per_kwh_inc_vat"]
                + 12_000 * subset.loc["gas", "unit_rate_p_per_kwh_inc_vat"]
                + 365
                * (
                    subset.loc["electricity", "standing_p_per_day_inc_vat"]
                    + subset.loc["gas", "standing_p_per_day_inc_vat"]
                )
            )
            / 100
        )

    common_s0_cost = annualised_common_cost("S0")
    common_s4_cost = annualised_common_cost("S4")
    composite = periods.copy()
    composite["series_id"] = "published_underlying_cap"
    composite["price_geography"] = "GB average"
    s4 = pd.DataFrame(
        [
            {
                "period_start": pd.Timestamp("2022-10-01"),
                "period_end": pd.Timestamp("2022-12-31"),
                "period_midpoint": pd.Timestamp("2022-11-15"),
                "period_days": 92,
                "analytical_scenario_id": "S4",
                "annualised_dual_fuel_gbp": common_s4_cost,
                "dual_fuel_index_s0_100": 100 * common_s4_cost / common_s0_cost,
                "series_id": "S4_buffered_common_reference",
                "price_geography": "six-LAD equal-weight common reference",
            }
        ]
    )
    composite_plot = pd.concat(
        [
            composite[
                [
                    "period_start",
                    "period_end",
                    "period_midpoint",
                    "period_days",
                    "analytical_scenario_id",
                    "annualised_dual_fuel_gbp",
                    "dual_fuel_index_s0_100",
                    "series_id",
                    "price_geography",
                ]
            ],
            s4,
        ],
        ignore_index=True,
    )

    coverage_rows = []
    measures = [
        ("dual_fuel_composite", "Fixed-consumption dual fuel", "GBP yr-1", periods["annualised_dual_fuel_gbp"]),
        ("electricity_unit_rate", "Electricity unit rate", "p kWh-1", periods["electricity_unit_rate_p_per_kwh_inc_vat"]),
        ("gas_unit_rate", "Gas unit rate", "p kWh-1", periods["gas_unit_rate_p_per_kwh_inc_vat"]),
        ("electricity_standing_charge", "Electricity standing charge", "p day-1", periods["electricity_standing_p_per_day_inc_vat"]),
        ("gas_standing_charge", "Gas standing charge", "p day-1", periods["gas_standing_p_per_day_inc_vat"]),
    ]
    primary_mask = periods["analytical_scenario_id"].isin(["S0", "S1", "S2", "S3"])
    for measure_id, measure_label, unit, values in measures:
        values = values.astype(float)
        s0_value = float(values.loc[s0_mask].iloc[0])
        s3_value = float(values.loc[s3_mask].iloc[0])
        envelope_low = float(values.loc[primary_mask].min())
        envelope_high = float(values.loc[primary_mask].max())
        within = values.between(envelope_low, envelope_high, inclusive="both")
        full_min, full_max = float(values.min()), float(values.max())
        full_span = full_max - full_min
        overlap = max(0.0, min(full_max, envelope_high) - max(full_min, envelope_low))
        coverage_rows.append(
            {
                "measure_id": measure_id,
                "measure_label": measure_label,
                "unit": unit,
                "s0_value": s0_value,
                "s3_value": s3_value,
                "full_sequence_min": full_min,
                "full_sequence_max": full_max,
                "periods_within_envelope": int(within.sum()),
                "total_periods": len(values),
                "period_share_within_envelope": float(within.mean()),
                "duration_share_within_envelope": float(periods.loc[within, "period_days"].sum() / periods["period_days"].sum()),
                "amplitude_share_covered": float(overlap / full_span) if full_span else 1.0,
            }
        )
    price_coverage = pd.DataFrame(coverage_rows)
    composite_range = price_coverage.set_index("measure_id").loc["dual_fuel_composite"]
    envelope_low = float(periods.loc[primary_mask, "dual_fuel_index_s0_100"].min())
    envelope_high = float(periods.loc[primary_mask, "dual_fuel_index_s0_100"].max())
    periods["within_s0_s3_composite_envelope"] = periods["dual_fuel_index_s0_100"].between(
        envelope_low, envelope_high, inclusive="both"
    )

    oil = data["regional_prices"].loc[
        data["regional_prices"]["scenario_id"].isin(["S0-oil", "S5"]),
        [
            "scenario_id",
            "period_start",
            "period_end",
            "oil_p_per_litre_inc_vat",
            "oil_peak_month",
            "oil_peak_month_p_per_litre_inc_vat",
        ],
    ].drop_duplicates()
    oil_s0 = float(oil.loc[oil["scenario_id"].eq("S0-oil"), "oil_p_per_litre_inc_vat"].iloc[0])
    oil_rows = []
    for row in oil.itertuples(index=False):
        oil_rows.append(
            {
                "scenario_id": row.scenario_id,
                "value_type": "period mean",
                "period_start": row.period_start,
                "period_end": row.period_end,
                "oil_p_per_litre_inc_vat": row.oil_p_per_litre_inc_vat,
                "index_s0_oil_100": 100 * row.oil_p_per_litre_inc_vat / oil_s0,
            }
        )
        if row.scenario_id == "S5":
            oil_rows.append(
                {
                    "scenario_id": "S5",
                    "value_type": "window peak",
                    "period_start": row.oil_peak_month,
                    "period_end": row.oil_peak_month,
                    "oil_p_per_litre_inc_vat": row.oil_peak_month_p_per_litre_inc_vat,
                    "index_s0_oil_100": 100 * row.oil_peak_month_p_per_litre_inc_vat / oil_s0,
                }
            )
    oil_context = pd.DataFrame(oil_rows)
    if not np.isclose(composite_range["period_share_within_envelope"], 18 / 19):
        raise ValueError("unexpected S0--S3 composite-envelope period coverage")
    return {
        "price_periods": periods,
        "price_composite": composite_plot,
        "price_unit_context": unit_context_df,
        "price_standing_context": standing_context_df,
        "price_coverage": price_coverage,
        "oil_context": oil_context,
    }


def draw_main_price_context(ax: mpl.axes.Axes, data: dict[str, pd.DataFrame]) -> list[mpl.text.Annotation]:
    """Draw the contextual cap sequence in the compact main-figure panel."""
    composite = data["price_composite"].copy()
    underlying = composite.loc[
        composite["series_id"].eq("published_underlying_cap")
    ].sort_values("period_start")
    s3_index = float(
        underlying.loc[
            underlying["analytical_scenario_id"].eq("S3"),
            "dual_fuel_index_s0_100",
        ].iloc[0]
    )
    ax.axhspan(
        100,
        s3_index,
        color="#F7E4CF",
        alpha=0.70,
        label="S0\u2013S3 envelope",
        zorder=0,
    )
    ax.plot(
        underlying["period_midpoint"],
        underlying["dual_fuel_index_s0_100"],
        color="#5B5B5B",
        linewidth=1.15,
        marker="o",
        markersize=2.3,
        label="Underlying cap",
        zorder=2,
    )
    scenario_colors = {
        "S0": "#4D4D4D",
        "S1": "#E69F00",
        "S2": "#D55E00",
        "S3": "#8B1A1A",
        "S6a": "#0072B2",
        "S6b": "#009E73",
        "S6c": "#56B4E9",
    }
    label_offsets = {
        "S0": (0, 8),
        "S1": (0, 11),
        "S2": (0, -18),
        "S3": (-14, 10),
        "S6a": (-20, 11),
        "S6b": (-5, -18),
        "S6c": (13, 8),
    }
    annotations: list[mpl.text.Annotation] = []
    for scenario_id, color in scenario_colors.items():
        row = underlying.loc[
            underlying["analytical_scenario_id"].eq(scenario_id)
        ].iloc[0]
        ax.scatter(
            row["period_midpoint"],
            row["dual_fuel_index_s0_100"],
            s=22,
            color=color,
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
        annotations.append(
            ax.annotate(
                scenario_id,
                (row["period_midpoint"], row["dual_fuel_index_s0_100"]),
                xytext=label_offsets[scenario_id],
                textcoords="offset points",
                color=color,
                fontsize=5.9,
                fontweight="bold",
                ha="center",
            )
        )

    s4 = composite.loc[
        composite["series_id"].eq("S4_buffered_common_reference")
    ].iloc[0]
    s3 = underlying.loc[
        underlying["analytical_scenario_id"].eq("S3")
    ].iloc[0]
    ax.plot(
        [s3["period_midpoint"], s4["period_midpoint"]],
        [s3["dual_fuel_index_s0_100"], s4["dual_fuel_index_s0_100"]],
        color="#6A3D9A",
        linestyle=(0, (2, 2)),
        linewidth=0.75,
        zorder=3,
    )
    ax.scatter(
        s4["period_midpoint"],
        s4["dual_fuel_index_s0_100"],
        s=29,
        marker="D",
        facecolor="white",
        edgecolor="#6A3D9A",
        linewidth=0.9,
        zorder=4,
    )
    annotations.append(
        ax.annotate(
            "S4*",
            (s4["period_midpoint"], s4["dual_fuel_index_s0_100"]),
            xytext=(9, -3),
            textcoords="offset points",
            color="#6A3D9A",
            fontsize=5.9,
            fontweight="bold",
        )
    )
    peak = underlying.loc[
        underlying["dual_fuel_index_s0_100"].idxmax()
    ]
    annotations.append(
        ax.annotate(
            "Jan\u2013Mar 2023\nabove S3",
            (peak["period_midpoint"], peak["dual_fuel_index_s0_100"]),
            xytext=(5, -2),
            textcoords="offset points",
            fontsize=5.6,
            va="center",
            color=DARK,
        )
    )
    ax.set_ylabel("Dual-fuel index (S0 = 100)")
    ax.set_title(
        "Price context locates analytical states",
        loc="left",
        fontweight="bold",
    )
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(pd.Timestamp("2021-01-01"), pd.Timestamp("2026-10-15"))
    ax.set_ylim(
        70,
        float(underlying["dual_fuel_index_s0_100"].max()) * 1.13,
    )
    ax.legend(
        frameon=False,
        loc="upper right",
        ncol=1,
        fontsize=5.7,
        handlelength=1.5,
        borderaxespad=0.2,
    )
    clean_axes(ax, "y")
    return annotations


def draw_main_scenario_comparison(ax, data):
    selected = data["revision_scenarios"].query("scope_dimension == 'all_core'").set_index("scenario_id").loc[["S0", "S3", "S4", "S6c"]]
    x = np.arange(4)
    values = selected["share_property_p90_ge_10"].to_numpy(float)
    ax.bar(x, values, width=0.61, color=["#777777", "#D55E00", "#8C6BB1", "#0072B2"], zorder=2)
    annotations = [ax.annotate(f"{v:.1%}", (i, v), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=7, fontweight="bold") for i, v in enumerate(values)]
    ax.set_xticks(x, ["S0\nApr-Sep 21\nreference", "S3\nOct-Dec 22\nunmitigated", "S4\nOct-Dec 22\nbuffered", "S6c\nJul-Sep 26\ncontemporary"])
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share with P90 burden at/above 10%")
    ax.set_title("Full-tariff states on a fixed baseline", loc="left", fontweight="bold")
    clean_axes(ax, "y")
    return annotations


def make_main_figure(
    data: dict[str, pd.DataFrame], figure_dir: Path, source_dir: Path
) -> list[Path]:
    first = data["first"].query("group_dimension == 'all_core'").copy()
    first["first_crossing_stage"] = pd.Categorical(
        first["first_crossing_stage"],
        STAGE_ORDER,
        ordered=True,
    )
    first = first.sort_values("first_crossing_stage")
    scenario = data["scenario"].query(
        "group_dimension == 'baseline_burden_quintile' and "
        "scenario_id in ['S0', 'S1', 'S2', 'S3']"
    ).copy()
    transition = data["transition"].query(
        "scope_dimension == 'all_core'"
    ).copy()
    area_response = data["scenario"].query(
        "scenario_id in ['S0', 'S3'] and "
        "group_dimension in ['all_core', 'lad']"
    )[
        [
            "scenario_id",
            "group_dimension",
            "group_level",
            "property_count",
            "mean_burden_p90",
            "mean_threshold_probability",
            "share_property_p90_ge_10",
        ]
    ].copy()

    data["revision_scenarios"].to_csv(
        source_dir / "fig_02a_full_tariff_scenarios.csv",
        index=False,
    )
    first.to_csv(
        source_dir / "fig_02b_first_crossing_ladder.csv",
        index=False,
    )
    scenario.to_csv(
        source_dir / "fig_02c_quintile_scenario_response.csv",
        index=False,
    )
    data["quintile_definitions"].to_csv(
        source_dir / "fig_02c_quintile_definitions.csv",
        index=False,
    )
    transition.to_csv(
        source_dir / "fig_02d_s0_s3_transition.csv",
        index=False,
    )
    area_response.to_csv(
        source_dir / "table_01_area_s0_s3_response.csv",
        index=False,
    )

    fig = plt.figure(figsize=(7.20, 5.80))
    grid = fig.add_gridspec(
        2,
        2,
        hspace=0.48,
        wspace=0.53,
        height_ratios=[1.0, 1.04],
        width_ratios=[1.0, 1.0],
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    # a: complete tariff states, compared separately rather than cumulatively.
    context_annotations = draw_main_scenario_comparison(ax_a, data)

    # b: incremental first entry and cumulative above-threshold exposure.
    shares = (
        first.set_index("first_crossing_stage")["within_group_share"]
        .reindex(STAGE_ORDER)
        .to_numpy(float)
    )
    entry_shares = shares[:4]
    cumulative_shares = np.cumsum(entry_shares)
    scenario_order = ["S0", "S1", "S2", "S3"]
    x = np.arange(len(scenario_order))
    bars = ax_b.bar(
        x,
        entry_shares,
        width=0.56,
        color="#DDB892",
        edgecolor="#A66336",
        linewidth=0.65,
        label="First at/above 10%",
        zorder=2,
    )
    line, = ax_b.plot(
        x,
        cumulative_shares,
        color="#0072B2",
        marker="o",
        markersize=3.5,
        linewidth=1.35,
        label="Cumulative at/above 10%",
        zorder=4,
    )
    entry_labels: list[mpl.text.Text] = []
    cumulative_labels: list[mpl.text.Annotation] = []
    for index, (bar, value) in enumerate(zip(bars, entry_shares)):
        label = f"{100 * value:.1f}%" if index == 0 else f"+{100 * value:.1f}%"
        entry_labels.append(
            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                label,
                ha="center",
                va="bottom",
                fontsize=6.0,
                color="#6F3B1F",
                fontweight="bold",
            )
        )
    for index in range(1, len(cumulative_shares)):
        cumulative_labels.append(
            ax_b.annotate(
                f"{100 * cumulative_shares[index]:.1f}%",
                (x[index], cumulative_shares[index]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.0,
                color="#005B8F",
                fontweight="bold",
            )
        )
    ax_b.set_xticks(
        x,
        [
            "S0\nApr\u2013Sep 21",
            "S1\nOct 21\u2013Mar 22",
            "S2\nApr\u2013Sep 22",
            "S3\nOct\u2013Dec 22\nunmitigated",
        ],
    )
    ax_b.set_ylim(0, 1.02)
    ax_b.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_b.set_ylabel("Share of core properties")
    ax_b.set_title(
        "Price stress expands above-threshold exposure",
        loc="left",
        fontweight="bold",
    )
    ax_b.legend(
        frameon=False,
        loc="upper left",
        fontsize=5.9,
        handlelength=1.5,
        borderaxespad=0.25,
    )
    clean_axes(ax_b, "y")

    # c: fixed baseline burden groups under the S0--S3 sequence.
    for quintile, color in zip(QUINTILE_ORDER, QUINTILE_COLORS):
        subset = (
            scenario.loc[scenario["group_level"].eq(quintile)]
            .set_index("scenario_id")
            .reindex(scenario_order)
        )
        values = subset["mean_threshold_probability"].to_numpy(float)
        ax_c.plot(
            x,
            values,
            marker="o",
            ms=3.0,
            color=color,
            label=QUINTILE_DISPLAY[quintile],
        )
    ax_c.set_xticks(
        x,
        [
            "S0\nApr\u2013Sep 21",
            "S1\nOct 21\u2013Mar 22",
            "S2\nApr\u2013Sep 22",
            "S3\nOct\u2013Dec 22\nunmitigated",
        ],
    )
    ax_c.set_ylim(0, 0.86)
    ax_c.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_c.set_ylabel("Mean probability of burden above 10%")
    ax_c.set_title(
        "Fixed S0 risk groups respond asymmetrically",
        loc="left",
        fontweight="bold",
    )
    ax_c.legend(
        frameon=False,
        ncol=2,
        loc="upper left",
        columnspacing=0.65,
        handlelength=1.3,
        title="S0 P90-burden group",
        title_fontsize=6.4,
    )
    clean_axes(ax_c, "y")

    # d: S0-to-S3 burden-band transition matrix.
    matrix = (
        transition.pivot(
            index="s0_burden_band",
            columns="s3_burden_band",
            values="origin_band_share",
        )
        .reindex(index=BAND_ORDER, columns=BAND_ORDER)
    )
    counts = (
        transition.pivot(
            index="s0_burden_band",
            columns="s3_burden_band",
            values="property_count",
        )
        .reindex(index=BAND_ORDER, columns=BAND_ORDER)
    )
    heatmap = ax_d.imshow(
        matrix.to_numpy(float),
        cmap="Blues",
        norm=Normalize(0, 1),
        aspect="auto",
    )
    row_counts = counts.sum(axis=1).astype(int)
    ax_d.set_yticks(
        np.arange(4),
        [
            f"{BAND_DISPLAY[band]}\n(n={row_counts.loc[band]:,})"
            for band in BAND_ORDER
        ],
    )
    ax_d.set_xticks(np.arange(4), [BAND_DISPLAY[band] for band in BAND_ORDER])
    ax_d.set_xlabel("S3 P90 burden band")
    ax_d.set_ylabel("S0 P90 burden band", labelpad=2)
    for i in range(4):
        for j in range(4):
            value = matrix.iloc[i, j]
            count = int(counts.iloc[i, j])
            color = "white" if value > 0.55 else DARK
            ax_d.text(
                j,
                i,
                f"{100 * value:.1f}%\n{count:,}",
                ha="center",
                va="center",
                fontsize=5.8,
                color=color,
            )
    ax_d.tick_params(length=0)
    for spine in ax_d.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(
        heatmap,
        ax=ax_d,
        fraction=0.038,
        pad=0.025,
    )
    colorbar.ax.yaxis.set_major_formatter(
        PercentFormatter(1.0, decimals=0)
    )
    colorbar.set_label("Share of S0 band", fontsize=6.5)
    ax_d.set_title(
        "S0-to-S3 burden-band transitions",
        loc="left",
        fontweight="bold",
    )

    fig.subplots_adjust(
        left=0.095,
        right=0.985,
        top=0.955,
        bottom=0.10,
    )
    panel_label(ax_a, "a", x=-0.16, y=1.04)
    panel_label(ax_b, "b", x=-0.16, y=1.04)
    panel_label(ax_c, "c", x=-0.16, y=1.04)
    panel_label(ax_d, "d", x=-0.16, y=1.04)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    positions = [ax.get_position() for ax in (ax_a, ax_b, ax_c, ax_d)]
    if (
        abs(positions[0].x0 - positions[2].x0) > 1e-9
        or abs(positions[1].x0 - positions[3].x0) > 1e-9
        or abs(positions[0].y0 - positions[1].y0) > 1e-9
        or abs(positions[2].y0 - positions[3].y0) > 1e-9
    ):
        raise RuntimeError("main Figure 2 does not retain the required 2-by-2 alignment")
    if any(
        not np.isfinite(ax.get_position().bounds).all()
        for ax in (ax_a, ax_b, ax_c, ax_d)
    ):
        raise RuntimeError("main dynamic figure has invalid panel geometry")
    context_boxes = [
        annotation.get_window_extent(renderer).expanded(1.01, 1.04)
        for annotation in context_annotations[:7]
    ]
    if any(
        context_boxes[i].overlaps(context_boxes[j])
        for i in range(len(context_boxes))
        for j in range(i + 1, len(context_boxes))
    ):
        raise RuntimeError("main Figure 2a scenario labels overlap")
    b_axes_box = ax_b.get_window_extent(renderer)
    a_right_edge = ax_a.get_window_extent(renderer).x1
    b_left_text = [
        ax_b.yaxis.label.get_window_extent(renderer),
        *[
            tick.get_window_extent(renderer)
            for tick in ax_b.get_yticklabels()
            if tick.get_visible()
        ],
    ]
    if min(box.x0 for box in b_left_text) - a_right_edge < 7:
        raise RuntimeError("main Figure 2 top-row annotations encroach across columns")
    if b_axes_box.height <= 0:
        raise RuntimeError("main Figure 2b has invalid axes height")
    return export_figure(
        fig,
        figure_dir,
        "fig_02_dynamic_stress_response",
    )

def make_supplementary_figure(
    data: dict[str, pd.DataFrame], figure_dir: Path, source_dir: Path
) -> list[Path]:
    unit = data["unit"]
    standing = data["standing"]
    official = unit.query(
        "perturbation_id == 'combined_supported_unit_prices' and group_dimension == 'official_fuel_poverty_band'"
    ).copy()
    carrier = unit.query(
        "group_dimension == 'price_carrier' and perturbation_id in ['gas_unit_price_only', 'electricity_unit_price_only']"
    ).copy()
    fixed = standing.query(
        "perturbation_id == 'all_active_regulated_meters' and group_dimension == 'baseline_burden_quintile'"
    ).copy()
    official.to_csv(source_dir / "fig_s05a_official_fp_unit_grid.csv", index=False)
    carrier.to_csv(source_dir / "fig_s05b_carrier_channel_grid.csv", index=False)
    fixed.to_csv(source_dir / "fig_s05c_standing_quintile_grid.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.65))
    ax_a, ax_b, ax_c = axes
    official_order = ["Locally low (<=P25)", "Middle local band", "Locally high (>=P75)"]
    official_colors = ["#0072B2", "#7A7A7A", "#D55E00"]
    for label, color in zip(official_order, official_colors):
        subset = official[official["group_level"].eq(label)].sort_values("unit_price_increase_percent")
        ax_a.plot(subset["unit_price_increase_percent"], subset["mean_threshold_probability"], color=color, label=label)
    ax_a.set_xlim(0, 200)
    ax_a.set_ylim(0, 1.02)
    ax_a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_a.set_xlabel("Combined unit-price increase (%)")
    ax_a.set_ylabel("Mean probability above 10%")
    ax_a.set_title("Current fuel poverty visibility", loc="left", fontweight="bold")
    ax_a.legend(frameon=False, loc="upper left")
    clean_axes(ax_a, "both")
    panel_label(ax_a, "a", x=-0.18)

    carrier_styles = {
        ("mains_gas", "gas_unit_price_only"): ("#D55E00", "-", "Gas carrier: gas price"),
        ("mains_gas", "electricity_unit_price_only"): ("#D55E00", (0, (2, 2)), "Gas carrier: electricity price"),
        ("electricity", "electricity_unit_price_only"): ("#0072B2", "-", "Electric carrier: electricity price"),
        ("electricity", "gas_unit_price_only"): ("#0072B2", (0, (2, 2)), "Electric carrier: gas price"),
    }
    for (group, perturbation), (color, style, label) in carrier_styles.items():
        subset = carrier[(carrier["group_level"].eq(group)) & (carrier["perturbation_id"].eq(perturbation))].sort_values("unit_price_increase_percent")
        ax_b.plot(subset["unit_price_increase_percent"], subset["mean_threshold_probability"], color=color, ls=style, label=label)
    ax_b.set_xlim(0, 200)
    ax_b.set_ylim(0, 1.02)
    ax_b.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_b.set_xlabel("Fuel-specific unit-price increase (%)")
    ax_b.set_title("Carrier-specific transmission", loc="left", fontweight="bold")
    ax_b.legend(frameon=False, loc="upper left", handlelength=2.2)
    clean_axes(ax_b, "both")
    panel_label(ax_b, "b")

    for quintile, color in zip(QUINTILE_ORDER, QUINTILE_COLORS):
        subset = fixed[fixed["group_level"].eq(quintile)].sort_values("annual_increment_per_exposed_meter_gbp")
        ax_c.plot(
            subset["annual_increment_per_exposed_meter_gbp"],
            subset["mean_threshold_probability"],
            color=color,
            marker="o",
            ms=2.4,
            label=QUINTILE_DISPLAY[quintile],
        )
    ax_c.set_xlim(0, 200)
    ax_c.set_ylim(0, 1.02)
    ax_c.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_c.set_xlabel("Annual increment per active meter (GBP)")
    ax_c.set_title("Fixed-charge exposure", loc="left", fontweight="bold")
    ax_c.legend(frameon=False, loc="upper left", ncol=1, title="S0 P90-burden group", title_fontsize=6.4)
    clean_axes(ax_c, "both")
    panel_label(ax_c, "c")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.20, wspace=0.38)
    return export_figure(fig, figure_dir, "fig_s05_marginal_price_channels")


def make_price_context_figure(
    data: dict[str, pd.DataFrame], figure_dir: Path, source_dir: Path
) -> list[Path]:
    periods = data["price_periods"].copy()
    composite = data["price_composite"].copy()
    unit = data["price_unit_context"].copy()
    standing = data["price_standing_context"].copy()
    oil = data["oil_context"].copy()
    coverage = data["price_coverage"].copy()
    composite.to_csv(source_dir / "fig_s06a_dual_fuel_cap_context.csv", index=False)
    unit.to_csv(source_dir / "fig_s06b_unit_rate_context.csv", index=False)
    standing.to_csv(source_dir / "fig_s06c_standing_charge_context.csv", index=False)
    oil.to_csv(source_dir / "fig_s06d_heating_oil_branch.csv", index=False)
    coverage.to_csv(source_dir / "table_s06_price_envelope_coverage.csv", index=False)

    fig = plt.figure(figsize=(7.20, 4.55))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.28, 1.0], hspace=0.48, wspace=0.42)
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])
    ax_d = fig.add_subplot(grid[1, 2])

    underlying = composite.loc[composite["series_id"].eq("published_underlying_cap")].sort_values("period_start")
    s3_index = float(
        underlying.loc[underlying["analytical_scenario_id"].eq("S3"), "dual_fuel_index_s0_100"].iloc[0]
    )
    ax_a.axhspan(100, s3_index, color="#F7E4CF", alpha=0.70, label="S0–S3 envelope", zorder=0)
    ax_a.plot(
        underlying["period_midpoint"],
        underlying["dual_fuel_index_s0_100"],
        color="#5B5B5B",
        linewidth=1.25,
        marker="o",
        markersize=2.8,
        label="Published underlying cap",
        zorder=2,
    )
    scenario_colors = {
        "S0": "#4D4D4D",
        "S1": "#E69F00",
        "S2": "#D55E00",
        "S3": "#8B1A1A",
        "S6a": "#0072B2",
        "S6b": "#009E73",
        "S6c": "#56B4E9",
    }
    label_offsets = {
        "S0": (8, 9),
        "S1": (-2, 11),
        "S2": (-4, -18),
        "S3": (-13, 11),
        "S6a": (-12, 10),
        "S6b": (-15, -18),
        "S6c": (12, 9),
    }
    for scenario_id, color in scenario_colors.items():
        row = underlying.loc[underlying["analytical_scenario_id"].eq(scenario_id)].iloc[0]
        ax_a.scatter(
            row["period_midpoint"], row["dual_fuel_index_s0_100"], s=26, color=color, edgecolor="white", linewidth=0.5, zorder=4
        )
        ax_a.annotate(
            scenario_id,
            (row["period_midpoint"], row["dual_fuel_index_s0_100"]),
            xytext=label_offsets[scenario_id],
            textcoords="offset points",
            color=color,
            fontsize=6.8,
            fontweight="bold",
            ha="center",
        )
    s4 = composite.loc[composite["series_id"].eq("S4_buffered_common_reference")].iloc[0]
    s3 = underlying.loc[underlying["analytical_scenario_id"].eq("S3")].iloc[0]
    ax_a.plot(
        [s3["period_midpoint"], s4["period_midpoint"]],
        [s3["dual_fuel_index_s0_100"], s4["dual_fuel_index_s0_100"]],
        color="#6A3D9A",
        linestyle=(0, (2, 2)),
        linewidth=0.8,
        zorder=3,
    )
    ax_a.scatter(
        s4["period_midpoint"],
        s4["dual_fuel_index_s0_100"],
        s=34,
        marker="D",
        facecolor="white",
        edgecolor="#6A3D9A",
        linewidth=1.0,
        label="_nolegend_",
        zorder=4,
    )
    ax_a.annotate(
        "S4*",
        (s4["period_midpoint"], s4["dual_fuel_index_s0_100"]),
        xytext=(13, -3),
        textcoords="offset points",
        color="#6A3D9A",
        fontsize=6.8,
        fontweight="bold",
    )
    peak = underlying.loc[underlying["dual_fuel_index_s0_100"].idxmax()]
    ax_a.annotate(
        "Only period above S3\nJan–Mar 2023",
        (peak["period_midpoint"], peak["dual_fuel_index_s0_100"]),
        xytext=(9, 2),
        textcoords="offset points",
        fontsize=6.4,
        va="center",
        color=DARK,
    )
    composite_coverage = coverage.set_index("measure_id").loc["dual_fuel_composite"]
    ax_a.text(
        0.53,
        0.52,
        "S0–S3 contextual coverage\n"
        f"{int(composite_coverage['periods_within_envelope'])}/19 periods "
        f"({100 * composite_coverage['period_share_within_envelope']:.1f}%)\n"
        f"{100 * composite_coverage['amplitude_share_covered']:.1f}% of min–max span",
        transform=ax_a.transAxes,
        fontsize=6.6,
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#B8B8B8", "linewidth": 0.6},
    )
    ax_a.set_ylabel("Fixed-consumption index (S0 = 100)")
    ax_a.set_title("Regulated dual-fuel context and selected analytical states", loc="left", fontweight="bold")
    ax_a.xaxis.set_major_locator(mdates.YearLocator())
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_a.set_xlim(pd.Timestamp("2021-01-01"), pd.Timestamp("2026-10-15"))
    ax_a.set_ylim(70, float(underlying["dual_fuel_index_s0_100"].max()) * 1.14)
    ax_a.legend(frameon=False, loc="upper left", ncol=2, columnspacing=1.2, handlelength=2.0)
    clean_axes(ax_a, "y")
    panel_label(ax_a, "a", x=-0.065, y=1.06)

    fuel_styles = {"electricity": ("#0072B2", "Electricity"), "gas": ("#D55E00", "Gas")}
    for fuel, (color, label) in fuel_styles.items():
        subset = unit.loc[unit["fuel"].eq(fuel)].sort_values("period_start")
        ax_b.plot(subset["period_midpoint"], subset["index_s0_100"], color=color, marker="o", ms=2.2, lw=1.0, label=label)
    ax_b.set_ylabel("Unit-rate index (S0 = 100)")
    ax_b.set_title("Unit rates", loc="left", fontweight="bold")
    ax_b.legend(frameon=False, loc="upper right")
    ax_b.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    clean_axes(ax_b, "y")
    panel_label(ax_b, "b", x=-0.20)

    for fuel, (color, label) in fuel_styles.items():
        subset = standing.loc[standing["fuel"].eq(fuel)].sort_values("period_start")
        ax_c.plot(subset["period_midpoint"], subset["index_s0_100"], color=color, marker="o", ms=2.2, lw=1.0, label=label)
    ax_c.set_ylabel("Standing-charge index (S0 = 100)")
    ax_c.set_title("Fixed charges", loc="left", fontweight="bold")
    ax_c.legend(frameon=False, loc="upper left")
    ax_c.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    clean_axes(ax_c, "y")
    panel_label(ax_c, "c", x=-0.20)

    oil_mean = oil.loc[oil["value_type"].eq("period mean")].set_index("scenario_id")
    oil_peak = oil.loc[oil["value_type"].eq("window peak")].iloc[0]
    ax_d.plot(
        [0, 1],
        [oil_mean.loc["S0-oil", "index_s0_oil_100"], oil_mean.loc["S5", "index_s0_oil_100"]],
        color="#777777",
        linewidth=1.0,
        zorder=1,
    )
    ax_d.scatter(
        [0, 1],
        [oil_mean.loc["S0-oil", "index_s0_oil_100"], oil_mean.loc["S5", "index_s0_oil_100"]],
        color=["#4D4D4D", "#D55E00"],
        s=30,
        zorder=2,
    )
    ax_d.vlines(1, oil_mean.loc["S5", "index_s0_oil_100"], oil_peak["index_s0_oil_100"], color="#D55E00", lw=0.8, ls=(0, (2, 2)))
    ax_d.scatter(1, oil_peak["index_s0_oil_100"], marker="^", facecolor="white", edgecolor="#D55E00", s=32, zorder=3)
    ax_d.annotate(
        f"{oil_mean.loc['S0-oil', 'oil_p_per_litre_inc_vat']:.1f} p/l",
        (0, oil_mean.loc["S0-oil", "index_s0_oil_100"]),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=6.2,
    )
    ax_d.annotate(
        f"mean {oil_mean.loc['S5', 'oil_p_per_litre_inc_vat']:.1f} p/l\npeak {oil_peak['oil_p_per_litre_inc_vat']:.1f} p/l",
        (1, oil_peak["index_s0_oil_100"]),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=6.2,
    )
    ax_d.set_xticks([0, 1], ["S0-oil\nApr–Sep 2021", "S5\nMar–Jun 2022"])
    ax_d.set_xlim(-0.35, 1.35)
    ax_d.set_ylim(80, 275)
    ax_d.set_ylabel("Oil-price index (S0-oil = 100)")
    ax_d.set_title("Separate heating-oil branch", loc="left", fontweight="bold")
    clean_axes(ax_d, "y")
    panel_label(ax_d, "d", x=-0.20)

    for ax in (ax_b, ax_c):
        ax.set_xlim(pd.Timestamp("2021-01-01"), pd.Timestamp("2026-10-15"))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.94, bottom=0.13)
    if any(not np.isfinite(ax.get_position().bounds).all() for ax in (ax_a, ax_b, ax_c, ax_d)):
        raise RuntimeError("price-context figure has invalid panel geometry")
    return export_figure(fig, figure_dir, "fig_s06_price_context_and_scenarios")


def write_latex_tables(data: dict[str, pd.DataFrame], table_dir: Path) -> list[Path]:
    table_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    first = data["first"].query("group_dimension == 'all_core'").copy()
    first["first_crossing_stage"] = pd.Categorical(first["first_crossing_stage"], STAGE_ORDER, ordered=True)
    first = first.sort_values("first_crossing_stage")
    first["cumulative"] = first["within_group_share"].cumsum()
    stage_labels = {
        "already_at_S0": "At or above threshold at S0",
        "first_at_S1": "First crossing at S1",
        "first_at_S2": "First crossing at S2",
        "first_at_S3": "First crossing at S3",
        "below_through_S3": "Below threshold through S3",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{First price state at which property P90 burden reaches the 10\% analytical threshold.}",
        r"\label{tab:supp-dynamic-first-crossing}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Class & Properties & Share (\%) & Cumulative reached (\%) \\",
        r"\midrule",
    ]
    for row in first.itertuples(index=False):
        cumulative = 100 * row.cumulative if row.first_crossing_stage != "below_through_S3" else 100 * (1 - row.within_group_share)
        lines.append(
            f"{stage_labels[str(row.first_crossing_stage)]} & {int(row.property_count):,} & {100 * row.within_group_share:.1f} & {cumulative:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} Classes are mutually exclusive and exhaustive over 962,869 core properties. The final cumulative value reports the share reached by S3. Counts use property--income exposure opportunities as the analytical unit.\end{minipage}",
            r"\end{table}",
        ]
    )
    path = table_dir / "dynamic_first_crossing.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs.append(path)

    scenario = data["scenario"].query(
        "group_dimension == 'baseline_burden_quintile' and scenario_id in ['S0', 'S3']"
    )
    index = ["group_level"]
    pivots = {
        metric: scenario.pivot(index=index, columns="scenario_id", values=metric).reindex(QUINTILE_ORDER)
        for metric in ("mean_burden_p90", "mean_threshold_probability", "share_property_p90_ge_10")
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\caption{Response of groups fixed by baseline S0 P90-burden rank.}",
        r"\label{tab:supp-dynamic-quintile-response}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Baseline group & S0 mean P90 & S3 mean P90 & S0 threshold & S3 threshold & S3 P90 $\geq10\%$ \\",
        r" & burden (\%) & burden (\%) & probability (\%) & probability (\%) & share (\%) \\",
        r"\midrule",
    ]
    for quintile in QUINTILE_ORDER:
        display_label = (
            QUINTILE_DISPLAY[quintile]
            .replace("-", "--")
            .replace("%", r"\%")
        )
        lines.append(
            f"{display_label} & "
            f"{100 * pivots['mean_burden_p90'].loc[quintile, 'S0']:.1f} & "
            f"{100 * pivots['mean_burden_p90'].loc[quintile, 'S3']:.1f} & "
            f"{100 * pivots['mean_threshold_probability'].loc[quintile, 'S0']:.1f} & "
            f"{100 * pivots['mean_threshold_probability'].loc[quintile, 'S3']:.1f} & "
            f"{100 * pivots['share_property_p90_ge_10'].loc[quintile, 'S3']:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} Groups are fixed using S0 P90 burden and retained under S3; they are not income quintiles. Approximate cutpoints are 3.93\%, 5.29\%, 6.83\% and 9.57\%. Exact ties at a boundary are ordered by pseudonymous property identifier to preserve near-equal counts. Mean threshold probability integrates the fitted LSOA income distribution; the final column instead classifies each property's P90 burden.\end{minipage}",
            r"\end{table}",
        ]
    )
    path = table_dir / "dynamic_quintile_response.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs.append(path)

    unit = data["unit"].query(
        "perturbation_id == 'combined_supported_unit_prices' and group_dimension == 'all_core' and unit_price_increase_percent in [0, 10, 50, 100, 200]"
    ).sort_values("unit_price_increase_percent")
    standing = data["standing"].query(
        "perturbation_id == 'all_active_regulated_meters' and group_dimension == 'all_core' and annual_increment_per_exposed_meter_gbp in [50, 100, 200]"
    ).sort_values("annual_increment_per_exposed_meter_gbp")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{All-core response to orthogonal unit-price and fixed-charge increments.}",
        r"\label{tab:supp-dynamic-price-grid}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Experiment & Increment & Mean P90 burden & Mean threshold & P90 $\geq10\%$ & Mean AGaR \\",
        r" & & (\%) & probability (\%) & share (\%) & (GBP yr$^{-1}$) \\",
        r"\midrule",
    ]
    for row in unit.itertuples(index=False):
        lines.append(
            f"Combined unit prices & +{row.unit_price_increase_percent:.0f}\\% & {100 * row.mean_burden_p90:.1f} & "
            f"{100 * row.mean_threshold_probability:.1f} & {100 * row.share_property_p90_ge_10:.1f} & {row.mean_agar_p90_gbp:,.0f} \\\\"
        )
    lines.append(r"\midrule")
    for row in standing.itertuples(index=False):
        lines.append(
            f"All active meters & +GBP~{row.annual_increment_per_exposed_meter_gbp:.0f} per meter & {100 * row.mean_burden_p90:.1f} & "
            f"{100 * row.mean_threshold_probability:.1f} & {100 * row.share_property_p90_ge_10:.1f} & {row.mean_agar_p90_gbp:,.0f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} Unit-price rows increase supported gas and electricity unit prices together and hold standing charges fixed. Fixed-charge rows add the stated annual amount to each active regulated meter while holding unit prices fixed. The experiments report deterministic responses under fixed demand and income.\end{minipage}",
            r"\end{table}",
        ]
    )
    path = table_dir / "dynamic_price_grid.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs.append(path)

    pathways = data["pathways"].sort_values("lsoa_count", ascending=False)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Overlapping risk-component profiles among the 182 primary hidden-exposure LSOAs.}",
        r"\label{tab:supp-hidden-pathway-decomposition}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Component combination & LSOAs & Share of primary class (\%) \\",
        r"\midrule",
    ]
    for row in pathways.itertuples(index=False):
        label = str(row.pathway_label).replace(" + ", "; ")
        lines.append(f"{label.capitalize()} & {int(row.lsoa_count)} & {100 * row.share_of_broad_hidden:.1f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path = table_dir / "dynamic_hidden_pathways.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs.append(path)

    population = data["population"].copy()
    class_labels = {
        "all_assessable": "All assessable",
        "high_future_risk": "Locally high FPaR",
        "broad_hidden_exposure": "Primary hidden exposure",
        "strict_hidden_exposure": "P25 visibility sensitivity",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\footnotesize",
        r"\caption{Population context for support-aware LSOA classes.}",
        r"\label{tab:supp-classified-area-population}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Class & LSOAs & Official households & Official fuel-poor households & Core properties \\",
        r"\midrule",
    ]
    for row in population.itertuples(index=False):
        lines.append(
            f"{class_labels[row.class_id]} & {int(row.lsoa_count):,} & "
            f"{int(row.official_households_located_in_classified_lsoas):,} & "
            f"{int(row.official_fuel_poor_households_located_in_classified_lsoas):,} & "
            f"{int(row.core_properties_located_in_classified_lsoas):,} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} Household and property values are location totals for the LSOAs in each class; classification operates at LSOA level.\end{minipage}",
            r"\end{table}",
        ]
    )
    path = table_dir / "dynamic_classified_population.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs.append(path)

    coverage = data["price_coverage"].copy()
    unit_labels = {
        "GBP yr-1": r"GBP yr$^{-1}$",
        "p kWh-1": r"p kWh$^{-1}$",
        "p day-1": r"p day$^{-1}$",
    }

    def format_price_value(row: pd.Series, value: float) -> str:
        return f"{value:,.0f}" if row["measure_id"] == "dual_fuel_composite" else f"{value:.2f}"

    lines = [
        r"\begin{table}[htbp]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Coverage of the S0--S3 price envelope within the 19-period official cap sequence.}",
        r"\label{tab:supp-price-envelope-coverage}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Measure (unit) & S0 & S3 & Full range & Periods inside & Span inside (\%) \\",
        r"\midrule",
    ]
    for _, row in coverage.iterrows():
        unit_label = unit_labels[row["unit"]]
        full_range = f"{format_price_value(row, row['full_sequence_min'])}--{format_price_value(row, row['full_sequence_max'])}"
        lines.append(
            f"{row['measure_label']} ({unit_label}) & {format_price_value(row, row['s0_value'])} & "
            f"{format_price_value(row, row['s3_value'])} & {full_range} & "
            f"{int(row['periods_within_envelope'])}/{int(row['total_periods'])} "
            f"({100 * row['period_share_within_envelope']:.1f}\\%) & "
            f"{100 * row['amplitude_share_covered']:.1f} \\\\"
        )
    composite_duration = float(
        coverage.loc[coverage["measure_id"].eq("dual_fuel_composite"), "duration_share_within_envelope"].iloc[0]
    )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\medskip\begin{{minipage}}{{0.98\linewidth}}\footnotesize\textit{{Notes:}} The sequence comprises GB-average Direct Debit underlying-cap components from April 2021 to September 2026. The fixed-consumption dual-fuel measure combines 3,100~kWh of electricity, 12,000~kWh of gas and 365 days of both standing charges; its duration-weighted period coverage is {100 * composite_duration:.1f}\%. ``Periods inside'' counts values between the minimum and maximum of the selected S0--S3 states, inclusive. ``Span inside'' divides the overlap of that envelope with the full-sequence minimum--maximum interval by the full interval. These descriptive coverage statistics do not calibrate scenario probabilities or the equal S1--S3 analytical weights.\end{{minipage}}",
            r"\end{table}",
        ]
    )
    path = table_dir / "price_context_coverage.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs.append(path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writing-root", type=Path, default=DEFAULT_WRITING_ROOT)
    args = parser.parse_args()
    writing_root = args.writing_root.resolve()
    figure_dir = writing_root / "paper1/figures"
    main_source = figure_dir / "source_data"
    si_source = writing_root / "paper1/supplementary/source_data"
    table_dir = writing_root / "paper1/supplementary/sections/tables"
    main_source.mkdir(parents=True, exist_ok=True)
    si_source.mkdir(parents=True, exist_ok=True)
    dynamic_pointer, dynamic_run = resolve_run(DYNAMIC_ROOT, "dynamic response")
    price_pointer, price_run = resolve_run(PRICE_ROOT, "price spine")
    risk_pointer, risk_run = resolve_run(RISK_ROOT, "income-linked risk")
    revision_pointer, revision_run = resolve_run(REVISION_ROOT, "price-space revision")
    data = load_data(dynamic_run, price_run, risk_run)
    data["revision_scenarios"] = pd.read_csv(revision_run / "analytical/scenario_summary.csv")
    data["quintile_definitions"] = derive_quintile_definitions(data["baseline"])
    data.update(prepare_price_context(data))
    configure_style()
    outputs = make_main_figure(data, figure_dir, main_source)
    outputs.extend(make_supplementary_figure(data, figure_dir, si_source))
    outputs.extend(make_price_context_figure(data, figure_dir, si_source))
    table_outputs = write_latex_tables(data, table_dir)
    source_paths = [
        main_source / "fig_02a_full_tariff_scenarios.csv",
        main_source / "fig_02b_first_crossing_ladder.csv",
        main_source / "fig_02c_quintile_scenario_response.csv",
        main_source / "fig_02c_quintile_definitions.csv",
        main_source / "fig_02d_s0_s3_transition.csv",
        main_source / "table_01_area_s0_s3_response.csv",
        si_source / "fig_s05a_official_fp_unit_grid.csv",
        si_source / "fig_s05b_carrier_channel_grid.csv",
        si_source / "fig_s05c_standing_quintile_grid.csv",
        si_source / "fig_s06a_dual_fuel_cap_context.csv",
        si_source / "fig_s06b_unit_rate_context.csv",
        si_source / "fig_s06c_standing_charge_context.csv",
        si_source / "fig_s06d_heating_oil_branch.csv",
        si_source / "table_s06_price_envelope_coverage.csv",
    ]
    quintile_boundaries = data["quintile_definitions"].iloc[1:]["observed_min_p90_burden"].to_numpy(float)
    composite_coverage = data["price_coverage"].set_index("measure_id").loc["dual_fuel_composite"]
    selected_context_ids = set(data["price_periods"]["analytical_scenario_id"]) - {"context only"}
    checks = [
        ("dynamic_pointer_pass", dynamic_pointer["qa_status"] == "PASS", dynamic_pointer["qa_status"]),
        ("price_pointer_pass", price_pointer["qa_status"] == "PASS", price_pointer["qa_status"]),
        ("risk_pointer_pass", risk_pointer["qa_status"] == "PASS", risk_pointer["qa_status"]),
        ("figure_export_count", len(outputs) == 12, len(outputs)),
        ("source_data_count", len(source_paths) == 14, len(source_paths)),
        ("latex_table_count", len(table_outputs) == 6, len(table_outputs)),
        ("all_outputs_nonempty", all(path.exists() and path.stat().st_size > 0 for path in outputs + source_paths + table_outputs), len(outputs + source_paths + table_outputs)),
        ("first_crossing_partition", int(data["first"].query("group_dimension == 'all_core'")["property_count"].sum()) == 962_869, int(data["first"].query("group_dimension == 'all_core'")["property_count"].sum())),
        ("quintile_partition", int(data["quintile_definitions"]["property_count"].sum()) == 962_869, int(data["quintile_definitions"]["property_count"].sum())),
        ("quintile_cutpoints_reproduced", np.allclose(quintile_boundaries, [0.039293413099372336, 0.05294897752712088, 0.06827320651205615, 0.09566014804497333], rtol=0, atol=1e-14), quintile_boundaries.tolist()),
        ("cap_context_19_periods", len(data["price_periods"]) == 19, len(data["price_periods"])),
        ("context_scenario_markers", selected_context_ids == {"S0", "S1", "S2", "S3", "S6a", "S6b", "S6c"}, sorted(selected_context_ids)),
        ("s0_s3_envelope_period_coverage", int(composite_coverage["periods_within_envelope"]) == 18, int(composite_coverage["periods_within_envelope"])),
        ("s0_s3_envelope_amplitude", np.isclose(float(composite_coverage["amplitude_share_covered"]), 0.765, atol=0.001), float(composite_coverage["amplitude_share_covered"])),
        ("s4_and_oil_branches_present", set(data["oil_context"]["scenario_id"]) == {"S0-oil", "S5"} and data["price_composite"]["analytical_scenario_id"].eq("S4").sum() == 1, sorted(set(data["oil_context"]["scenario_id"]))),
        ("unit_grid_ten_point_spacing", set(np.diff(sorted(data["unit"]["unit_price_increase_percent"].unique()))) == {10.0}, sorted(data["unit"]["unit_price_increase_percent"].unique())[:3]),
        ("rank_persistence_s3", float(data["rank"].query("target_metric == 'S3'")["spearman_rho"].iloc[0]) > 0.95, float(data["rank"].query("target_metric == 'S3'")["spearman_rho"].iloc[0])),
        ("editable_vector_exports", all(path.exists() for path in outputs if path.suffix in {".svg", ".pdf"}), "SVG and PDF"),
    ]
    qa = pd.DataFrame(checks, columns=["check_id", "pass", "observed"])
    qa["status"] = np.where(qa["pass"], "PASS", "FAIL")
    if qa["status"].eq("FAIL").any():
        raise RuntimeError(qa.query("status == 'FAIL'").to_string(index=False))
    qa_path = figure_dir / "dynamic_response_figure_qa.csv"
    qa.to_csv(qa_path, index=False)
    manifest = {
        "publication_role": "Paper 1 full-tariff state comparison, dynamic stress response and supplementary price context",
        "price_space_revision_manifest_sha256": revision_pointer["run_manifest_sha256"],
        "canonical_dynamic_run": dynamic_pointer["run_id"],
        "canonical_dynamic_manifest_sha256": dynamic_pointer["run_manifest_sha256"],
        "canonical_price_run": price_pointer["run_id"],
        "canonical_price_manifest_sha256": price_pointer["run_manifest_sha256"],
        "canonical_risk_run": risk_pointer["run_id"],
        "canonical_risk_manifest_sha256": risk_pointer["run_manifest_sha256"],
        "figure_contract": "panel a compares complete S0/S3/S4/S6c tariffs on the fixed baseline; panels b-d retain the S0-S3 reference stress path",
        "price_context_contract": "the selected S0--S3 stress sequence is located within the full published cap-period context without interpreting cap-period frequency as scenario probability",
        "outputs": {path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size} for path in outputs},
        "source_data": {path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size} for path in source_paths},
        "latex_tables": {path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size} for path in table_outputs},
        "qa": {"pass": int(qa["pass"].sum()), "fail": int((~qa["pass"]).sum())},
        "interpretation_limits": [
            "property counts are property--income exposure opportunities, not observed households",
            "S0--S4 and price grids are deterministic diagnostics, not forecasts",
            "S3 is an unmitigated underlying-cap counterfactual",
            "the contextual line reports published underlying cap components rather than the complete household-facing paid-tariff path",
            "S0--S3 envelope coverage does not calibrate the equal analytical scenario weights",
            "the S4 marker is a six-LAD common-reference index normalised to its matching S0 and is displayed only to locate the buffered structure",
            "Q1--Q5 are fixed baseline P90-burden groups rather than income quintiles",
            "structural price headroom is not observed adaptive capacity",
            "unit-price and fixed-charge perturbations are orthogonal and must not be combined implicitly",
        ],
    }
    (figure_dir / "dynamic_response_figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(outputs)} dynamic-response and price-context figure exports")
    print(f"Figure QA: {int(qa['pass'].sum())} PASS / 0 FAIL")


if __name__ == "__main__":
    main()
