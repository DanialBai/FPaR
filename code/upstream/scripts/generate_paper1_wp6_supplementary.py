"""Generate the canonical Paper 1 Supplementary Information data package.

The script resolves every accepted six-area canonical pointer, verifies its run
manifest, derives compact publication tables and supplementary figures, and
writes privacy-safe Source Data plus a QA/provenance manifest to the writing
repository. It never reads a legacy Westminster-only result tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WRITING_ROOT = ANALYSIS_ROOT.parent / "Household Fuel Price Risk Paper"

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

LAYER_CONTRACT = {
    "epc": {
        "root": "epc_data_foundation_v1",
        "manifest": "manifest/run_manifest.json",
        "expected_run": "20260717_03",
        "label": "EPC foundation",
        "independent_qa": "25 P / 1 W / 0 F",
    },
    "income": {
        "root": "six_area_income_context_v2",
        "manifest": "manifest/run_manifest.json",
        "expected_run": "20260904_02",
        "label": "Income and official context",
        "independent_qa": "23 P / 0 W / 0 F",
    },
    "price": {
        "root": "six_area_price_spine_v1",
        "manifest": "qa/run_manifest.json",
        "expected_run": "20260729_05",
        "label": "Regional price spine",
        "independent_qa": "13 P / 0 W / 0 F",
    },
    "cost": {
        "root": "six_area_required_cost_scenarios_v1",
        "manifest": "qa/run_manifest.json",
        "expected_run": "20260803_02",
        "label": "Required cost and repricing",
        "independent_qa": "13 P / 0 W / 0 F",
    },
    "risk": {
        "root": "six_area_income_linked_risk_v2",
        "manifest": "qa/run_manifest.json",
        "expected_run": "20260904_01",
        "label": "Income-linked burden and risk",
        "independent_qa": "14 P / 0 W / 0 F",
    },
    "hidden": {
        "root": "six_area_hidden_fuel_price_exposure_v2",
        "manifest": "qa/run_manifest.json",
        "expected_run": "20260904_01",
        "label": "Hidden exposure and mechanisms",
        "independent_qa": "19 P / 0 W / 0 F",
    },
}

SENSITIVITY_LABELS = {
    "msoa_lower": "Lower MSOA income anchor",
    "msoa_upper": "Upper MSOA income anchor",
    "dominant_method": "Dominant-method assignment",
    "prepayment": "Prepayment price path",
    "standard_credit": "Standard Credit price path",
    "equal_lad_pool": "Equal-LAD income pooling",
    "common_reference": "Common-reference price geography",
    "strict_uprn": "Strict-UPRN sample",
    "valid10": "Valid-ten-year EPC sample",
    "valid10_strict_uprn": "Valid-ten-year and strict-UPRN",
    "exclude_score_100": "Exclude score-100 properties",
    "support_p80": "Minimum core support 80%",
    "support_p90": "Minimum core support 90%",
    "fp_not_high_p70": "Not-high fuel poverty at P70",
    "fp_not_high_p80": "Not-high fuel poverty at P80",
    "fp_strict_low_p20": "Official-visibility threshold P20",
    "fp_strict_low_p30": "Official-visibility threshold P30",
    "risk_p70": "High-risk threshold at P70",
    "risk_p80": "High-risk threshold at P80",
}

PROFILE_SPECS = [
    ("core_mean_property_baseline_burden_P90", "Baseline P90 burden", "pct"),
    (
        "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
        "Burden uplift-at-risk",
        "pct",
    ),
    ("income_log_q90_q10_ratio", "Income P90/P10 ratio (log)", "raw"),
    ("income_dist_msoa_mean_q10", "Income q10", "gbp"),
    ("income_q10_share_of_mean", "Income q10 / mean", "pct"),
    (
        "mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
        "Newly crossing probability",
        "pct",
    ),
    ("tenure_proxy__social_rented", "Social-rented share", "pct"),
    ("tenure_proxy__private_rented", "Private-rented share", "pct"),
    ("mean_unit_gas_burden_contribution", "Gas unit-price contribution", "pct"),
    (
        "mean_standing_total_burden_contribution",
        "Standing-charge contribution",
        "pct",
    ),
    ("price_carrier__electricity", "Electricity-carrier share", "pct"),
    ("epc_band__E_G", "EPC E-G share", "pct"),
    ("stock__total_floor_area__mean", "Mean floor area", "area"),
    (
        "stock__energy_consumption_current__mean",
        "Mean modelled energy intensity",
        "energy",
    ),
]


@dataclass(frozen=True)
class Layer:
    name: str
    label: str
    root: Path
    pointer_path: Path
    run_dir: Path
    manifest_path: Path
    pointer: dict
    manifest: dict
    manifest_sha256: str
    independent_qa: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_layers() -> dict[str, Layer]:
    layers: dict[str, Layer] = {}
    for name, spec in LAYER_CONTRACT.items():
        root = ANALYSIS_ROOT / "outputs" / spec["root"]
        pointer_path = root / "canonical_run.json"
        if not pointer_path.exists():
            raise FileNotFoundError(f"Missing canonical pointer: {pointer_path}")
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if pointer.get("run_id") != spec["expected_run"]:
            raise RuntimeError(
                f"Unexpected {name} canonical run: {pointer.get('run_id')}"
            )
        if pointer.get("qa_status") not in (None, "PASS"):
            raise RuntimeError(f"Canonical pointer is not PASS: {pointer_path}")
        run_dir = root / pointer["relative_path"]
        manifest_path = run_dir / spec["manifest"]
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing run manifest: {manifest_path}")
        manifest_hash = sha256(manifest_path)
        expected_hash = pointer.get("run_manifest_sha256")
        if expected_hash and expected_hash != manifest_hash:
            raise RuntimeError(f"Manifest hash mismatch for {name}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        layers[name] = Layer(
            name=name,
            label=spec["label"],
            root=root,
            pointer_path=pointer_path,
            run_dir=run_dir,
            manifest_path=manifest_path,
            pointer=pointer,
            manifest=manifest,
            manifest_sha256=manifest_hash,
            independent_qa=spec["independent_qa"],
        )
    return layers


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_inputs(layers: dict[str, Layer]) -> tuple[dict[str, pd.DataFrame], dict[str, Path]]:
    paths = {
        "cost_eligibility": require(
            layers["cost"].run_dir / "analytical" / "lad_eligibility_summary.csv"
        ),
        "method_versions": require(
            layers["cost"].run_dir / "analytical" / "method_version_summary.csv"
        ),
        "income_fit": require(
            layers["income"].run_dir / "audit" / "fit_tail_stability_summary.csv"
        ),
        "income_geography": require(
            layers["income"].run_dir / "audit" / "geography_conversion_summary.csv"
        ),
        "income_calibration": require(
            layers["income"].run_dir / "audit" / "msoa_common_mean_calibration.csv"
        ),
        "risk_eligibility": require(
            layers["risk"].run_dir
            / "analytical"
            / "lad_risk_eligibility_summary.csv"
        ),
        "lsoa_risk": require(
            layers["risk"].run_dir / "analytical" / "lsoa_core_risk_handoff.csv"
        ),
        "lsoa_oil": require(
            layers["risk"].run_dir / "analytical" / "lsoa_oil_risk_handoff.csv"
        ),
        "scenario": require(
            Path(__file__).resolve().parents[1] / "outputs/six_area_price_space_revision_v1/run_20260907_01/analytical/scenario_mechanism_summary.csv"
        ),
        "hidden_lad": require(
            layers["hidden"].run_dir
            / "analytical"
            / "lad_hidden_exposure_summary.csv"
        ),
        "hidden_lsoa": require(
            layers["hidden"].run_dir
            / "analytical"
            / "lsoa_hidden_exposure_core.csv"
        ),
        "mechanism_lsoa": require(
            layers["hidden"].run_dir
            / "analytical"
            / "lsoa_mechanism_profile.csv"
        ),
        "association": require(
            layers["hidden"].run_dir
            / "analytical"
            / "mechanism_association_results.csv"
        ),
        "sensitivity": require(
            layers["hidden"].run_dir
            / "analytical"
            / "classification_sensitivity_summary.csv"
        ),
        "spatial": require(
            layers["hidden"].run_dir
            / "analytical"
            / "spatial_autocorrelation_summary.csv"
        ),
        "archetype": require(
            layers["hidden"].run_dir
            / "analytical"
            / "archetype_hidden_exposure_summary.csv"
        ),
    }
    return {name: pd.read_csv(path) for name, path in paths.items()}, paths


def weighted_mean(frame: pd.DataFrame, value: str, weight: str) -> float:
    usable = frame[[value, weight]].dropna()
    usable = usable[usable[weight] > 0]
    if usable.empty:
        return float("nan")
    return float(np.average(usable[value], weights=usable[weight]))


def build_lad_risk(lsoa: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "core_mean_property_baseline_burden_P90",
        "mean_property_FPaR_P90_core_eligible",
        "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
        "mean_property_threshold_crossing_risk_gt_10_core_eligible",
        "mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
        "mean_property_AGaR_P90_core_eligible",
    ]
    rows = []
    for lad in LAD_ORDER:
        part = lsoa[lsoa["ladnm"] == lad]
        row = {
            "ladnm": lad,
            "core_property_count": int(part["core_metric_property_count"].sum()),
        }
        for metric in metrics:
            row[metric] = weighted_mean(part, metric, "core_metric_property_count")
        rows.append(row)
    total = {
        "ladnm": "All six areas",
        "core_property_count": int(lsoa["core_metric_property_count"].sum()),
    }
    for metric in metrics:
        total[metric] = weighted_mean(lsoa, metric, "core_metric_property_count")
    rows.append(total)
    return pd.DataFrame(rows)


def build_lad_oil(lsoa: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "mean_property_oil_baseline_burden_P90",
        "mean_property_oil_S5_burden_P90",
        "mean_property_oil_S5_BurdenUpliftAtRisk_P90",
        "mean_property_oil_S5_new_threshold_crossing_prob_gt_10",
        "mean_property_oil_S5_AGaR_P90",
    ]
    rows = []
    for lad in LAD_ORDER:
        part = lsoa[lsoa["ladnm"] == lad]
        row = {
            "ladnm": lad,
            "oil_property_count": int(part["oil_risk_eligible_count"].sum()),
        }
        for metric in metrics:
            row[metric] = weighted_mean(part, metric, "oil_risk_eligible_count")
        rows.append(row)
    total = {
        "ladnm": "All six areas",
        "oil_property_count": int(lsoa["oil_risk_eligible_count"].sum()),
    }
    for metric in metrics:
        total[metric] = weighted_mean(lsoa, metric, "oil_risk_eligible_count")
    rows.append(total)
    return pd.DataFrame(rows)


def build_pooled_scenario(frame: pd.DataFrame) -> pd.DataFrame:
    scenario_rows = frame[frame["summary_type"] == "scenario_level"].copy()
    metrics = [
        "mean_scenario_burden_at_mean_income",
        "mean_scenario_threshold_prob_gt_10",
        "mean_scenario_AGaR_P90",
        "mean_unit_electricity_burden_contribution",
        "mean_unit_gas_burden_contribution",
        "mean_standing_total_burden_contribution",
    ]
    rows = []
    order = ["S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c"]
    for scenario_id in order:
        part = scenario_rows[scenario_rows["scenario_id"] == scenario_id]
        row = {
            "scenario_id": scenario_id,
            "scenario_role": str(part["scenario_role"].iloc[0]),
            "property_count": int(part["property_count"].sum()),
        }
        for metric in metrics:
            row[metric] = weighted_mean(part, metric, "property_count")
        rows.append(row)
    buffering = frame[frame["summary_type"] == "S3_minus_S4"].copy()
    buffer_row = {
        "scenario_id": "S3-S4",
        "scenario_role": "historical tariff-price buffering comparison",
        "property_count": int(buffering["property_count"].sum()),
        "mean_scenario_burden_at_mean_income": weighted_mean(
            buffering, "mean_S3_minus_S4_burden_at_mean_income", "property_count"
        ),
        "mean_scenario_threshold_prob_gt_10": weighted_mean(
            buffering, "mean_S3_minus_S4_threshold_probability", "property_count"
        ),
        "mean_scenario_AGaR_P90": weighted_mean(
            buffering, "mean_S3_minus_S4_AGaR_P90", "property_count"
        ),
        "mean_unit_electricity_burden_contribution": np.nan,
        "mean_unit_gas_burden_contribution": np.nan,
        "mean_standing_total_burden_contribution": np.nan,
    }
    rows.append(buffer_row)
    return pd.DataFrame(rows)


def build_hidden_summary(hidden_lad: pd.DataFrame, hidden_lsoa: pd.DataFrame) -> pd.DataFrame:
    high = (
        hidden_lsoa.groupby("ladnm", as_index=False)["high_future_risk"]
        .sum()
        .rename(columns={"high_future_risk": "high_future_risk_lsoa_count"})
    )
    out = hidden_lad.merge(high, on="ladnm", how="left", validate="one_to_one")
    out["assessable_lsoa_count"] = (
        out["high_support_lsoa_count"] + out["bounded_support_lsoa_count"]
    )
    out["broad_share_of_assessable"] = (
        out["broad_hidden_exposure_lsoa_count"] / out["assessable_lsoa_count"]
    )
    out["strict_share_of_assessable"] = (
        out["strict_hidden_exposure_lsoa_count"] / out["assessable_lsoa_count"]
    )
    out["ladnm"] = pd.Categorical(out["ladnm"], LAD_ORDER, ordered=True)
    out = out.sort_values("ladnm").reset_index(drop=True)
    total = {
        "ladcd": "",
        "ladnm": "All six areas",
        "lsoa_count": int(out["lsoa_count"].sum()),
        "high_support_lsoa_count": int(out["high_support_lsoa_count"].sum()),
        "bounded_support_lsoa_count": int(out["bounded_support_lsoa_count"].sum()),
        "not_assessable_lsoa_count": int(out["not_assessable_lsoa_count"].sum()),
        "assessable_lsoa_count": int(out["assessable_lsoa_count"].sum()),
        "high_future_risk_lsoa_count": int(out["high_future_risk_lsoa_count"].sum()),
        "broad_hidden_exposure_lsoa_count": int(
            out["broad_hidden_exposure_lsoa_count"].sum()
        ),
        "strict_hidden_exposure_lsoa_count": int(
            out["strict_hidden_exposure_lsoa_count"].sum()
        ),
    }
    total["broad_share_of_assessable"] = (
        total["broad_hidden_exposure_lsoa_count"] / total["assessable_lsoa_count"]
    )
    total["strict_share_of_assessable"] = (
        total["strict_hidden_exposure_lsoa_count"] / total["assessable_lsoa_count"]
    )
    return pd.concat([out.astype({"ladnm": "object"}), pd.DataFrame([total])], ignore_index=True)


def build_profiles(association: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    complete = association[
        association["model_role"].eq("unadjusted_class_comparator_profile")
    ].copy()
    complete_cols = [
        "profile_scope",
        "profile_level",
        "profile_ladcd",
        "profile_ladnm",
        "profile_variable",
        "profile_block_id",
        "member_count",
        "comparator_count",
        "member_mean",
        "member_q25",
        "member_median",
        "member_q75",
        "member_iqr",
        "comparator_mean",
        "comparator_q25",
        "comparator_median",
        "comparator_q75",
        "comparator_iqr",
        "standardised_mean_difference",
        "ci_low",
        "ci_high",
        "bootstrap_successful_draws",
        "bootstrap_failed_draws",
        "model_status",
    ]
    complete = complete[complete_cols].copy()
    selected = complete[
        complete["profile_scope"].eq("broad_not_high_official_fp")
        & complete["profile_level"].eq("equal_lad")
        & complete["profile_variable"].isin([item[0] for item in PROFILE_SPECS])
    ].copy()
    selected["profile_variable"] = pd.Categorical(
        selected["profile_variable"], [item[0] for item in PROFILE_SPECS], ordered=True
    )
    selected = selected.sort_values("profile_variable").reset_index(drop=True)
    return complete, selected


def build_blocks(association: pd.DataFrame) -> pd.DataFrame:
    blocks = association[
        association["model_role"].eq("order_invariant_cv_r2_contribution")
    ][
        [
            "term",
            "coefficient",
            "control_cv_r2",
            "full_cv_r2",
            "full_minus_control_cv_r2",
            "ordering_count",
            "model_status",
        ]
    ].copy()
    blocks = blocks.rename(
        columns={"term": "block_id", "coefficient": "cv_r2_contribution"}
    )
    increment = float(blocks["full_minus_control_cv_r2"].iloc[0])
    blocks["share_of_increment"] = blocks["cv_r2_contribution"] / increment
    order = [
        "income_tail",
        "tenure_limited_control_proxy",
        "housing_need_fabric",
        "fuel_price_transmission",
    ]
    blocks["block_id"] = pd.Categorical(blocks["block_id"], order, ordered=True)
    return blocks.sort_values("block_id").reset_index(drop=True)


def build_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[frame["comparison_status"].eq("class_comparison_available")].copy()
    out["display_label"] = out["sensitivity_id"].map(SENSITIVITY_LABELS)
    if out["display_label"].isna().any():
        missing = out.loc[out["display_label"].isna(), "sensitivity_id"].tolist()
        raise RuntimeError(f"Missing sensitivity display labels: {missing}")
    return out.reset_index(drop=True)


def build_lsoa_source(lsoa_risk: pd.DataFrame, hidden: pd.DataFrame) -> pd.DataFrame:
    risk_cols = [
        "lsoa21cd",
        "core_mean_property_baseline_burden_P90",
        "mean_property_BurdenUpliftAtRisk_P90_core_eligible",
        "mean_property_threshold_crossing_risk_gt_10_core_eligible",
        "mean_property_new_threshold_crossing_prob_gt_10_core_eligible",
        "mean_property_AGaR_P90_core_eligible",
        "P90_across_property_FPaR_P90_core_eligible",
        "oil_eligible_share_of_coverage",
        "not_estimable_share_of_coverage",
    ]
    hidden_cols = [
        "lsoa21cd",
        "msoa21cd",
        "ladcd",
        "ladnm",
        "official_fuel_poverty_rate_2024",
        "official_fuel_poverty_households_2024",
        "official_fuel_poor_households_2024",
        "coverage_property_count",
        "core_risk_eligible_count",
        "core_eligible_share_of_coverage",
        "hidden_exposure_assessability_status",
        "mean_property_FPaR_P90_core_eligible",
        "robust_risk_scale",
        "robust_official_visibility_scale",
        "robust_visibility_misalignment",
        "risk_P75_threshold",
        "official_FP_P25_threshold",
        "official_FP_P75_threshold",
        "high_future_risk",
        "not_high_official_fuel_poverty",
        "low_official_fuel_poverty",
        "hidden_fuel_price_exposure_broad",
        "hidden_fuel_price_exposure_strict",
        "threshold_stability_status",
        "high_baseline_component",
        "high_shock_uplift_component",
        "high_new_crossing_component",
    ]
    return hidden[hidden_cols].merge(
        lsoa_risk[risk_cols], on="lsoa21cd", how="left", validate="one_to_one"
    )


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.2,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.6,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#222222",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "lines.linewidth": 1.0,
        }
    )


def clean_axes(ax: mpl.axes.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#DDDDDD", linewidth=0.45)
        ax.set_axisbelow(True)


def panel_label(ax: mpl.axes.Axes, label: str, x: float = -0.12) -> None:
    ax.text(
        x,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def export_figure(fig: mpl.figure.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in (".svg", ".pdf", ".png", ".tiff"):
        target = output_dir / f"{stem}{suffix}"
        fig.savefig(target, dpi=300, bbox_inches="tight", pad_inches=0.04)
        outputs.append(target)
    plt.close(fig)
    return outputs


def figure_s1(
    risk_eligibility: pd.DataFrame,
    hidden_lad: pd.DataFrame,
    method_versions: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    eligibility = risk_eligibility.set_index("ladnm").reindex(LAD_ORDER)
    support = hidden_lad.set_index("ladnm").reindex(LAD_ORDER)
    methods = method_versions.pivot(
        index="ladnm", columns="inferred_method_class", values="property_share_within_lad"
    ).reindex(LAD_ORDER).fillna(0)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.15), sharey=True)
    y = np.arange(len(LAD_ORDER))
    labels = [LAD_SHORT[item] for item in LAD_ORDER]

    eligibility_parts = [
        ("core_risk_eligible_count", "Core gas/electricity", "#0072B2"),
        ("oil_risk_eligible_count", "Oil branch", "#009E73"),
        ("partial_diagnostic_available_count", "Partial diagnostic", "#E69F00"),
        (
            "unsupported_or_unpriced_not_estimable_count",
            "Unsupported/unpriced",
            "#B3B3B3",
        ),
    ]
    left = np.zeros(len(eligibility))
    denom = eligibility["coverage_property_count"].to_numpy()
    for column, label, color in eligibility_parts:
        values = eligibility[column].to_numpy() / denom
        axes[0].barh(y, values, left=left, color=color, height=0.68, label=label)
        left += values
    axes[0].set_title("Property eligibility", loc="left", fontweight="bold")
    axes[0].set_xlabel("Share of coverage properties")
    axes[0].set_xlim(0, 1)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False)
    clean_axes(axes[0], "x")
    panel_label(axes[0], "a", -0.24)

    support_parts = [
        ("high_support_lsoa_count", "High support", "#0072B2"),
        ("bounded_support_lsoa_count", "Bounded support", "#E69F00"),
        ("not_assessable_lsoa_count", "Not assessable", "#B3B3B3"),
    ]
    left = np.zeros(len(support))
    denom = support["lsoa_count"].to_numpy()
    for column, label, color in support_parts:
        values = support[column].to_numpy() / denom
        axes[1].barh(y, values, left=left, color=color, height=0.68, label=label)
        left += values
    axes[1].set_title("LSOA support status", loc="left", fontweight="bold")
    axes[1].set_xlabel("Share of LSOAs")
    axes[1].set_xlim(0, 1)
    axes[1].xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=False)
    clean_axes(axes[1], "x")
    panel_label(axes[1], "b", -0.18)

    method_order = [
        "rdsap_2012_inferred",
        "sap_2012_inferred",
        "rdsap_10_inferred",
        "sap_10_inferred",
    ]
    method_labels = {
        "rdsap_2012_inferred": "RdSAP 2012",
        "sap_2012_inferred": "SAP 2012",
        "rdsap_10_inferred": "RdSAP 10",
        "sap_10_inferred": "SAP 10.2",
    }
    method_colors = ["#56B4E9", "#0072B2", "#F0E442", "#D55E00"]
    left = np.zeros(len(methods))
    for column, color in zip(method_order, method_colors):
        values = methods[column].to_numpy() if column in methods else np.zeros(len(methods))
        axes[2].barh(
            y,
            values,
            left=left,
            color=color,
            height=0.68,
            label=method_labels[column],
        )
        left += values
    axes[2].set_title("Inferred SAP method", loc="left", fontweight="bold")
    axes[2].set_xlabel("Share of coverage properties")
    axes[2].set_xlim(0, 1)
    axes[2].xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False)
    clean_axes(axes[2], "x")
    panel_label(axes[2], "c", -0.18)

    fig.subplots_adjust(left=0.12, right=0.99, top=0.92, bottom=0.27, wspace=0.24)
    return export_figure(fig, output_dir, "fig_s01_eligibility_support_method")


def figure_s2(scenario: pd.DataFrame, output_dir: Path) -> list[Path]:
    data = scenario[
        scenario["summary_type"].eq("scenario_level")
        & scenario["scenario_id"].isin(["S0", "S1", "S2", "S3", "S4"])
    ].copy()
    order = ["S0", "S1", "S2", "S3", "S4"]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
    specs = [
        ("mean_scenario_burden_at_mean_income", "Mean burden at mean income", "%", 100),
        ("mean_scenario_threshold_prob_gt_10", "Probability burden exceeds 10%", "%", 100),
        ("mean_scenario_AGaR_P90", "Mean property AGaR P90", "GBP/year", 1),
    ]
    for ax, (column, title, unit, scale) in zip(axes, specs):
        for lad in LAD_ORDER:
            part = data[data["ladcd"].eq(
                {
                    "Bristol, City of": "E06000023",
                    "Manchester": "E08000003",
                    "Liverpool": "E08000012",
                    "Birmingham": "E08000025",
                    "Solihull": "E08000029",
                    "Westminster": "E09000033",
                }[lad]
            )].set_index("scenario_id").reindex(order)
            ax.plot(
                x,
                part[column].to_numpy() * scale,
                marker="o",
                markersize=3.0,
                color=LAD_COLORS[lad],
                label=LAD_SHORT[lad],
            )
        ax.set_xticks(x, order)
        ax.set_xlabel("Price scenario")
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left", fontweight="bold")
        clean_axes(ax, "y")
    panel_label(axes[0], "a", -0.20)
    panel_label(axes[1], "b", -0.20)
    panel_label(axes[2], "c", -0.20)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.25, wspace=0.34)
    return export_figure(fig, output_dir, "fig_s02_scenario_response")


def figure_s3(sensitivity: pd.DataFrame, output_dir: Path) -> list[Path]:
    data = sensitivity.copy().sort_values(
        ["broad_jaccard", "strict_jaccard"], ascending=[True, True]
    )
    y = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.5), sharey=True)

    axes[0].hlines(y, data["broad_jaccard"], data["strict_jaccard"], color="#C7C7C7", lw=0.8)
    axes[0].scatter(data["broad_jaccard"], y, color="#E69F00", s=22, label="Primary class")
    axes[0].scatter(
        data["strict_jaccard"],
        y,
        facecolors="none",
        edgecolors="#A50026",
        linewidths=0.9,
        s=27,
        label="P25 visibility",
    )
    axes[0].set_yticks(y, data["display_label"])
    axes[0].set_xlim(0, 1.03)
    axes[0].set_xlabel("Jaccard overlap with primary class")
    axes[0].set_title("Membership overlap", loc="left", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=False, ncol=2)
    clean_axes(axes[0], "x")
    panel_label(axes[0], "a", -0.48)

    broad_delta = data["broad_class_comparison_count"] - data["broad_class_reference_count"]
    strict_delta = data["strict_class_comparison_count"] - data["strict_class_reference_count"]
    axes[1].axvline(0, color="#777777", linewidth=0.8)
    axes[1].scatter(broad_delta, y, color="#E69F00", s=22, label="Primary class")
    axes[1].scatter(
        strict_delta,
        y,
        facecolors="none",
        edgecolors="#A50026",
        linewidths=0.9,
        s=27,
        label="P25 visibility",
    )
    axes[1].set_xlabel("Change in classified LSOAs")
    axes[1].set_title("Class-size change", loc="left", fontweight="bold")
    clean_axes(axes[1], "x")
    panel_label(axes[1], "b", -0.16)

    fig.subplots_adjust(left=0.36, right=0.99, top=0.94, bottom=0.10, wspace=0.24)
    return export_figure(fig, output_dir, "fig_s03_classification_sensitivity")


def tex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def fmt_int(value: object) -> str:
    return f"{int(round(float(value))):,}"


def fmt_pct(value: object, digits: int = 1) -> str:
    if pd.isna(value):
        return "--"
    return f"{100 * float(value):.{digits}f}"


def fmt_raw(value: object, digits: int = 3) -> str:
    if pd.isna(value):
        return "--"
    return f"{float(value):.{digits}f}"


def fmt_gbp(value: object) -> str:
    if pd.isna(value):
        return "--"
    return f"{float(value):,.0f}"


def write_tex(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def table_income_fit(frame: pd.DataFrame, path: Path) -> None:
    work = frame.set_index("ladnm").reindex([*LAD_ORDER, "Six-area total"]).reset_index()
    rows = []
    for _, row in work.iterrows():
        rows.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                tex_escape(LAD_SHORT.get(row["ladnm"], row["ladnm"])),
                fmt_int(row["source_lsoa11_count"]),
                fmt_raw(row["median_p10_p90_mape_pct"]),
                fmt_raw(row["p95_p10_p90_mape_pct"]),
                fmt_raw(row["median_p10_ape_pct"]),
                fmt_raw(row["median_p90_ape_pct"]),
                fmt_int(row["variance_constraint_binding_count"]),
            )
        )
    write_tex(
        path,
        [
            r"\begin{table}[!htbp]",
            r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
            r"\caption{Minimum-quantile-distance fit diagnostics for the 2018 administrative income quantiles.}",
            r"\label{tab:supp-income-mqd-fit}",
            r"\begin{tabular}{@{}lrrrrrr@{}}",
            r"\toprule",
            r"Area & Source LSOAs & Median MAPE & P95 MAPE & Median P10 APE & Median P90 APE & $a=2.01$ \\",
            r" & ($n$) & (\%) & (\%) & (\%) & (\%) & ($n$) \\",
            r"\midrule",
            *rows[:-1],
            r"\midrule",
            rows[-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.97\linewidth}\footnotesize\textit{Notes:} MAPE is the mean absolute percentage error across P10--P90 for each source LSOA; P95 is the 95th percentile across LSOAs. APE is absolute percentage error at the indicated quantile. The final column counts fits at the declared finite-variance boundary. No fit reached an arbitrary numerical parameter bound.\end{minipage}",
            r"\end{table}",
        ],
    )


def table_income_geography(frame: pd.DataFrame, path: Path) -> None:
    work = frame.set_index("ladnm").reindex([*LAD_ORDER, "Six-area total"]).reset_index()
    rows = []
    for _, row in work.iterrows():
        rows.append(
            "{} & {} & {} & {} & {} & {} \\\\".format(
                tex_escape(LAD_SHORT.get(row["ladnm"], row["ladnm"])),
                fmt_int(row["target_lsoa21_count"]),
                fmt_int(row["direct_unchanged_count"]),
                fmt_int(row["split_child_count"]),
                fmt_int(row["merged_target_count"]),
                fmt_int(row["source_lsoa11_count"]),
            )
        )
    write_tex(
        path,
        [
            r"\begin{table}[!htbp]",
            r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
            r"\caption{Conversion of fitted 2011 LSOA income distributions to the 2021 study geography.}",
            r"\label{tab:supp-income-geography}",
            r"\begin{tabular}{@{}lrrrrr@{}}",
            r"\toprule",
            r"Area & 2021 LSOAs & Unchanged & Split children & Merged targets & Source 2011 LSOAs \\",
            r"\midrule",
            *rows[:-1],
            r"\midrule",
            rows[-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.97\linewidth}\footnotesize\textit{Notes:} The official ONS exact-fit lookup governs conversion. Split children inherit their parent's fitted distribution. Each merged target retains an exact household-and-coverage-weighted mixture of its source distributions. No irregular relationship occurs in the six-area sample.\end{minipage}",
            r"\end{table}",
        ],
    )


def table_eligibility(frame: pd.DataFrame, path: Path) -> None:
    rows = []
    work = frame.set_index("ladnm").reindex(LAD_ORDER).reset_index()
    total = {
        "ladnm": "All six areas",
        "coverage_property_count": work["coverage_property_count"].sum(),
        "core_risk_eligible_count": work["core_risk_eligible_count"].sum(),
        "oil_risk_eligible_count": work["oil_risk_eligible_count"].sum(),
        "partial_diagnostic_available_count": work[
            "partial_diagnostic_available_count"
        ].sum(),
        "unsupported_or_unpriced_not_estimable_count": work[
            "unsupported_or_unpriced_not_estimable_count"
        ].sum(),
    }
    work = pd.concat([work, pd.DataFrame([total])], ignore_index=True)
    for _, row in work.iterrows():
        coverage = float(row["coverage_property_count"])
        rows.append(
            "{} & {} & {} & {} & {} & {} & {:.1f} & {:.1f} \\\\".format(
                tex_escape(LAD_SHORT.get(row["ladnm"], row["ladnm"])),
                fmt_int(row["coverage_property_count"]),
                fmt_int(row["core_risk_eligible_count"]),
                fmt_int(row["oil_risk_eligible_count"]),
                fmt_int(row["partial_diagnostic_available_count"]),
                fmt_int(row["unsupported_or_unpriced_not_estimable_count"]),
                100 * float(row["core_risk_eligible_count"]) / coverage,
                100
                * (
                    float(row["partial_diagnostic_available_count"])
                    + float(row["unsupported_or_unpriced_not_estimable_count"])
                )
                / coverage,
            )
        )
    write_tex(
        path,
        [
            r"\begin{table}[!htbp]",
            r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\caption{Coverage-to-risk eligibility by local-authority area.}",
            r"\label{tab:supp-lad-eligibility}",
            r"\begin{tabular}{@{}lrrrrrrr@{}}",
            r"\toprule",
            r"Area & Coverage & \begin{tabular}[c]{@{}c@{}}Core gas/\\electricity\end{tabular} & Oil & \begin{tabular}[c]{@{}c@{}}Partial\\diagnostic\end{tabular} & \begin{tabular}[c]{@{}c@{}}Unsupported/\\unpriced\end{tabular} & \begin{tabular}[c]{@{}c@{}}Core\\(\%)\end{tabular} & \begin{tabular}[c]{@{}c@{}}Outside core\\(\%)\end{tabular} \\",
            r"\midrule",
            *rows[:-1],
            r"\midrule",
            rows[-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} The categories are mutually exclusive. Partial diagnostics retain supported services for analysis separate from primary FPaR classification. Unsupported or unpriced records retain their eligibility status. Outside-core share combines partial-diagnostic and unsupported/unpriced records and excludes the separate oil branch.\end{minipage}",
            r"\end{table}",
        ],
    )


def table_risk(frame: pd.DataFrame, path: Path) -> None:
    rows_a = []
    rows_b = []
    for _, row in frame.iterrows():
        rows_a.append(
            "{} & {} & {} & {} & {} \\\\".format(
                tex_escape(LAD_SHORT.get(row["ladnm"], row["ladnm"])),
                fmt_int(row["core_property_count"]),
                fmt_pct(row["core_mean_property_baseline_burden_P90"]),
                fmt_pct(row["mean_property_FPaR_P90_core_eligible"]),
                fmt_pct(row["mean_property_BurdenUpliftAtRisk_P90_core_eligible"]),
            )
        )
        rows_b.append(
            "{} & {} & {} & {} \\\\".format(
                tex_escape(LAD_SHORT.get(row["ladnm"], row["ladnm"])),
                fmt_pct(row["mean_property_threshold_crossing_risk_gt_10_core_eligible"]),
                fmt_pct(row["mean_property_new_threshold_crossing_prob_gt_10_core_eligible"]),
                fmt_gbp(row["mean_property_AGaR_P90_core_eligible"]),
            )
        )
    write_tex(
        path,
        [
            r"\begin{table}[!htbp]",
            r"\centering\small\setlength{\tabcolsep}{5pt}",
            r"\caption{Primary risk metrics by local-authority area.}",
            r"\label{tab:supp-lad-risk}",
            r"\textit{a, Burden tail and uplift.}\par\smallskip",
            r"\begin{tabular}{@{}lrrrr@{}}",
            r"\toprule",
            r"Area & Core properties & \begin{tabular}[c]{@{}c@{}}Baseline P90\\burden (\%)\end{tabular} & FPaR P90 (\%) & BUaR P90 (pp) \\",
            r"\midrule",
            *rows_a[:-1],
            r"\midrule",
            rows_a[-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textit{b, Threshold entry and monetary severity.}\par\smallskip",
            r"\begin{tabular}{@{}lrrr@{}}",
            r"\toprule",
            r"Area & Threshold risk (\%) & Newly crossing (\%) & AGaR P90 (GBP yr$^{-1}$) \\",
            r"\midrule",
            *rows_b[:-1],
            r"\midrule",
            rows_b[-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} Primary specification: MSOA-mean income anchor, actual-region Direct Debit prices and equal-weight S1--S3 stress set. Values are property-weighted means; AGaR property quantiles are averaged. BUaR denotes the directly evaluated burden uplift-at-risk quantile.\end{minipage}",
            r"\end{table}",
        ],
    )


def table_scenario(frame: pd.DataFrame, path: Path) -> None:
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            "{} & {} & {} & {} & {} & {} \\\\".format(
                tex_escape(row["scenario_id"]),
                tex_escape(row["scenario_role"]),
                fmt_int(row["property_count"]),
                fmt_pct(row["mean_scenario_burden_at_mean_income"]),
                fmt_pct(row["mean_scenario_threshold_prob_gt_10"]),
                fmt_gbp(row["mean_scenario_AGaR_P90"]),
            )
        )
    write_tex(
        path,
        [
            r"\begin{table}[!htbp]",
            r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
            r"\caption{Property-weighted scenario response across the six-area core sample.}",
            r"\label{tab:supp-scenario-response}",
            r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.08\linewidth}>{\raggedright\arraybackslash}p{0.24\linewidth}>{\raggedleft\arraybackslash}p{0.12\linewidth}>{\raggedleft\arraybackslash}p{0.12\linewidth}>{\raggedleft\arraybackslash}p{0.12\linewidth}>{\raggedleft\arraybackslash}p{0.13\linewidth}@{}}",
            r"\toprule",
            r"Scenario & Role & Properties & Mean burden at mean income (\%) & Threshold probability (\%) & Mean AGaR P90 (GBP yr$^{-1}$) \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} S3 is an unmitigated underlying-cap counterfactual. The S3--S4 row quantifies the pooled difference under the historical tariff-price-buffering structure. S6a--S6c are contemporary sensitivities analysed separately from the primary mixture.\end{minipage}",
            r"\end{table}",
        ],
    )


def table_oil(frame: pd.DataFrame, path: Path) -> None:
    rows_a = []
    rows_b = []
    for _, row in frame.iterrows():
        rows_a.append(
            "{} & {} & {} & {} & {} \\\\".format(
                tex_escape(LAD_SHORT.get(row["ladnm"], row["ladnm"])),
                fmt_int(row["oil_property_count"]),
                fmt_pct(row["mean_property_oil_baseline_burden_P90"]),
                fmt_pct(row["mean_property_oil_S5_burden_P90"]),
                fmt_pct(row["mean_property_oil_S5_BurdenUpliftAtRisk_P90"]),
            )
        )
        rows_b.append(
            "{} & {} & {} \\\\".format(
                tex_escape(LAD_SHORT.get(row["ladnm"], row["ladnm"])),
                fmt_pct(row["mean_property_oil_S5_new_threshold_crossing_prob_gt_10"]),
                fmt_gbp(row["mean_property_oil_S5_AGaR_P90"]),
            )
        )
    write_tex(
        path,
        [
            r"\begin{table}[!htbp]",
            r"\centering\small\setlength{\tabcolsep}{5pt}",
            r"\caption{Separate S0-oil/S5 heating-oil branch.}",
            r"\label{tab:supp-oil-branch}",
            r"\textit{a, Burden tail and uplift.}\par\smallskip",
            r"\begin{tabular}{@{}lrrrr@{}}",
            r"\toprule",
            r"Area & Oil properties & \begin{tabular}[c]{@{}c@{}}Baseline burden\\P90 (\%)\end{tabular} & \begin{tabular}[c]{@{}c@{}}S5 burden\\P90 (\%)\end{tabular} & S5 BUaR P90 (pp) \\",
            r"\midrule",
            *rows_a[:-1],
            r"\midrule",
            rows_a[-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textit{b, Threshold entry and monetary severity.}\par\smallskip",
            r"\begin{tabular}{@{}lrr@{}}",
            r"\toprule",
            r"Area & Newly crossing (\%) & S5 AGaR P90 (GBP yr$^{-1}$) \\",
            r"\midrule",
            *rows_b[:-1],
            r"\midrule",
            rows_b[-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} The branch contains 723 properties and is strongly concentrated in Solihull. It is analysed separately from the gas/electricity S1--S3 mixture. Small-area support is insufficient for a hidden-exposure classification.\end{minipage}",
            r"\end{table}",
        ],
    )


def table_hidden(frame: pd.DataFrame, path: Path) -> None:
    rows_a = []
    rows_b = []
    for _, row in frame.iterrows():
        rows_a.append(
            "{} & {} & {} & {} & {} \\\\".format(
                tex_escape(LAD_SHORT.get(row["ladnm"], row["ladnm"])),
                fmt_int(row["lsoa_count"]),
                fmt_int(row["high_support_lsoa_count"]),
                fmt_int(row["bounded_support_lsoa_count"]),
                fmt_int(row["not_assessable_lsoa_count"]),
            )
        )
        rows_b.append(
            "{} & {} & {} & {} & {} \\\\".format(
                tex_escape(LAD_SHORT.get(row["ladnm"], row["ladnm"])),
                fmt_int(row["high_future_risk_lsoa_count"]),
                fmt_int(row["broad_hidden_exposure_lsoa_count"]),
                fmt_pct(row["broad_share_of_assessable"]),
                fmt_int(row["strict_hidden_exposure_lsoa_count"]),
            )
        )
    write_tex(
        path,
        [
            r"\begin{table}[!htbp]",
            r"\centering\small\setlength{\tabcolsep}{5pt}",
            r"\caption{LSOA support and hidden-exposure classifications by local-authority area.}",
            r"\label{tab:supp-hidden-counts}",
            r"\textit{a, Analytical support.}\par\smallskip",
            r"\begin{tabular}{@{}lrrrr@{}}",
            r"\toprule",
            r"Area & LSOAs & High support & Bounded & Not assessable \\",
            r"\midrule",
            *rows_a[:-1],
            r"\midrule",
            rows_a[-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textit{b, Classifications among assessable LSOAs.}\par\smallskip",
            r"\begin{tabular}{@{}lrrrr@{}}",
            r"\toprule",
            r"Area & High risk & Primary hidden & Primary / assessable (\%) & P25 sensitivity \\",
            r"\midrule",
            *rows_b[:-1],
            r"\midrule",
            rows_b[-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} The primary hidden-exposure class uses high FPaR (P75 or above) and official fuel poverty below P75 within each LAD. The P25 column applies a narrower official-visibility restriction as a sensitivity. Percentages describe LSOAs and use all assessable LSOAs as the denominator. Non-assessable LSOAs retain missing class values.\end{minipage}",
            r"\end{table}",
        ],
    )


def format_profile_value(value: object, kind: str) -> str:
    if kind == "pct":
        return fmt_pct(value)
    if kind == "gbp":
        return fmt_gbp(value)
    if kind == "area":
        return f"{float(value):.1f}"
    if kind == "energy":
        return f"{float(value):.1f}"
    return fmt_raw(value)


def table_profiles(frame: pd.DataFrame, path: Path) -> None:
    lookup = {item[0]: (item[1], item[2]) for item in PROFILE_SPECS}
    rows = []
    for _, row in frame.iterrows():
        label, kind = lookup[str(row["profile_variable"])]
        rows.append(
            "{} & {} & {} & {} & [{}, {}] \\\\".format(
                tex_escape(label),
                format_profile_value(row["member_median"], kind),
                format_profile_value(row["comparator_median"], kind),
                fmt_raw(row["standardised_mean_difference"]),
                fmt_raw(row["ci_low"]),
                fmt_raw(row["ci_high"]),
            )
        )
    write_tex(
        path,
        [
            r"\begin{table}[!htbp]",
            r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\caption{Selected equal-LAD primary hidden-exposure class-comparator profiles.}",
            r"\label{tab:supp-mechanism-profiles}",
            r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.31\linewidth}>{\raggedleft\arraybackslash}p{0.13\linewidth}>{\raggedleft\arraybackslash}p{0.13\linewidth}>{\raggedleft\arraybackslash}p{0.17\linewidth}>{\raggedleft\arraybackslash}p{0.20\linewidth}@{}}",
            r"\toprule",
            r"Variable & Hidden-class median & Comparator median & Standardised mean difference & 95\% MSOA-cluster interval \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} The primary class contains 182 LSOAs; the comparator contains 1,131 non-high-risk LSOAs in the same below-P75 official fuel poverty visibility band. Standardisation uses the median and IQR across classifiable LSOAs; intervals use 1,000 whole-MSOA bootstrap draws stratified by LAD. Percentage-like medians are printed as percent. Associations are interpreted descriptively.\end{minipage}",
            r"\end{table}",
        ],
    )


def table_blocks(frame: pd.DataFrame, path: Path) -> None:
    labels = {
        "income_tail": "Income tail",
        "tenure_limited_control_proxy": "Tenure / limited-control proxy",
        "housing_need_fabric": "Housing need and fabric",
        "fuel_price_transmission": "Fuel-price transmission",
    }
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            "{} & {} & {} \\\\".format(
                tex_escape(labels[str(row["block_id"])]),
                fmt_raw(row["cv_r2_contribution"]),
                fmt_pct(row["share_of_increment"]),
            )
        )
    control_r2 = float(frame["control_cv_r2"].iloc[0])
    full_r2 = float(frame["full_cv_r2"].iloc[0])
    increment_r2 = float(frame["full_minus_control_cv_r2"].iloc[0])
    ordering_count = int(frame["ordering_count"].iloc[0])
    write_tex(
        path,
        [
            r"\begin{table}[htbp]",
            r"\centering\footnotesize",
            r"\caption{Order-invariant four-block cross-validated association decomposition.}",
            r"\label{tab:supp-block-decomposition}",
            r"\begin{tabular}{lrr}",
            r"\toprule",
            r"Block & Mean out-of-sample $R^2$ increment & Share of full increment (\%) \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            rf"\medskip\begin{{minipage}}{{0.90\linewidth}}\footnotesize\textit{{Notes:}} Controls-only five-fold CV $R^2={control_r2:.3f}$; full-model CV $R^2={full_r2:.3f}$; increment $={increment_r2:.3f}$. Contributions average sequential increments across all {ordering_count} block orderings with MSOAs kept intact. They describe associative explanatory structure, not causal shares.\end{{minipage}}",
            r"\end{table}",
        ],
    )


def table_spatial(frame: pd.DataFrame, path: Path) -> None:
    work = frame.set_index("ladnm").reindex(LAD_ORDER).reset_index()
    rows = []
    for _, row in work.iterrows():
        rows.append(
            "{} & {} & {} & {} & {} & {} \\\\".format(
                tex_escape(LAD_SHORT[row["ladnm"]]),
                fmt_int(row["assessable_lsoa_count"]),
                fmt_int(row["undirected_neighbour_link_count"]),
                fmt_raw(row["moran_i"]),
                fmt_raw(row["permutation_p_two_sided"], 4),
                fmt_raw(row["permutation_p_bh_six_lads"], 4),
            )
        )
    write_tex(
        path,
        [
            r"\begin{table}[htbp]",
            r"\centering\footnotesize",
            r"\caption{Within-area spatial autocorrelation of continuous robust visibility misalignment.}",
            r"\label{tab:supp-spatial-autocorrelation}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Area & Assessable LSOAs & Queen links & Moran's $I$ & Permutation $p$ & BH-adjusted $p$ \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.90\linewidth}\footnotesize\textit{Notes:} Queen contiguity uses the approved ONS 2021 LSOA geometry. Each test uses 999 permutations; two-sided values are adjusted across six LADs using Benjamini--Hochberg.\end{minipage}",
            r"\end{table}",
        ],
    )


def table_sensitivity(frame: pd.DataFrame, path: Path) -> None:
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            "{} & {} & {} & {} & {} & {} \\\\".format(
                tex_escape(str(row["sensitivity_family"]).replace("_", " ")),
                tex_escape(row["display_label"]),
                fmt_int(row["broad_class_comparison_count"]),
                fmt_raw(row["broad_jaccard"]),
                fmt_int(row["strict_class_comparison_count"]),
                fmt_raw(row["strict_jaccard"]),
            )
        )
    write_tex(
        path,
        [
            r"\begingroup",
            r"\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.14\linewidth}>{\raggedright\arraybackslash}p{0.30\linewidth}>{\raggedleft\arraybackslash}p{0.10\linewidth}>{\raggedleft\arraybackslash}p{0.10\linewidth}>{\raggedleft\arraybackslash}p{0.10\linewidth}>{\raggedleft\arraybackslash}p{0.10\linewidth}@{}}",
            r"\caption{Prespecified one-factor classification sensitivities.}\label{tab:supp-classification-sensitivity}\\",
            r"\toprule",
            r"Family & Comparison & Primary count & Primary Jaccard & P25 count & P25 Jaccard \\",
            r"\midrule",
            r"\endfirsthead",
            r"\caption[]{Prespecified one-factor classification sensitivities (continued).}\\",
            r"\toprule",
            r"Family & Comparison & Primary count & Primary Jaccard & P25 count & P25 Jaccard \\",
            r"\midrule",
            r"\endhead",
            *rows,
            r"\bottomrule",
            r"\multicolumn{6}{p{0.94\linewidth}}{\footnotesize\textit{Notes:} The primary class contains 182 LSOAs. The 43-LSOA P25 official-visibility restriction is a narrower sensitivity, not a second main class. Jaccard measures shared identities as well as class size. MSOA aggregation and scenario-specific S3--S4, S5 and S6 diagnostics use different comparison units and are reported in Source Data.}\\",
            r"\end{longtable}",
            r"\endgroup",
        ],
    )


def production_qa_text(layer: Layer) -> str:
    manifest = layer.manifest
    if "qa_counts" in manifest:
        counts = manifest["qa_counts"]
        if "production_PASS" in counts:
            return (
                f"{counts['production_PASS']} P / "
                f"{counts.get('production_WARN', 0)} W / "
                f"{counts.get('production_FAIL', 0)} F"
            )
        return (
            f"{counts.get('PASS', 0)} P / {counts.get('WARN', 0)} W / "
            f"{counts.get('FAIL', 0)} F"
        )
    return (
        f"{manifest['qa_pass_count']} P / {manifest['qa_warn_count']} W / "
        f"{manifest['qa_fail_count']} F"
    )


def build_qa_ledger(layers: dict[str, Layer]) -> pd.DataFrame:
    rows = []
    for name in ("epc", "income", "price", "cost", "risk", "hidden"):
        layer = layers[name]
        rows.append(
            {
                "layer": layer.label,
                "run_id": layer.pointer["run_id"],
                "manifest_sha256": layer.manifest_sha256,
                "published_qa": production_qa_text(layer),
                "independent_final_qa": layer.independent_qa,
            }
        )
    return pd.DataFrame(rows)


def table_qa(frame: pd.DataFrame, path: Path) -> None:
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            "{} & {} & \texttt{{{}}} & {} & {} \\\\".format(
                tex_escape(row["layer"]),
                tex_escape(row["run_id"]),
                row["manifest_sha256"][:12],
                tex_escape(row["published_qa"]),
                tex_escape(row["independent_final_qa"]),
            )
        )
    write_tex(
        path,
        [
            r"\begin{landscape}",
            r"\begin{table}[p]",
            r"\centering\scriptsize\setlength{\tabcolsep}{4pt}",
            r"\caption{Canonical run and quality-assurance ledger.}",
            r"\label{tab:supp-qa-ledger}",
            r"\begin{tabular}{p{0.27\linewidth}llll}",
            r"\toprule",
            r"Layer & Run ID & Manifest SHA-256 prefix & Published QA & Independent/final-state QA \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} P, W and F denote PASS, WARN and FAIL. Full SHA-256 values and input/output hashes are retained in the accompanying machine-readable manifest. Warnings remain disclosed diagnostics and never override a failed hard gate.\end{minipage}",
            r"\end{table}",
            r"\end{landscape}",
        ],
    )


def write_source_data(
    source_dir: Path,
    data: dict[str, pd.DataFrame],
    derived: dict[str, pd.DataFrame],
) -> list[Path]:
    source_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "table_income_mqd_fit_diagnostics.csv": data["income_fit"],
        "table_income_geography_conversion.csv": data["income_geography"],
        "table_income_msoa_mean_calibration.csv": data["income_calibration"],
        "table_lad_eligibility.csv": data["risk_eligibility"],
        "figure_s01_method_version_composition.csv": data["method_versions"],
        "table_lad_central_risk.csv": derived["lad_risk"],
        "table_pooled_scenario_response.csv": derived["pooled_scenario"],
        "figure_s02_lad_scenario_response.csv": data["scenario"],
        "table_lad_oil_branch.csv": derived["lad_oil"],
        "table_lad_hidden_exposure.csv": derived["hidden_summary"],
        "table_selected_equal_lad_mechanism_profiles.csv": derived[
            "selected_profiles"
        ],
        "full_class_comparator_mechanism_profiles.csv": derived["complete_profiles"],
        "table_four_block_cv_decomposition.csv": derived["blocks"],
        "table_spatial_autocorrelation.csv": data["spatial"],
        "figure_s03_classification_sensitivity.csv": derived["sensitivity"],
        "canonical_lsoa_diagnostics.csv": derived["lsoa_source"],
        "canonical_archetype_risk_summary.csv": data["archetype"],
        "canonical_run_qa_ledger.csv": derived["qa_ledger"],
    }
    outputs = []
    for name, frame in payloads.items():
        target = source_dir / name
        frame.to_csv(target, index=False, float_format="%.12g")
        outputs.append(target)
    return outputs


def write_tables(table_dir: Path, data: dict[str, pd.DataFrame], derived: dict[str, pd.DataFrame]) -> list[Path]:
    table_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        table_dir / "income_mqd_fit_qa.tex",
        table_dir / "income_geography_conversion.tex",
        table_dir / "canonical_lad_eligibility.tex",
        table_dir / "canonical_lad_risk.tex",
        table_dir / "canonical_scenario_response.tex",
        table_dir / "canonical_oil_branch.tex",
        table_dir / "canonical_hidden_counts.tex",
        table_dir / "canonical_mechanism_profiles.tex",
        table_dir / "canonical_block_decomposition.tex",
        table_dir / "canonical_spatial_autocorrelation.tex",
        table_dir / "canonical_classification_sensitivity.tex",
        table_dir / "canonical_qa_ledger.tex",
    ]
    table_income_fit(data["income_fit"], outputs[0])
    table_income_geography(data["income_geography"], outputs[1])
    table_eligibility(data["risk_eligibility"], outputs[2])
    table_risk(derived["lad_risk"], outputs[3])
    table_scenario(derived["pooled_scenario"], outputs[4])
    table_oil(derived["lad_oil"], outputs[5])
    table_hidden(derived["hidden_summary"], outputs[6])
    table_profiles(derived["selected_profiles"], outputs[7])
    table_blocks(derived["blocks"], outputs[8])
    table_spatial(data["spatial"], outputs[9])
    table_sensitivity(derived["sensitivity"], outputs[10])
    table_qa(derived["qa_ledger"], outputs[11])
    return outputs


def validate(
    layers: dict[str, Layer],
    data: dict[str, pd.DataFrame],
    derived: dict[str, pd.DataFrame],
    figure_outputs: list[Path],
    source_outputs: list[Path],
    table_outputs: list[Path],
) -> pd.DataFrame:
    risk_total = derived["lad_risk"].iloc[-1]
    hidden_total = derived["hidden_summary"].iloc[-1]
    eligibility = data["risk_eligibility"]
    partitions_ok = bool(
        (
            eligibility["core_risk_eligible_count"]
            + eligibility["oil_risk_eligible_count"]
            + eligibility["partial_diagnostic_available_count"]
            + eligibility["unsupported_or_unpriced_not_estimable_count"]
            + eligibility["baseline_or_income_ineligible_count"]
            == eligibility["coverage_property_count"]
        ).all()
    )
    blocks = derived["blocks"]
    block_sum = float(blocks["cv_r2_contribution"].sum())
    block_target = float(blocks["full_minus_control_cv_r2"].iloc[0])
    lsoa_source = derived["lsoa_source"]
    forbidden_tokens = ("property_id", "postcode", "uprn", "address", "longitude", "latitude")
    privacy_ok = all(
        not any(token in column.lower() for token in forbidden_tokens)
        for column in lsoa_source.columns
    )
    income_fit_total = data["income_fit"].loc[
        data["income_fit"]["ladcd"].eq("ALL_SIX")
    ].iloc[0]
    income_geography_total = data["income_geography"].loc[
        data["income_geography"]["ladcd"].eq("ALL_SIX")
    ].iloc[0]
    checks = [
        ("canonical_layer_count", len(layers) == 6, len(layers)),
        (
            "canonical_runs_match_contract",
            all(
                layer.pointer["run_id"] == LAYER_CONTRACT[name]["expected_run"]
                for name, layer in layers.items()
            ),
            "six expected run IDs",
        ),
        ("eligibility_partition", partitions_ok, "all six LAD rows"),
        (
            "coverage_property_count",
            int(eligibility["coverage_property_count"].sum()) == 1_033_255,
            int(eligibility["coverage_property_count"].sum()),
        ),
        (
            "core_property_count",
            int(eligibility["core_risk_eligible_count"].sum()) == 962_869,
            int(eligibility["core_risk_eligible_count"].sum()),
        ),
        (
            "oil_property_count",
            int(eligibility["oil_risk_eligible_count"].sum()) == 723,
            int(eligibility["oil_risk_eligible_count"].sum()),
        ),
        ("lsoa_source_rows", len(lsoa_source) == 1_781, len(lsoa_source)),
        (
            "income_source_lsoa_fits",
            int(income_fit_total["usable_fit_count"]) == 1_744,
            int(income_fit_total["usable_fit_count"]),
        ),
        (
            "income_variance_boundary_count",
            int(income_fit_total["variance_constraint_binding_count"]) == 61,
            int(income_fit_total["variance_constraint_binding_count"]),
        ),
        (
            "income_target_lsoa_geography",
            int(income_geography_total["target_lsoa21_count"]) == 1_781,
            int(income_geography_total["target_lsoa21_count"]),
        ),
        (
            "income_msoa_mean_reconciliation",
            len(data["income_calibration"]) == 362
            and float(data["income_calibration"]["reconciliation_abs_error_gbp"].max()) <= 1e-8,
            float(data["income_calibration"]["reconciliation_abs_error_gbp"].max()),
        ),
        (
            "assessable_lsoa_count",
            int(hidden_total["assessable_lsoa_count"]) == 1_754,
            int(hidden_total["assessable_lsoa_count"]),
        ),
        (
            "broad_hidden_count",
            int(hidden_total["broad_hidden_exposure_lsoa_count"]) == 182,
            int(hidden_total["broad_hidden_exposure_lsoa_count"]),
        ),
        (
            "strict_hidden_count",
            int(hidden_total["strict_hidden_exposure_lsoa_count"]) == 43,
            int(hidden_total["strict_hidden_exposure_lsoa_count"]),
        ),
        (
            "global_fpar",
            abs(float(risk_total["mean_property_FPaR_P90_core_eligible"]) - 0.201484) < 1e-6,
            float(risk_total["mean_property_FPaR_P90_core_eligible"]),
        ),
        (
            "global_new_crossing",
            abs(
                float(
                    risk_total[
                        "mean_property_new_threshold_crossing_prob_gt_10_core_eligible"
                    ]
                )
                - 0.210445
            )
            < 1e-6,
            float(
                risk_total[
                    "mean_property_new_threshold_crossing_prob_gt_10_core_eligible"
                ]
            ),
        ),
        (
            "block_contributions_reconcile",
            abs(block_sum - block_target) < 1e-12,
            block_sum,
        ),
        (
            "all_sensitivity_rows_pass",
            bool(data["sensitivity"]["qa_status"].eq("PASS").all()),
            int(data["sensitivity"]["qa_status"].eq("PASS").sum()),
        ),
        ("privacy_safe_lsoa_source_columns", privacy_ok, len(lsoa_source.columns)),
        ("figure_export_count", len(figure_outputs) == 12, len(figure_outputs)),
        ("source_data_file_count", len(source_outputs) == 18, len(source_outputs)),
        ("generated_table_count", len(table_outputs) == 12, len(table_outputs)),
        (
            "all_generated_outputs_nonempty",
            all(path.exists() and path.stat().st_size > 0 for path in figure_outputs + source_outputs + table_outputs),
            len(figure_outputs + source_outputs + table_outputs),
        ),
    ]
    qa = pd.DataFrame(checks, columns=["check_id", "pass", "observed"])
    qa["status"] = np.where(qa["pass"], "PASS", "FAIL")
    if not qa["pass"].all():
        raise RuntimeError("Supplementary QA failed:\n" + qa.loc[~qa["pass"]].to_string(index=False))
    return qa


def write_manifest(
    path: Path,
    layers: dict[str, Layer],
    input_paths: dict[str, Path],
    outputs: list[Path],
    qa: pd.DataFrame,
    writing_root: Path,
) -> None:
    manifest = {
        "publication_role": "Paper 1 canonical six-area Supplementary Information",
        "generator": "scripts/generate_paper1_wp6_supplementary.py",
        "claim_contract": "materials/phase-summaries/2026-08-04_wp6_supplementary_contract.md",
        "canonical_layers": {
            name: {
                "run_id": layer.pointer["run_id"],
                "pointer_sha256": sha256(layer.pointer_path),
                "manifest_sha256": layer.manifest_sha256,
            }
            for name, layer in layers.items()
        },
        "inputs": {
            name: {
                "path": path.relative_to(ANALYSIS_ROOT).as_posix(),
                "sha256": sha256(path),
            }
            for name, path in input_paths.items()
        },
        "outputs": {
            str(output.relative_to(writing_root)): {
                "sha256": sha256(output),
                "bytes": output.stat().st_size,
            }
            for output in outputs
        },
        "figure_contracts": {
            "Figure S1": {
                "conclusion": "All coverage records remain visible while core support limitations are concentrated, especially in Westminster.",
                "panels": "property eligibility; LSOA support; inferred SAP-method composition",
                "archetype": "quantitative grid",
            },
            "Figure S2": {
                "conclusion": "The common price ladder produces sharply different burden and affordability responses across local housing markets.",
                "panels": "mean burden; threshold probability; AGaR",
                "archetype": "quantitative grid",
            },
            "Figure S3": {
                "conclusion": "Hidden-exposure identities are stable to payment and price geography but materially sensitive to income and classification design.",
                "panels": "Jaccard membership overlap; class-size change",
                "archetype": "quantitative grid",
            },
        },
        "qa": {
            "pass": int(qa["pass"].sum()),
            "fail": int((~qa["pass"]).sum()),
        },
        "interpretation_limits": [
            "structural required-energy cost is not an observed household bill",
            "S1-S3 is a deterministic stress set, not a forecast distribution",
            "not-assessable LSOAs are never coded as low risk",
            "hidden exposure is statistical construct divergence, not demonstrated policy exclusion",
            "mechanism profiles and model blocks are associative, not causal",
            "the heating-oil branch is sparse and remains outside the core class",
        ],
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--writing-root",
        type=Path,
        default=DEFAULT_WRITING_ROOT,
        help="Household Fuel Price Risk Paper repository root",
    )
    args = parser.parse_args()
    writing_root = args.writing_root.resolve()
    figure_dir = writing_root / "paper1" / "figures"
    supplementary_dir = writing_root / "paper1" / "supplementary"
    source_dir = supplementary_dir / "source_data"
    table_dir = supplementary_dir / "sections" / "tables"

    layers = resolve_layers()
    data, input_paths = load_inputs(layers)
    derived = {
        "lad_risk": build_lad_risk(data["lsoa_risk"]),
        "lad_oil": build_lad_oil(data["lsoa_oil"]),
        "pooled_scenario": build_pooled_scenario(data["scenario"]),
        "hidden_summary": build_hidden_summary(data["hidden_lad"], data["hidden_lsoa"]),
        "blocks": build_blocks(data["association"]),
        "sensitivity": build_sensitivity(data["sensitivity"]),
        "lsoa_source": build_lsoa_source(data["lsoa_risk"], data["hidden_lsoa"]),
        "qa_ledger": build_qa_ledger(layers),
    }
    complete_profiles, selected_profiles = build_profiles(data["association"])
    derived["complete_profiles"] = complete_profiles
    derived["selected_profiles"] = selected_profiles

    configure_style()
    figure_outputs = []
    figure_outputs.extend(
        figure_s1(
            data["risk_eligibility"],
            data["hidden_lad"],
            data["method_versions"],
            figure_dir,
        )
    )
    figure_outputs.extend(figure_s2(data["scenario"], figure_dir))
    figure_outputs.extend(figure_s3(derived["sensitivity"], figure_dir))
    source_outputs = write_source_data(source_dir, data, derived)
    table_outputs = write_tables(table_dir, data, derived)
    qa = validate(
        layers,
        data,
        derived,
        figure_outputs,
        source_outputs,
        table_outputs,
    )
    qa_path = supplementary_dir / "wp6_si_qa.csv"
    qa.to_csv(qa_path, index=False)
    manifest_path = supplementary_dir / "wp6_si_manifest.json"
    write_manifest(
        manifest_path,
        layers,
        input_paths,
        figure_outputs + source_outputs + table_outputs + [qa_path],
        qa,
        writing_root,
    )
    print(f"Generated {len(figure_outputs)} figure exports")
    print(f"Generated {len(source_outputs)} Source Data files")
    print(f"Generated {len(table_outputs)} LaTeX tables")
    print(f"Supplementary QA: {int(qa['pass'].sum())} PASS / 0 FAIL")


if __name__ == "__main__":
    main()
