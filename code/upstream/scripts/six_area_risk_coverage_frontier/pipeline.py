"""Production pipeline for the six-area scenario-response coverage frontier."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import (
    CORE_PROPERTY_COUNT,
    COVERAGE_TARGETS,
    DESIGN_PATH,
    DESIGN_SHA256,
    GROUP_DIMENSIONS,
    INTERPRETATION_LIMITS,
    LAD_COUNT,
    LANDMARK_TARGETS,
    LSOA_COUNT,
    OUTPUT_ROOT,
    PACKAGE_VERSION,
    PLAN_PATH,
    PLAN_SHA256,
    SCENARIOS,
)
from .engine import (
    aggregate_lsoa_risk,
    assign_equal_count_quintiles,
    build_equal_lad_summary,
    build_frontier,
    build_landmark_membership,
    epc_band,
    rank_lsoa_risk,
)
from .inputs import FrontierInputs, load_core_inputs, resolve_inputs, sha256_file


PAIR_ARTIFACTS = (
    "lsoa_scenario_risk",
    "frontier_lad",
    "frontier_equal_lad_summary",
    "frontier_pooled_sensitivity",
    "frontier_lsoa_membership_landmarks",
    "frontier_group_composition_landmarks",
)


def _ensure_unique(frame: pd.DataFrame, keys: list[str], name: str) -> None:
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{name} keys are incomplete or duplicated: {keys}")


def prepare_property_panel(
    data: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    risk = data["risk"].copy()
    _ensure_unique(risk, ["property_id"], "central risk")
    if len(risk) != CORE_PROPERTY_COUNT:
        raise ValueError(f"unexpected central core count: {len(risk)}")
    settings = {
        "income_anchor": risk["income_anchor"].drop_duplicates().tolist(),
        "price_geography": risk["price_geography"].drop_duplicates().tolist(),
        "payment_method": risk["payment_method"].drop_duplicates().tolist(),
    }
    if settings != {
        "income_anchor": ["msoa_mean"],
        "price_geography": ["actual_region"],
        "payment_method": ["Direct Debit"],
    }:
        raise ValueError(f"central risk settings changed: {settings}")

    epc = data["epc"].copy()
    _ensure_unique(epc, ["property_id"], "EPC master")
    base = risk.merge(epc, on="property_id", how="left", validate="one_to_one")
    if base[["current_energy_rating", "property_type_group", "tenure_group"]].isna().all(axis=1).any():
        raise ValueError("one or more core properties failed the EPC group join")
    base = base.sort_values("property_id", kind="mergesort").reset_index(drop=True)
    base["baseline_burden_quintile"] = assign_equal_count_quintiles(
        base["baseline_burden_P90"], base["property_id"]
    )
    base["epc_band"] = epc_band(base["current_energy_rating"])
    base["price_carrier"] = base["canonical_price_carrier"].astype("string").fillna("Unknown")
    base["tenure_proxy"] = base["tenure_group"].astype("string").fillna("Unknown")
    base["property_type"] = base["property_type_group"].astype("string").fillna("Unknown")

    scenario = data["scenario"].copy()
    _ensure_unique(scenario, ["property_id", "scenario_id"], "scenario probability panel")
    if set(scenario["scenario_id"].unique()) != set(SCENARIOS):
        raise ValueError("scenario panel does not contain exactly S0--S4")
    counts = scenario.groupby("property_id", sort=False)["scenario_id"].nunique()
    if len(counts) != CORE_PROPERTY_COUNT or not counts.eq(len(SCENARIOS)).all():
        raise ValueError("scenario panel is not a complete five-state core panel")
    if set(scenario["property_id"]) != set(base["property_id"]):
        raise ValueError("risk and scenario property identities differ")
    probability = scenario["scenario_threshold_prob_gt_10"].to_numpy(float)
    if np.any(~np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
        raise ValueError("scenario threshold probabilities lie outside [0, 1]")
    settings = {
        "income_anchor": scenario["income_anchor"].drop_duplicates().tolist(),
        "price_geography": scenario["price_geography"].drop_duplicates().tolist(),
        "payment_method": scenario["payment_method"].drop_duplicates().tolist(),
    }
    if settings != {
        "income_anchor": ["msoa_mean"],
        "price_geography": ["actual_region"],
        "payment_method": ["Direct Debit"],
    }:
        raise ValueError(f"scenario settings changed: {settings}")
    return base, scenario


def build_group_composition(
    base: pd.DataFrame,
    scenario: pd.DataFrame,
    membership: pd.DataFrame,
) -> pd.DataFrame:
    """Describe risk mass and registered groups inside landmark coverage sets."""
    probability = (
        scenario.pivot(index="property_id", columns="scenario_id", values="scenario_threshold_prob_gt_10")
        .reindex(index=base["property_id"], columns=list(SCENARIOS))
    )
    if probability.isna().any().any():
        raise ValueError("scenario probability pivot failed to align")

    rows: list[pd.DataFrame] = []
    for scenario_id in SCENARIOS:
        values = probability[scenario_id].to_numpy(float)
        all_total_risk = float(values.sum())
        all_total_properties = len(base)
        all_by_dimension: dict[str, pd.DataFrame] = {}
        for dimension in GROUP_DIMENSIONS:
            factor = base[dimension].astype("string").fillna("Unknown")
            frame = pd.DataFrame(
                {"group_level": factor, "probability": values}, index=base.index
            )
            aggregate = (
                frame.groupby("group_level", as_index=False, sort=True)
                .agg(
                    all_group_core_property_count=("probability", "size"),
                    all_group_risk_mass=("probability", "sum"),
                )
            )
            aggregate["all_group_core_property_share"] = (
                aggregate["all_group_core_property_count"] / all_total_properties
            )
            aggregate["all_group_risk_mass_share"] = (
                aggregate["all_group_risk_mass"] / all_total_risk
            )
            all_by_dimension[dimension] = aggregate

        for target in LANDMARK_TARGETS:
            selected_lsoas = set(
                membership.loc[
                    membership["scenario_id"].eq(scenario_id)
                    & membership["coverage_target"].eq(target)
                    & membership["selected"].eq(True),
                    "lsoa21cd",
                ]
            )
            selected_mask = base["lsoa21cd"].isin(selected_lsoas).to_numpy()
            selected_total_properties = int(selected_mask.sum())
            selected_total_risk = float(values[selected_mask].sum())
            selected_lsoa_count = len(selected_lsoas)
            if selected_total_properties <= 0 or selected_total_risk <= 0:
                raise ValueError(f"empty positive landmark set: {scenario_id}, {target}")
            for dimension in GROUP_DIMENSIONS:
                factor = base[dimension].astype("string").fillna("Unknown")
                selected_frame = pd.DataFrame(
                    {
                        "group_level": factor[selected_mask].to_numpy(),
                        "probability": values[selected_mask],
                    }
                )
                selected = (
                    selected_frame.groupby("group_level", as_index=False, sort=True)
                    .agg(
                        selected_group_core_property_count=("probability", "size"),
                        selected_group_risk_mass=("probability", "sum"),
                    )
                )
                result = all_by_dimension[dimension].merge(
                    selected, on="group_level", how="left", validate="one_to_one"
                )
                result[["selected_group_core_property_count", "selected_group_risk_mass"]] = result[
                    ["selected_group_core_property_count", "selected_group_risk_mass"]
                ].fillna(0)
                result["selected_group_core_property_count"] = result[
                    "selected_group_core_property_count"
                ].astype("int64")
                result["selected_group_core_property_share"] = (
                    result["selected_group_core_property_count"] / selected_total_properties
                )
                result["selected_group_risk_mass_share"] = (
                    result["selected_group_risk_mass"] / selected_total_risk
                )
                result["share_of_group_risk_captured"] = np.divide(
                    result["selected_group_risk_mass"],
                    result["all_group_risk_mass"],
                    out=np.zeros(len(result), dtype=float),
                    where=result["all_group_risk_mass"].to_numpy(float) > 0,
                )
                result["selected_mean_threshold_probability"] = np.divide(
                    result["selected_group_risk_mass"],
                    result["selected_group_core_property_count"],
                    out=np.zeros(len(result), dtype=float),
                    where=result["selected_group_core_property_count"].to_numpy(int) > 0,
                )
                result["selected_to_all_risk_mix_ratio"] = np.divide(
                    result["selected_group_risk_mass_share"],
                    result["all_group_risk_mass_share"],
                    out=np.zeros(len(result), dtype=float),
                    where=result["all_group_risk_mass_share"].to_numpy(float) > 0,
                )
                result.insert(0, "group_dimension", dimension)
                result.insert(0, "selected_risk_mass", selected_total_risk)
                result.insert(0, "selected_core_property_count", selected_total_properties)
                result.insert(0, "selected_lsoa_count", selected_lsoa_count)
                result.insert(0, "coverage_target", target)
                result.insert(0, "scenario_id", scenario_id)
                rows.append(result)
    return pd.concat(rows, ignore_index=True).sort_values(
        ["scenario_id", "coverage_target", "group_dimension", "group_level"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_headline_summary(
    equal_lad: pd.DataFrame,
    pooled: pd.DataFrame,
) -> pd.DataFrame:
    equal = equal_lad[equal_lad["coverage_target"].isin(LANDMARK_TARGETS)].copy()
    pooled_landmarks = pooled[pooled["coverage_target"].isin(LANDMARK_TARGETS)][
        ["scenario_id", "coverage_target", "selected_lsoa_count", "boundary_mean_threshold_probability"]
    ].rename(
        columns={
            "selected_lsoa_count": "pooled_selected_lsoa_count",
            "boundary_mean_threshold_probability": "pooled_boundary_mean_threshold_probability",
        }
    )
    result = equal.merge(
        pooled_landmarks,
        on=["scenario_id", "coverage_target"],
        how="left",
        validate="one_to_one",
    )
    return result.sort_values(["coverage_target", "scenario_id"], kind="mergesort").reset_index(drop=True)


def build_data_dictionary() -> pd.DataFrame:
    rows = [
        ("lsoa_scenario_risk", "mean_threshold_probability", "Mean property-level probability that required-energy burden exceeds 10% in the stated deterministic price state."),
        ("lsoa_scenario_risk", "risk_mass", "Additive sum of property-level threshold probabilities within the LSOA."),
        ("frontier_lad", "coverage_target", "Target share of each LAD's modelled high-burden risk mass to be represented."),
        ("frontier_lad", "selected_lsoa_count", "Number of highest-risk-intensity LSOAs retained in the LAD-specific prefix."),
        ("frontier_lad", "boundary_mean_threshold_probability", "Mean threshold probability of the final LSOA included in the prefix."),
        ("frontier_equal_lad_summary", "selected_lsoa_count", "Sum of LAD-specific selected LSOA counts when the same coverage target is applied in all six LADs."),
        ("frontier_equal_lad_summary", "boundary_probability_min", "Minimum of the six LAD-specific boundary probabilities."),
        ("frontier_equal_lad_summary", "boundary_probability_max", "Maximum of the six LAD-specific boundary probabilities."),
        ("frontier_pooled_sensitivity", "selected_lsoa_count", "LSOA count when all six areas are ranked together; retained only as a size-sensitive comparator."),
        ("frontier_lsoa_membership_landmarks", "selected", "Whether the LSOA is inside its LAD's highest-intensity prefix at the stated landmark."),
        ("frontier_group_composition_landmarks", "selected_group_risk_mass_share", "Group share of modelled risk mass within the selected landmark LSOAs."),
        ("frontier_group_composition_landmarks", "share_of_group_risk_captured", "Share of the group's six-area scenario risk mass located inside the selected landmark LSOAs."),
        ("frontier_group_composition_landmarks", "selected_to_all_risk_mix_ratio", "Selected-set group risk-mass share divided by the group's share of all scenario risk mass."),
    ]
    return pd.DataFrame(rows, columns=["artifact", "field", "definition"])


def production_qa(
    base: pd.DataFrame,
    scenario: pd.DataFrame,
    lsoa: pd.DataFrame,
    ranked_lad: pd.DataFrame,
    frontier_lad: pd.DataFrame,
    equal_lad: pd.DataFrame,
    pooled: pd.DataFrame,
    membership: pd.DataFrame,
    groups: pd.DataFrame,
) -> pd.DataFrame:
    checks: list[tuple[str, bool, object, object]] = []

    def add(check_id: str, passed: bool, observed: object, expected: object) -> None:
        checks.append((check_id, bool(passed), observed, expected))

    add("core_property_count", len(base) == CORE_PROPERTY_COUNT, len(base), CORE_PROPERTY_COUNT)
    add(
        "mqd_income_distribution_contract",
        set(base["income_distribution_family"].astype(str)) == {"dagum"}
        and set(pd.to_numeric(base["income_component_count"], errors="coerce").dropna().astype(int)).issubset({1, 2}),
        {
            "families": sorted(set(base["income_distribution_family"].astype(str))),
            "component_counts": sorted(set(pd.to_numeric(base["income_component_count"], errors="coerce").dropna().astype(int))),
        },
        {"families": ["dagum"], "component_counts": [1, 2]},
    )
    add("scenario_row_count", len(scenario) == CORE_PROPERTY_COUNT * len(SCENARIOS), len(scenario), CORE_PROPERTY_COUNT * len(SCENARIOS))
    add("scenario_count", scenario["scenario_id"].nunique() == len(SCENARIOS), scenario["scenario_id"].nunique(), len(SCENARIOS))
    add("lsoa_scenario_row_count", len(lsoa) == LSOA_COUNT * len(SCENARIOS), len(lsoa), LSOA_COUNT * len(SCENARIOS))
    add("lsoa_count_each_scenario", bool(lsoa.groupby("scenario_id")["lsoa21cd"].nunique().eq(LSOA_COUNT).all()), lsoa.groupby("scenario_id")["lsoa21cd"].nunique().to_dict(), LSOA_COUNT)
    add("lad_count_each_scenario", bool(lsoa.groupby("scenario_id")["ladcd"].nunique().eq(LAD_COUNT).all()), lsoa.groupby("scenario_id")["ladcd"].nunique().to_dict(), LAD_COUNT)
    property_mass = scenario.groupby("scenario_id")["scenario_threshold_prob_gt_10"].sum().sort_index()
    lsoa_mass = lsoa.groupby("scenario_id")["risk_mass"].sum().sort_index()
    add("property_to_lsoa_risk_mass", bool(np.allclose(property_mass, lsoa_mass, rtol=0, atol=1e-8)), float(np.max(np.abs(property_mass - lsoa_mass))), "<=1e-8")
    add("frontier_lad_row_count", len(frontier_lad) == len(SCENARIOS) * LAD_COUNT * len(COVERAGE_TARGETS), len(frontier_lad), len(SCENARIOS) * LAD_COUNT * len(COVERAGE_TARGETS))
    add("equal_lad_frontier_row_count", len(equal_lad) == len(SCENARIOS) * len(COVERAGE_TARGETS), len(equal_lad), len(SCENARIOS) * len(COVERAGE_TARGETS))
    add("pooled_frontier_row_count", len(pooled) == len(SCENARIOS) * len(COVERAGE_TARGETS), len(pooled), len(SCENARIOS) * len(COVERAGE_TARGETS))
    endpoints_zero = equal_lad[equal_lad["coverage_target"].eq(0)]
    endpoints_full = equal_lad[equal_lad["coverage_target"].eq(1)]
    add("equal_lad_zero_endpoint", bool(endpoints_zero["selected_lsoa_count"].eq(0).all()), endpoints_zero["selected_lsoa_count"].tolist(), 0)
    add("equal_lad_full_endpoint", bool(endpoints_full["selected_lsoa_count"].eq(LSOA_COUNT).all()), endpoints_full["selected_lsoa_count"].tolist(), LSOA_COUNT)
    add("equal_lad_full_coverage", bool(np.allclose(endpoints_full["achieved_risk_coverage"], 1.0, rtol=0, atol=1e-12)), endpoints_full["achieved_risk_coverage"].tolist(), 1.0)
    monotone_counts = equal_lad.groupby("scenario_id")["selected_lsoa_count"].apply(lambda values: bool((values.diff().fillna(0) >= 0).all()))
    add("equal_lad_counts_monotone", bool(monotone_counts.all()), monotone_counts.to_dict(), True)
    nonzero = equal_lad[equal_lad["coverage_target"].gt(0)]
    add("equal_lad_target_attained", bool((nonzero["achieved_risk_coverage"] + 1e-14 >= nonzero["coverage_target"]).all()), float((nonzero["achieved_risk_coverage"] - nonzero["coverage_target"]).min()), ">=0")
    boundary_monotone = frontier_lad[frontier_lad["coverage_target"].gt(0)].groupby(["scenario_id", "ladcd"])["boundary_mean_threshold_probability"].apply(lambda values: bool((values.diff().fillna(0) <= 1e-14).all()))
    add("lad_boundary_thresholds_monotone", bool(boundary_monotone.all()), boundary_monotone.to_dict(), True)
    add("membership_row_count", len(membership) == LSOA_COUNT * len(SCENARIOS) * len(LANDMARK_TARGETS), len(membership), LSOA_COUNT * len(SCENARIOS) * len(LANDMARK_TARGETS))
    membership_counts = membership.groupby(["scenario_id", "coverage_target"])["selected"].sum().astype(int).sort_index()
    summary_counts = equal_lad[equal_lad["coverage_target"].isin(LANDMARK_TARGETS)].set_index(["scenario_id", "coverage_target"])["selected_lsoa_count"].astype(int).sort_index()
    add("membership_matches_equal_lad_counts", bool(membership_counts.equals(summary_counts)), int((membership_counts - summary_counts).abs().max()), 0)
    add("group_dimensions", set(groups["group_dimension"].unique()) == set(GROUP_DIMENSIONS), sorted(groups["group_dimension"].unique()), list(GROUP_DIMENSIONS))
    group_mass = groups.groupby(["scenario_id", "coverage_target", "group_dimension"])["selected_group_risk_mass"].sum()
    expected_mass = groups.groupby(["scenario_id", "coverage_target", "group_dimension"])["selected_risk_mass"].first()
    add("group_selected_risk_mass_conservation", bool(np.allclose(group_mass, expected_mass, rtol=0, atol=1e-8)), float(np.max(np.abs(group_mass - expected_mass))), "<=1e-8")
    group_counts = groups.groupby(["scenario_id", "coverage_target", "group_dimension"])["selected_group_core_property_count"].sum()
    expected_counts = groups.groupby(["scenario_id", "coverage_target", "group_dimension"])["selected_core_property_count"].first()
    add("group_selected_property_conservation", bool(group_counts.equals(expected_counts)), int((group_counts - expected_counts).abs().max()), 0)
    q_counts = base.groupby("baseline_burden_quintile", observed=False).size()
    add("baseline_quintiles_near_equal", int(q_counts.max() - q_counts.min()) <= 1, q_counts.to_dict(), "max-min <= 1")
    add("no_hidden_reclassification_fields", not any("hidden" in column.lower() for column in [*lsoa.columns, *frontier_lad.columns, *groups.columns]), [column for column in [*lsoa.columns, *frontier_lad.columns, *groups.columns] if "hidden" in column.lower()], [])
    add("rank_keys_unique", not ranked_lad.duplicated(["scenario_id", "ladcd", "lsoa21cd"]).any(), int(ranked_lad.duplicated(["scenario_id", "ladcd", "lsoa21cd"]).sum()), 0)

    qa = pd.DataFrame(checks, columns=["check_id", "pass", "observed", "expected"])
    qa["status"] = np.where(qa["pass"], "PASS", "FAIL")
    return qa[["check_id", "status", "observed", "expected"]]


def _write_pair(frame: pd.DataFrame, directory: Path, stem: str) -> list[Path]:
    csv_path = directory / f"{stem}.csv"
    parquet_path = directory / f"{stem}.parquet"
    frame.to_csv(csv_path, index=False, float_format="%.12g")
    frame.to_parquet(parquet_path, index=False)
    return [csv_path, parquet_path]


def _write_notes(path: Path, run_id: str, headline: pd.DataFrame) -> None:
    selected = headline[headline["coverage_target"].isin([0.10, 0.50, 1.00])]
    rows = [
        "# Six-area risk-coverage frontier",
        "",
        f"Run: `{run_id}`",
        "",
        "The extension ranks LSOAs within each LAD by mean modelled probability that required-energy burden exceeds 10% in each deterministic S0--S4 price state. It then accumulates additive property-level probability mass. This is a scenario-response diagnostic, not a historical time series, policy coverage analysis or intervention ranking.",
        "",
        "## Landmark LSOA counts",
        "",
        "| State | Coverage | Selected LSOAs | Boundary probability range |",
        "|---|---:|---:|---:|",
    ]
    for _, row in selected.sort_values(["scenario_id", "coverage_target"]).iterrows():
        rows.append(
            f"| {row['scenario_id']} | {row['coverage_target']:.0%} | {int(row['selected_lsoa_count']):,} | {row['boundary_probability_min']:.1%}--{row['boundary_probability_max']:.1%} |"
        )
    rows.extend(["", "## Interpretation limits", ""])
    rows.extend(f"- {item}" for item in INTERPRETATION_LIMITS)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def build_run(
    run_id: str,
    *,
    repo_root: Path | None = None,
    output_root: Path = OUTPUT_ROOT,
) -> Path:
    if not run_id or any(character not in "0123456789_" for character in run_id):
        raise ValueError("run_id must contain only digits and underscores")
    if sha256_file(DESIGN_PATH) != DESIGN_SHA256:
        raise RuntimeError("MQD rebuild design hash changed")
    if sha256_file(PLAN_PATH) != PLAN_SHA256:
        raise RuntimeError("MQD rebuild plan hash changed")
    output_root = Path(output_root).resolve()
    final_dir = output_root / f"run_{run_id}"
    temp_dir = output_root / f".tmp_run_{run_id}"
    if final_dir.exists() or temp_dir.exists():
        raise FileExistsError(final_dir if final_dir.exists() else temp_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    analytical_dir = temp_dir / "analytical"
    qa_dir = temp_dir / "qa"
    notes_dir = temp_dir / "notes"
    for directory in (analytical_dir, qa_dir, notes_dir):
        directory.mkdir(parents=True, exist_ok=False)

    inputs: FrontierInputs = resolve_inputs(repo_root or Path(__file__).resolve().parents[2])
    data = load_core_inputs(inputs)
    base, scenario = prepare_property_panel(data)
    scenario_geo = scenario[["property_id", "scenario_id", "scenario_threshold_prob_gt_10"]].merge(
        base[["property_id", "ladcd", "ladnm", "lsoa21cd"]],
        on="property_id",
        how="left",
        validate="many_to_one",
    )
    lsoa = aggregate_lsoa_risk(scenario_geo)
    ranked_lad = rank_lsoa_risk(lsoa, strata=["scenario_id", "ladcd", "ladnm"])
    frontier_lad = build_frontier(
        ranked_lad,
        targets=COVERAGE_TARGETS,
        strata=["scenario_id", "ladcd", "ladnm"],
    )
    equal_lad = build_equal_lad_summary(frontier_lad)
    ranked_pooled = rank_lsoa_risk(lsoa, strata=["scenario_id"])
    pooled = build_frontier(
        ranked_pooled,
        targets=COVERAGE_TARGETS,
        strata=["scenario_id"],
    )
    pooled["coverage_design"] = "six-area pooled size-sensitive comparator"
    membership = build_landmark_membership(
        ranked_lad, frontier_lad, landmarks=LANDMARK_TARGETS
    )
    groups = build_group_composition(base, scenario, membership)
    headline = build_headline_summary(equal_lad, pooled)
    dictionary = build_data_dictionary()
    target_registry = pd.DataFrame(
        {
            "coverage_target": COVERAGE_TARGETS,
            "coverage_percent": [int(round(value * 100)) for value in COVERAGE_TARGETS],
            "main_text_landmark": [value in LANDMARK_TARGETS for value in COVERAGE_TARGETS],
        }
    )
    group_registry = pd.DataFrame(
        {
            "group_dimension": GROUP_DIMENSIONS,
            "definition": [
                "Fixed equal-count quintile of S0 property P90 burden; deterministic property-ID tie break.",
                "Canonical supported fuel-price carrier in the accepted core risk layer.",
                "Current EPC rating grouped as A-B, C, D, E-G or Unknown.",
                "EPC tenure proxy grouped by the accepted foundation mapping.",
                "EPC property-type group from the accepted foundation mapping.",
            ],
        }
    )
    qa = production_qa(
        base,
        scenario,
        lsoa,
        ranked_lad,
        frontier_lad,
        equal_lad,
        pooled,
        membership,
        groups,
    )
    qa.to_csv(qa_dir / "production_qa.csv", index=False)
    qa_summary = qa.groupby("status", as_index=False).size().rename(columns={"size": "check_count"})
    qa_summary.to_csv(qa_dir / "qa_summary.csv", index=False)
    if qa["status"].ne("PASS").any():
        raise RuntimeError("coverage-frontier production QA failed\n" + qa[qa["status"].ne("PASS")].to_string(index=False))

    outputs: list[Path] = []
    for stem, frame in (
        ("lsoa_scenario_risk", lsoa),
        ("frontier_lad", frontier_lad),
        ("frontier_equal_lad_summary", equal_lad),
        ("frontier_pooled_sensitivity", pooled),
        ("frontier_lsoa_membership_landmarks", membership),
        ("frontier_group_composition_landmarks", groups),
    ):
        outputs.extend(_write_pair(frame, analytical_dir, stem))
    headline_path = analytical_dir / "headline_summary.csv"
    headline.to_csv(headline_path, index=False, float_format="%.12g")
    outputs.append(headline_path)
    dictionary_path = qa_dir / "data_dictionary.csv"
    dictionary.to_csv(dictionary_path, index=False)
    target_path = qa_dir / "coverage_target_registry.csv"
    target_registry.to_csv(target_path, index=False)
    group_path = qa_dir / "group_registry.csv"
    group_registry.to_csv(group_path, index=False)
    notes_path = notes_dir / "build_notes.md"
    _write_notes(notes_path, run_id, headline)
    outputs.extend(
        [
            qa_dir / "production_qa.csv",
            qa_dir / "qa_summary.csv",
            dictionary_path,
            target_path,
            group_path,
            notes_path,
        ]
    )

    manifest = {
        "package": "six_area_risk_coverage_frontier_v2",
        "package_version": PACKAGE_VERSION,
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "qa_status": "PASS",
        "figure_or_table_role": "scenario-response risk-diagnostic coverage frontier",
        "design": DESIGN_PATH.relative_to(Path(__file__).resolve().parents[2]).as_posix(),
        "design_sha256": DESIGN_SHA256,
        "plan": PLAN_PATH.relative_to(Path(__file__).resolve().parents[2]).as_posix(),
        "plan_sha256": PLAN_SHA256,
        "source_layers": {
            name: {
                "run_id": layer.pointer["run_id"],
                "relative_path": layer.pointer["relative_path"],
                "resolution": layer.resolution,
                "manifest_path": layer.manifest_path.relative_to(
                    Path(repo_root or Path(__file__).resolve().parents[2])
                ).as_posix(),
                "manifest_sha256": layer.manifest_sha256,
            }
            for name, layer in inputs.layers.items()
        },
        "inputs": {
            name: {
                "path": path.relative_to(Path(repo_root or Path(__file__).resolve().parents[2])).as_posix(),
                "sha256": sha256_file(path),
            }
            for name, path in inputs.paths.items()
        },
        "scenario_ids": list(SCENARIOS),
        "coverage_targets": {"minimum": 0, "maximum": 1, "step": 0.01},
        "landmark_targets": list(LANDMARK_TARGETS),
        "group_dimensions": list(GROUP_DIMENSIONS),
        "analytical_contract": {
            "ordering_metric": "LSOA mean scenario_threshold_prob_gt_10",
            "additive_risk_mass": "sum of property scenario_threshold_prob_gt_10",
            "primary_design": "same coverage target applied separately within each LAD",
            "sensitivity_design": "all six areas pooled before ordering",
            "burden_threshold": 0.10,
        },
        "outputs": {
            path.relative_to(temp_dir).as_posix(): {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in outputs
        },
        "qa_counts": {
            "pass": int(qa["status"].eq("PASS").sum()),
            "fail": int(qa["status"].eq("FAIL").sum()),
        },
        "interpretation_limits": list(INTERPRETATION_LIMITS),
    }
    manifest_path = qa_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temp_dir.replace(final_dir)
    return final_dir
