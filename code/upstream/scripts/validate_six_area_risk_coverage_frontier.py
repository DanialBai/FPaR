"""Calculation-independent validation for the six-area risk-coverage frontier."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "six_area_risk_coverage_frontier_v2"
SCENARIOS = ("S0", "S1", "S2", "S3", "S4")
TARGETS = tuple(value / 100.0 for value in range(101))
LANDMARKS = (0.10, 0.25, 0.50, 0.75, 0.90, 1.00)
EXPECTED_CORE = 962_869
EXPECTED_LSOAS = 1_781
EXPECTED_LADS = 6
PAIR_STEMS = (
    "lsoa_scenario_risk",
    "frontier_lad",
    "frontier_equal_lad_summary",
    "frontier_pooled_sensitivity",
    "frontier_lsoa_membership_landmarks",
    "frontier_group_composition_landmarks",
)


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def max_numeric_difference(left: pd.DataFrame, right: pd.DataFrame) -> float:
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return float("inf")
    numeric = [column for column in left.columns if pd.api.types.is_numeric_dtype(left[column])]
    if not numeric:
        return 0.0
    differences = []
    for column in numeric:
        a = pd.to_numeric(left[column], errors="coerce").to_numpy(float)
        b = pd.to_numeric(right[column], errors="coerce").to_numpy(float)
        finite = np.isfinite(a) & np.isfinite(b)
        if np.any(np.isnan(a) != np.isnan(b)) or np.any(np.isinf(a) != np.isinf(b)):
            return float("inf")
        differences.append(float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0)
    return max(differences, default=0.0)


def max_scaled_numeric_difference(left: pd.DataFrame, right: pd.DataFrame) -> float:
    """Maximum absolute difference scaled by max(1, |left|, |right|)."""
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return float("inf")
    numeric = [column for column in left.columns if pd.api.types.is_numeric_dtype(left[column])]
    differences = []
    for column in numeric:
        a = pd.to_numeric(left[column], errors="coerce").to_numpy(float)
        b = pd.to_numeric(right[column], errors="coerce").to_numpy(float)
        finite = np.isfinite(a) & np.isfinite(b)
        if finite.any():
            scale = np.maximum(1.0, np.maximum(np.abs(a[finite]), np.abs(b[finite])))
            differences.append(float(np.max(np.abs(a[finite] - b[finite]) / scale)))
    return max(differences, default=0.0)


def nonnumeric_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return False
    columns = [column for column in left.columns if not pd.api.types.is_numeric_dtype(left[column])]
    return all(
        left[column].astype("string").fillna("<NA>").equals(
            right[column].astype("string").fillna("<NA>")
        )
        for column in columns
    )


def independently_aggregate_lsoa(manifest: dict) -> pd.DataFrame:
    scenario_path = REPO_ROOT / manifest["inputs"]["scenario"]["path"]
    risk_path = REPO_ROOT / manifest["inputs"]["risk"]["path"]
    scenario = pd.read_parquet(
        scenario_path,
        columns=[
            "property_id",
            "scenario_id",
            "income_anchor",
            "price_geography",
            "payment_method",
            "scenario_threshold_prob_gt_10",
        ],
        filters=[
            ("scenario_id", "in", list(SCENARIOS)),
            ("income_anchor", "==", "msoa_mean"),
            ("price_geography", "==", "actual_region"),
            ("payment_method", "==", "Direct Debit"),
        ],
    )
    geography = pd.read_parquet(
        risk_path,
        columns=[
            "property_id",
            "ladcd",
            "ladnm",
            "lsoa21cd",
            "income_anchor",
            "price_geography",
            "payment_method",
        ],
        filters=[
            ("income_anchor", "==", "msoa_mean"),
            ("price_geography", "==", "actual_region"),
            ("payment_method", "==", "Direct Debit"),
        ],
    )
    if len(geography) != EXPECTED_CORE or geography["property_id"].duplicated().any():
        raise RuntimeError("independent geography denominator changed")
    panel = scenario.merge(
        geography[["property_id", "ladcd", "ladnm", "lsoa21cd"]],
        on="property_id",
        validate="many_to_one",
    )
    if len(panel) != EXPECTED_CORE * len(SCENARIOS):
        raise RuntimeError("independent scenario denominator changed")
    lsoa = (
        panel.groupby(["scenario_id", "ladcd", "ladnm", "lsoa21cd"], as_index=False, sort=True)
        .agg(
            core_property_count=("property_id", "size"),
            risk_mass=("scenario_threshold_prob_gt_10", "sum"),
        )
    )
    lsoa["mean_threshold_probability"] = lsoa["risk_mass"] / lsoa["core_property_count"]
    return lsoa[
        [
            "scenario_id",
            "ladcd",
            "ladnm",
            "lsoa21cd",
            "core_property_count",
            "risk_mass",
            "mean_threshold_probability",
        ]
    ].sort_values(["scenario_id", "ladcd", "ladnm", "lsoa21cd"], kind="mergesort").reset_index(drop=True)


def independent_frontier_for_group(part: pd.DataFrame) -> list[dict[str, float | int]]:
    ordered = part.sort_values(
        ["mean_threshold_probability", "lsoa21cd"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    total_mass = float(ordered["risk_mass"].sum())
    cumulative_mass = ordered["risk_mass"].cumsum().to_numpy(float)
    cumulative_share = cumulative_mass / total_mass
    rows: list[dict[str, float | int]] = []
    for target in TARGETS:
        if target == 0:
            count = 0
        elif target == 1:
            count = len(ordered)
        else:
            count = int(np.searchsorted(cumulative_share, target, side="left") + 1)
        selected = ordered.iloc[:count]
        selected_mass = float(selected["risk_mass"].sum()) if count else 0.0
        rows.append(
            {
                "coverage_target": target,
                "selected_lsoa_count": count,
                "selected_core_property_count": int(selected["core_property_count"].sum()) if count else 0,
                "selected_risk_mass": selected_mass,
                "total_risk_mass": total_mass,
                "achieved_risk_coverage": selected_mass / total_mass,
                "boundary_mean_threshold_probability": (
                    float(selected.iloc[-1]["mean_threshold_probability"])
                    if count
                    else float("nan")
                ),
            }
        )
    return rows


def independently_build_frontiers(lsoa: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lad_rows: list[dict[str, object]] = []
    pooled_rows: list[dict[str, object]] = []
    for (scenario, ladcd, ladnm), part in lsoa.groupby(
        ["scenario_id", "ladcd", "ladnm"], sort=True
    ):
        for row in independent_frontier_for_group(part):
            lad_rows.append(
                {
                    "scenario_id": scenario,
                    "ladcd": ladcd,
                    "ladnm": ladnm,
                    **row,
                }
            )
    lad = pd.DataFrame(lad_rows)
    equal_rows: list[dict[str, object]] = []
    for (scenario, target), part in lad.groupby(["scenario_id", "coverage_target"], sort=True):
        cutoffs = part["boundary_mean_threshold_probability"].dropna().to_numpy(float)
        equal_rows.append(
            {
                "scenario_id": scenario,
                "coverage_target": target,
                "selected_lsoa_count": int(part["selected_lsoa_count"].sum()),
                "selected_core_property_count": int(part["selected_core_property_count"].sum()),
                "selected_risk_mass": float(part["selected_risk_mass"].sum()),
                "total_risk_mass": float(part["total_risk_mass"].sum()),
                "achieved_risk_coverage": float(part["selected_risk_mass"].sum() / part["total_risk_mass"].sum()),
                "boundary_probability_min": float(np.min(cutoffs)) if len(cutoffs) else float("nan"),
                "boundary_probability_median": float(np.median(cutoffs)) if len(cutoffs) else float("nan"),
                "boundary_probability_max": float(np.max(cutoffs)) if len(cutoffs) else float("nan"),
            }
        )
    for scenario, part in lsoa.groupby("scenario_id", sort=True):
        for row in independent_frontier_for_group(part):
            pooled_rows.append({"scenario_id": scenario, **row})
    return lad, pd.DataFrame(equal_rows), pd.DataFrame(pooled_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Run identifier without the run_ prefix")
    parser.add_argument("--promote", action="store_true", help="Write the canonical pointer only after all checks pass")
    args = parser.parse_args()

    run_dir = OUTPUT_ROOT / f"run_{args.run_id}"
    manifest_path = run_dir / "qa" / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks: list[tuple[str, bool, object, object]] = []

    def add(check_id: str, passed: bool, observed: object, expected: object) -> None:
        checks.append((check_id, bool(passed), observed, expected))

    add("manifest_run_id", manifest.get("run_id") == args.run_id, manifest.get("run_id"), args.run_id)
    artifact_mismatches = []
    for relative, receipt in manifest["outputs"].items():
        path = run_dir / relative
        if not path.exists() or sha256_file(path) != receipt["sha256"]:
            artifact_mismatches.append(relative)
    add("manifest_artifact_hashes", not artifact_mismatches, artifact_mismatches, [])
    input_mismatches = []
    for name, receipt in manifest["inputs"].items():
        path = REPO_ROOT / receipt["path"]
        if not path.exists() or sha256_file(path) != receipt["sha256"]:
            input_mismatches.append(name)
    add("input_file_hashes", not input_mismatches, input_mismatches, [])
    source_layer_mismatches = []
    for name, receipt in manifest["source_layers"].items():
        path = REPO_ROOT / receipt["manifest_path"]
        if not path.exists() or sha256_file(path) != receipt["manifest_sha256"]:
            source_layer_mismatches.append(name)
    add(
        "source_layer_manifest_hashes",
        not source_layer_mismatches,
        source_layer_mismatches,
        [],
    )

    pair_max = 0.0
    pair_scaled_max = 0.0
    pair_text_equal = True
    for stem in PAIR_STEMS:
        csv = pd.read_csv(run_dir / "analytical" / f"{stem}.csv")
        parquet = pd.read_parquet(run_dir / "analytical" / f"{stem}.parquet")
        pair_max = max(pair_max, max_numeric_difference(csv, parquet))
        pair_scaled_max = max(pair_scaled_max, max_scaled_numeric_difference(csv, parquet))
        pair_text_equal = pair_text_equal and nonnumeric_equal(csv, parquet)
    add("csv_parquet_absolute_equivalence", pair_max <= 1e-6, pair_max, "<=1e-6")
    add("csv_parquet_scaled_equivalence", pair_scaled_max <= 5e-12, pair_scaled_max, "<=5e-12")
    add("csv_parquet_nonnumeric_equivalence", pair_text_equal, pair_text_equal, True)

    independent_lsoa = independently_aggregate_lsoa(manifest)
    published_lsoa = pd.read_parquet(run_dir / "analytical" / "lsoa_scenario_risk.parquet").sort_values(
        ["scenario_id", "ladcd", "ladnm", "lsoa21cd"], kind="mergesort"
    ).reset_index(drop=True)
    add("independent_lsoa_shape", independent_lsoa.shape == published_lsoa.shape, independent_lsoa.shape, published_lsoa.shape)
    lsoa_difference = max_numeric_difference(independent_lsoa, published_lsoa)
    add("independent_lsoa_values", lsoa_difference <= 1e-10 and nonnumeric_equal(independent_lsoa, published_lsoa), lsoa_difference, "<=1e-10")

    independent_lad, independent_equal, independent_pooled = independently_build_frontiers(independent_lsoa)
    published_lad = pd.read_parquet(run_dir / "analytical" / "frontier_lad.parquet")
    lad_keys = ["scenario_id", "ladcd", "coverage_target"]
    compare_columns = [
        *lad_keys,
        "selected_lsoa_count",
        "selected_core_property_count",
        "selected_risk_mass",
        "total_risk_mass",
        "achieved_risk_coverage",
        "boundary_mean_threshold_probability",
    ]
    left = independent_lad[compare_columns].sort_values(lad_keys).reset_index(drop=True)
    right = published_lad[compare_columns].sort_values(lad_keys).reset_index(drop=True)
    lad_difference = max_numeric_difference(left, right)
    add("independent_lad_frontier", lad_difference <= 1e-10 and nonnumeric_equal(left, right), lad_difference, "<=1e-10")

    published_equal = pd.read_parquet(run_dir / "analytical" / "frontier_equal_lad_summary.parquet")
    equal_columns = [
        "scenario_id",
        "coverage_target",
        "selected_lsoa_count",
        "selected_core_property_count",
        "selected_risk_mass",
        "total_risk_mass",
        "achieved_risk_coverage",
        "boundary_probability_min",
        "boundary_probability_median",
        "boundary_probability_max",
    ]
    left = independent_equal[equal_columns].sort_values(["scenario_id", "coverage_target"]).reset_index(drop=True)
    right = published_equal[equal_columns].sort_values(["scenario_id", "coverage_target"]).reset_index(drop=True)
    equal_difference = max_numeric_difference(left, right)
    add("independent_equal_lad_summary", equal_difference <= 1e-10 and nonnumeric_equal(left, right), equal_difference, "<=1e-10")

    published_pooled = pd.read_parquet(run_dir / "analytical" / "frontier_pooled_sensitivity.parquet")
    pooled_columns = [
        "scenario_id",
        "coverage_target",
        "selected_lsoa_count",
        "selected_core_property_count",
        "selected_risk_mass",
        "total_risk_mass",
        "achieved_risk_coverage",
        "boundary_mean_threshold_probability",
    ]
    left = independent_pooled[pooled_columns].sort_values(["scenario_id", "coverage_target"]).reset_index(drop=True)
    right = published_pooled[pooled_columns].sort_values(["scenario_id", "coverage_target"]).reset_index(drop=True)
    pooled_difference = max_numeric_difference(left, right)
    add("independent_pooled_sensitivity", pooled_difference <= 1e-10 and nonnumeric_equal(left, right), pooled_difference, "<=1e-10")

    add("independent_scenario_lsoa_denominators", len(independent_lsoa) == EXPECTED_LSOAS * len(SCENARIOS), len(independent_lsoa), EXPECTED_LSOAS * len(SCENARIOS))
    add("independent_lad_denominator", independent_lsoa["ladcd"].nunique() == EXPECTED_LADS, independent_lsoa["ladcd"].nunique(), EXPECTED_LADS)
    endpoint = published_equal[published_equal["coverage_target"].eq(1)]
    add("full_domain_endpoint", bool(endpoint["selected_lsoa_count"].eq(EXPECTED_LSOAS).all()), endpoint["selected_lsoa_count"].tolist(), EXPECTED_LSOAS)
    headline = pd.read_csv(run_dir / "analytical" / "headline_summary.csv")
    add("headline_landmark_rows", len(headline) == len(SCENARIOS) * len(LANDMARKS), len(headline), len(SCENARIOS) * len(LANDMARKS))
    groups = pd.read_parquet(run_dir / "analytical" / "frontier_group_composition_landmarks.parquet")
    mass = groups.groupby(["scenario_id", "coverage_target", "group_dimension"])["selected_group_risk_mass"].sum()
    total = groups.groupby(["scenario_id", "coverage_target", "group_dimension"])["selected_risk_mass"].first()
    group_difference = float(np.max(np.abs(mass - total)))
    add("group_risk_mass_conservation", group_difference <= 1e-8, group_difference, "<=1e-8")
    full_groups = groups[groups["coverage_target"].eq(1)]
    full_ratio_difference = float(np.max(np.abs(full_groups["selected_to_all_risk_mix_ratio"] - 1.0)))
    add("group_full_endpoint_identity", full_ratio_difference <= 1e-12, full_ratio_difference, "<=1e-12")
    add("no_hidden_scenario_classification", not any("hidden" in column.lower() for column in [*published_lsoa.columns, *published_equal.columns, *groups.columns]), [column for column in [*published_lsoa.columns, *published_equal.columns, *groups.columns] if "hidden" in column.lower()], [])
    production = pd.read_csv(run_dir / "qa" / "production_qa.csv")
    add("production_qa_pass", bool(production["status"].eq("PASS").all()), production["status"].value_counts().to_dict(), "all PASS")

    summary = pd.DataFrame(checks, columns=["check_id", "pass", "observed", "expected"])
    summary["status"] = np.where(summary["pass"], "PASS", "FAIL")
    summary = summary[["check_id", "status", "observed", "expected"]]
    validation_path = run_dir / "qa" / "independent_validation_summary.csv"
    summary.to_csv(validation_path, index=False)
    if summary["status"].ne("PASS").any():
        raise RuntimeError("independent validation failed\n" + summary[summary["status"].ne("PASS")].to_string(index=False))

    if args.promote:
        pointer = {
            "run_id": args.run_id,
            "relative_path": f"run_{args.run_id}",
            "qa_status": "PASS",
            "run_manifest_sha256": sha256_file(manifest_path),
            "independent_validation_sha256": sha256_file(validation_path),
            "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        pointer_path = OUTPUT_ROOT / "canonical_run.json"
        pointer_path.write_text(
            json.dumps(pointer, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"Canonical pointer: {pointer_path}")
    print(
        f"Independent validation: {int(summary['status'].eq('PASS').sum())} PASS / "
        f"{int(summary['status'].eq('FAIL').sum())} FAIL"
    )


if __name__ == "__main__":
    main()
