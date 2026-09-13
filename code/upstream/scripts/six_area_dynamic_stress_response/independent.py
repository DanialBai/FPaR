"""Independent reconstruction checks for the dynamic response package."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

from .config import CORE_COUNT, DISPLAY_SCENARIOS
from .inputs import DynamicInputs, resolve_inputs, sha256_file


def _independent_mixture_cdf(values: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    """Recompute the one/two-component Dagum CDF without production helpers."""
    x = np.asarray(values, dtype=float)
    weights = np.column_stack(
        [frame[f"income_component_{slot}_weight"].to_numpy(float) for slot in (1, 2)]
    )
    shape_a = np.column_stack(
        [frame[f"income_component_{slot}_a"].to_numpy(float) for slot in (1, 2)]
    )
    scale_b = np.column_stack(
        [frame[f"income_component_{slot}_b_gbp"].to_numpy(float) for slot in (1, 2)]
    )
    shape_p = np.column_stack(
        [frame[f"income_component_{slot}_p"].to_numpy(float) for slot in (1, 2)]
    )
    if x.ndim != 1 or len(x) != len(frame):
        raise ValueError("independent Dagum values are not row aligned")
    active = weights > 0.0
    if (
        np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(np.abs(weights.sum(axis=1) - 1.0) > 1e-12)
        or np.any(active & (~np.isfinite(shape_a) | (shape_a <= 2.0)))
        or np.any(active & (~np.isfinite(scale_b) | (scale_b <= 0.0)))
        or np.any(active & (~np.isfinite(shape_p) | (shape_p <= 0.0)))
    ):
        raise ValueError("invalid independent Dagum component contract")
    result = np.zeros(len(x), dtype=float)
    positive = x > 0.0
    safe_a = np.where(active, shape_a, 3.0)
    safe_b = np.where(active, scale_b, 1.0)
    safe_p = np.where(active, shape_p, 1.0)
    if positive.any():
        logits = safe_a[positive] * (
            np.log(x[positive, None]) - np.log(safe_b[positive])
        )
        component_cdf = np.power(expit(logits), safe_p[positive])
        result[positive] = np.sum(weights[positive] * component_cdf, axis=1)
    return np.clip(result, 0.0, 1.0)


def _check(
    check_id: str,
    condition: bool,
    observed: object,
    expected: object,
    *,
    tolerance: object = "exact",
    message: str = "",
) -> dict[str, object]:
    return {
        "check_id": check_id,
        "status": "PASS" if bool(condition) else "FAIL",
        "observed": observed,
        "expected": expected,
        "tolerance": tolerance,
        "message": message,
    }


def validate_independently(
    run_dir: Path,
    *,
    inputs: DynamicInputs | None = None,
    require_manifest: bool = False,
) -> pd.DataFrame:
    """Re-read canonical facts and independently recover headline claims."""
    run_dir = Path(run_dir).resolve()
    inputs = inputs or resolve_inputs()
    headline = pd.read_csv(run_dir / "analytical/headline_summary.csv").iloc[0]
    rank = pd.read_csv(run_dir / "analytical/rank_persistence.csv")
    unit = pd.read_csv(run_dir / "analytical/unit_price_response_by_group.csv")

    scenario = pd.read_parquet(
        inputs.paths["scenario"],
        columns=["property_id", "scenario_id", "scenario_burden_P90"],
        filters=[("scenario_id", "in", ["S0", "S1", "S2", "S3"])],
    )
    burden = scenario.pivot(index="property_id", columns="scenario_id", values="scenario_burden_P90")
    burden = burden.reindex(columns=["S0", "S1", "S2", "S3"]).sort_index()
    values = burden.to_numpy(float)
    crossed = values >= 0.10
    any_cross = crossed.any(axis=1)
    first = crossed.argmax(axis=1)
    independent_counts = {
        "already_at_or_above_10_at_s0": int((any_cross & (first == 0)).sum()),
        "first_crossing_at_s1": int((any_cross & (first == 1)).sum()),
        "first_crossing_at_s2": int((any_cross & (first == 2)).sum()),
        "first_crossing_at_s3": int((any_cross & (first == 3)).sum()),
        "below_threshold_through_s3": int((~any_cross).sum()),
    }
    below = values[:, 0] < 0.10
    below_cross_s3 = int((below & (values[:, 3] >= 0.10)).sum())
    rho = float(spearmanr(values[:, 0], values[:, 3]).statistic)

    hidden = pd.read_parquet(
        inputs.paths["hidden_lsoa"],
        columns=["high_future_risk", "hidden_fuel_price_exposure_broad", "hidden_fuel_price_exposure_strict"],
    )
    hidden_counts = {
        "high_fpar_lsoa_count": int(hidden["high_future_risk"].sum()),
        "high_fpar_outside_high_official_fp_lsoa_count": int(hidden["hidden_fuel_price_exposure_broad"].sum()),
    }

    risk = pd.read_parquet(
        inputs.paths["risk"],
        columns=[
            "property_id",
            "income_q10",
            "income_component_1_weight",
            "income_component_1_a",
            "income_component_1_b_gbp",
            "income_component_1_p",
            "income_component_2_weight",
            "income_component_2_a",
            "income_component_2_b_gbp",
            "income_component_2_p",
            "price_geography",
            "income_anchor",
            "payment_method",
        ],
        filters=[
            ("price_geography", "==", "actual_region"),
            ("income_anchor", "==", "msoa_mean"),
            ("payment_method", "==", "Direct Debit"),
        ],
    ).sort_values("property_id", kind="mergesort")
    cost = pd.read_parquet(
        inputs.paths["baseline_cost"],
        columns=["property_id", "structural_required_cost_index_s0", "core_scenario_eligible"],
        filters=[("core_scenario_eligible", "==", True)],
    ).sort_values("property_id", kind="mergesort")
    if not risk["property_id"].reset_index(drop=True).equals(cost["property_id"].reset_index(drop=True)):
        raise ValueError("independent property alignment failed")
    c10 = cost["structural_required_cost_index_s0"].to_numpy(float) * 1.10
    q10 = risk["income_q10"].to_numpy(float)
    probability10 = _independent_mixture_cdf(c10 / 0.10, risk)
    independent_plus10 = {
        "mean_burden_p90": float(np.mean(c10 / q10)),
        "mean_threshold_probability": float(np.mean(probability10)),
        "share_property_p90_ge_10": float(np.mean(c10 / q10 >= 0.10)),
        "mean_agar_p90_gbp": float(np.mean(np.maximum(0, c10 - 0.10 * q10))),
    }
    published_plus10 = unit.query(
        "perturbation_id == 'combined_supported_unit_prices' and unit_price_increase_percent == 10 and group_dimension == 'all_core'"
    ).iloc[0]

    checks: list[dict[str, object]] = []
    checks.append(_check("independent_core_count", len(burden) == CORE_COUNT, len(burden), CORE_COUNT))
    for column, expected in independent_counts.items():
        observed = int(headline[column])
        checks.append(_check(f"independent_{column}", observed == expected, observed, expected))
    observed_below_cross = int(headline["baseline_below_10_crossing_by_s3_count"])
    checks.append(
        _check(
            "independent_baseline_below_10_crossing_by_s3",
            observed_below_cross == below_cross_s3,
            observed_below_cross,
            below_cross_s3,
        )
    )
    checks.append(
        _check(
            "independent_s0_s3_spearman",
            abs(float(headline["s0_s3_spearman_rho"]) - rho) < 1e-12,
            float(headline["s0_s3_spearman_rho"]),
            rho,
            tolerance="1e-12",
        )
    )
    published_rank_rho = float(rank.loc[rank["target_metric"].eq("S3"), "spearman_rho"].iloc[0])
    checks.append(
        _check(
            "independent_rank_table_s0_s3_spearman",
            abs(published_rank_rho - rho) < 1e-12,
            published_rank_rho,
            rho,
            tolerance="1e-12",
        )
    )
    for column, expected in hidden_counts.items():
        observed = int(headline[column])
        checks.append(_check(f"independent_{column}", observed == expected, observed, expected))
    for metric, expected in independent_plus10.items():
        observed = float(published_plus10[metric])
        checks.append(
            _check(
                f"independent_combined_unit_plus10_{metric}",
                abs(observed - expected) < 1e-11,
                observed,
                expected,
                tolerance="1e-11",
            )
        )
    pair_ok = True
    pair_count = 0
    for csv_path in sorted((run_dir / "analytical").glob("*.csv")):
        parquet_path = csv_path.with_suffix(".parquet")
        if not parquet_path.exists():
            pair_ok = False
            continue
        csv_frame = pd.read_csv(csv_path)
        parquet_frame = pd.read_parquet(parquet_path)
        pair_count += 1
        if list(csv_frame.columns) != list(parquet_frame.columns) or len(csv_frame) != len(parquet_frame):
            pair_ok = False
    checks.append(_check("independent_csv_parquet_shapes", pair_ok and pair_count == 13, pair_count, 13))

    manifest_path = run_dir / "qa/run_manifest.json"
    if require_manifest:
        manifest_ok = manifest_path.exists()
        checks.append(_check("independent_manifest_present", manifest_ok, manifest_ok, True))
        if manifest_ok:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            hashes_ok = all(
                (run_dir / relative).exists()
                and sha256_file(run_dir / relative) == metadata["sha256"]
                for relative, metadata in manifest["outputs"].items()
            )
            checks.append(_check("independent_manifest_output_hashes", hashes_ok, hashes_ok, True))
    return pd.DataFrame(checks)
