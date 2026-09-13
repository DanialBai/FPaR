"""Calculation-independent checks for the parametric response extension."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

from .config import CORE_COUNT, PUBLIC_ARTIFACTS
from .inputs import ParametricInputs, load_inputs, resolve_inputs, sha256_file


def _check(
    check_id: str, condition: bool, observed: object, expected: object,
    *, tolerance: object = "exact",
) -> dict[str, object]:
    return {
        "check_id": check_id,
        "status": "PASS" if bool(condition) else "FAIL",
        "observed": observed, "expected": expected, "tolerance": tolerance,
    }


def _independent_income_cdf(
    values: np.ndarray, income: pd.DataFrame
) -> np.ndarray:
    """Evaluate the Dagum mixture independently of production helpers."""
    x = np.asarray(values, dtype=float)
    component_weight = np.column_stack(
        [income[f"income_component_{slot}_weight"].to_numpy(float) for slot in (1, 2)]
    )
    shape_a = np.column_stack(
        [income[f"income_component_{slot}_a"].to_numpy(float) for slot in (1, 2)]
    )
    scale_b = np.column_stack(
        [income[f"income_component_{slot}_b_gbp"].to_numpy(float) for slot in (1, 2)]
    )
    shape_p = np.column_stack(
        [income[f"income_component_{slot}_p"].to_numpy(float) for slot in (1, 2)]
    )
    active = component_weight > 0.0
    if (
        x.ndim != 1
        or len(x) != len(income)
        or np.any(~np.isfinite(component_weight))
        or np.any(component_weight < 0.0)
        or np.any(np.abs(component_weight.sum(axis=1) - 1.0) > 1e-12)
        or np.any(active & (~np.isfinite(shape_a) | (shape_a <= 2.0)))
        or np.any(active & (~np.isfinite(scale_b) | (scale_b <= 0.0)))
        or np.any(active & (~np.isfinite(shape_p) | (shape_p <= 0.0)))
    ):
        raise ValueError("invalid independent Dagum mixture contract")
    result = np.zeros(len(x), dtype=float)
    positive = x > 0.0
    if positive.any():
        safe_a = np.where(active, shape_a, 3.0)
        safe_b = np.where(active, scale_b, 1.0)
        safe_p = np.where(active, shape_p, 1.0)
        logits = safe_a[positive] * (
            np.log(x[positive, None]) - np.log(safe_b[positive])
        )
        result[positive] = np.sum(
            component_weight[positive] * np.power(expit(logits), safe_p[positive]),
            axis=1,
        )
    return np.clip(result, 0.0, 1.0)


def _direct_metrics(
    cost: np.ndarray, q10: np.ndarray, income: pd.DataFrame
) -> dict[str, float]:
    burden = cost / q10
    probability = _independent_income_cdf(cost / 0.10, income)
    return {
        "mean_burden_p90": float(np.mean(burden)),
        "mean_threshold_probability": float(np.mean(probability)),
        "share_property_p90_ge_10": float(np.mean(burden >= 0.10)),
        "mean_agar_p90_gbp": float(np.mean(np.maximum(0, cost - 0.10 * q10))),
    }


def _jaccard(left: pd.Series, right: pd.Series) -> float:
    valid = left.notna() & right.notna()
    a = left.loc[valid].astype(bool).to_numpy()
    b = right.loc[valid].astype(bool).to_numpy()
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def _aligned_base(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    risk = data["risk"].sort_values("property_id", kind="mergesort")
    baseline = data["baseline"].loc[
        :, ["property_id", "structural_required_cost_index_s0"]
    ]
    weights = data["weights"]
    base = risk.merge(baseline, on="property_id", validate="one_to_one")
    base = base.merge(weights, on="property_id", validate="one_to_one")
    base = base.sort_values("property_id", kind="mergesort").reset_index(drop=True)
    scenario = data["scenario"].pivot(
        index="property_id", columns="scenario_id",
        values="scenario_structural_required_cost_index",
    ).reindex(index=base["property_id"], columns=["S1", "S2", "S3"])
    return base, scenario


def _independent_s3_classification(
    base: pd.DataFrame, scenario: pd.DataFrame, hidden: pd.DataFrame
) -> pd.DataFrame:
    lsoa_mean = (
        pd.DataFrame({
            "lsoa21cd": base["lsoa21cd"].to_numpy(),
            "risk": scenario["S3"].to_numpy(float)
                / base["income_q10"].to_numpy(float),
        }).groupby("lsoa21cd", as_index=False)["risk"].mean()
    )
    columns = [
        "lsoa21cd", "ladcd", "official_fuel_poverty_rate_2024",
        "hidden_exposure_assessability_status", "high_future_risk",
        "hidden_fuel_price_exposure_broad", "hidden_fuel_price_exposure_strict",
        "mean_property_FPaR_P90_core_eligible",
    ]
    result = hidden.loc[:, columns].merge(
        lsoa_mean, on="lsoa21cd", how="left", validate="one_to_one"
    )
    result["s3_high"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result["s3_broad"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result["s3_strict"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    assessable = result["hidden_exposure_assessability_status"].ne(
        "hidden_exposure_not_assessable"
    )
    for _, index in result.loc[assessable].groupby("ladcd").groups.items():
        risk = result.loc[index, "risk"].to_numpy(float)
        fp = result.loc[
            index, "official_fuel_poverty_rate_2024"
        ].to_numpy(float)
        risk_p75 = float(np.quantile(risk, 0.75, method="linear"))
        fp_p25 = float(np.quantile(fp, 0.25, method="linear"))
        fp_p75 = float(np.quantile(fp, 0.75, method="linear"))
        high = risk >= risk_p75
        result.loc[index, "s3_high"] = high
        result.loc[index, "s3_broad"] = high & (fp < fp_p75)
        result.loc[index, "s3_strict"] = high & (fp <= fp_p25)
    return result


def validate_independently(
    run_dir: Path, *, inputs: ParametricInputs | None = None,
    require_manifest: bool = False,
) -> pd.DataFrame:
    run_dir = Path(run_dir).resolve()
    inputs = inputs or resolve_inputs()
    data = load_inputs(inputs)
    base, scenario = _aligned_base(data)
    surface = pd.read_csv(
        run_dir / "analytical/parametric_price_response_surface.csv"
    )
    benchmark = pd.read_csv(
        run_dir / "analytical/proportional_invariance_benchmark.csv"
    )
    critical = pd.read_csv(
        run_dir / "analytical/lsoa_structural_critical_multipliers.csv"
    )
    coordinates = pd.read_csv(
        run_dir / "analytical/historical_price_state_coordinates.csv"
    )
    weight_summary = pd.read_csv(
        run_dir / "analytical/fpar_weight_sensitivity_summary.csv"
    )
    checks = [
        _check("independent_core_count", len(base) == CORE_COUNT,
               len(base), CORE_COUNT),
    ]
    c0 = base["structural_required_cost_index_s0"].to_numpy(float)
    wg = base["weight_mains_gas"].to_numpy(float)
    we = base["weight_electricity"].to_numpy(float)
    meters = (
        base["gas_meter_exposure_flag"].astype(int).to_numpy()
        + base["electricity_meter_exposure_flag"].astype(int).to_numpy()
    )
    q10 = base["income_q10"].to_numpy(float)
    selections = [
        ("all_core", "All core", 1.0, 1.0, 0.0),
        ("all_core", "All core", 4.5, 3.0, 0.0),
        ("lad", "Westminster", 2.0, 2.0, 100.0),
    ]
    for dimension, level, gas, electricity, standing in selections:
        mask = (
            np.ones(len(base), dtype=bool) if dimension == "all_core"
            else base["ladnm"].eq(level).to_numpy()
        )
        cost = (
            c0 * (1.0 + wg * (gas - 1.0) + we * (electricity - 1.0))
            + standing * meters
        )
        expected = _direct_metrics(
            cost[mask], q10[mask], base.loc[mask]
        )
        row = surface.loc[
            surface["scope_dimension"].eq(dimension)
            & surface["scope_level"].eq(level)
            & surface["gas_unit_price_multiplier"].eq(gas)
            & surface["electricity_unit_price_multiplier"].eq(electricity)
            & surface[
                "annual_standing_increment_per_active_meter_gbp"
            ].eq(standing)
        ].iloc[0]
        point = f"{dimension}_{level}_{gas}_{electricity}_{standing}"
        for metric, value in expected.items():
            observed = float(row[metric])
            checks.append(_check(
                f"independent_surface_{point}_{metric}",
                abs(observed - value) < 2e-11, observed, value,
                tolerance="2e-11",
            ))

    proportional = benchmark.loc[
        benchmark["scope_dimension"].eq("all_core")
        & benchmark["common_unit_price_multiplier"].eq(2.0)
    ].iloc[0]
    expected_proportional = _direct_metrics(c0 * 2.0, q10, base)
    for metric, value in expected_proportional.items():
        observed = float(proportional[metric])
        checks.append(_check(
            f"independent_proportional_2x_{metric}",
            abs(observed - value) < 2e-11, observed, value,
            tolerance="2e-11",
        ))

    critical_row = critical.sort_values(
        "lsoa21cd", kind="mergesort"
    ).iloc[0]
    lsoa_mask = base["lsoa21cd"].eq(critical_row["lsoa21cd"]).to_numpy()
    b0 = c0[lsoa_mask] / q10[lsoa_mask]
    gap = 0.10 - float(np.mean(b0))
    independent_critical = {
        "combined_critical_multiplier": 0.10 / float(np.mean(b0)),
        "gas_critical_multiplier":
            1.0 + gap / float(np.mean(b0 * wg[lsoa_mask])),
        "electricity_critical_multiplier":
            1.0 + gap / float(np.mean(b0 * we[lsoa_mask])),
    }
    for metric, value in independent_critical.items():
        observed = float(critical_row[metric])
        checks.append(_check(
            f"independent_first_lsoa_{metric}",
            abs(observed - value) < 2e-12, observed, value,
            tolerance="2e-12",
        ))

    classified = _independent_s3_classification(
        base, scenario, data["hidden"]
    )
    published_s3 = weight_summary.loc[
        weight_summary["scenario_weight_scheme"].eq("S3_only")
    ].iloc[0]
    s3_counts = {
        "high_future_risk_lsoa_count": int(classified["s3_high"].sum()),
        "broad_hidden_lsoa_count": int(classified["s3_broad"].sum()),
        "strict_hidden_lsoa_count": int(classified["s3_strict"].sum()),
    }
    for metric, value in s3_counts.items():
        observed = int(published_s3[metric])
        checks.append(_check(
            f"independent_s3_only_{metric}",
            observed == value, observed, value,
        ))
    assessable = (
        classified["high_future_risk"].notna()
        & classified["s3_high"].notna()
    )
    rho = float(spearmanr(
        classified.loc[
            assessable, "mean_property_FPaR_P90_core_eligible"
        ],
        classified.loc[assessable, "risk"],
    ).statistic)
    overlap = {
        "lsoa_fpar_spearman_vs_equal": rho,
        "high_future_risk_jaccard_vs_equal": _jaccard(
            classified["high_future_risk"], classified["s3_high"]
        ),
        "broad_hidden_jaccard_vs_equal": _jaccard(
            classified["hidden_fuel_price_exposure_broad"],
            classified["s3_broad"],
        ),
        "strict_hidden_jaccard_vs_equal": _jaccard(
            classified["hidden_fuel_price_exposure_strict"],
            classified["s3_strict"],
        ),
    }
    for metric, value in overlap.items():
        observed = float(published_s3[metric])
        checks.append(_check(
            f"independent_s3_only_{metric}",
            abs(observed - value) < 2e-12, observed, value,
            tolerance="2e-12",
        ))

    common = data["common_price"].loc[
        data["common_price"]["row_role"].eq("common_reference")
        & data["common_price"]["payment_method"].eq("Direct Debit")
        & data["common_price"]["scenario_id"].isin(["S0", "S3"]),
        ["scenario_id", "fuel", "unit_rate_p_per_kwh_inc_vat"],
    ].pivot(
        index="scenario_id", columns="fuel",
        values="unit_rate_p_per_kwh_inc_vat",
    )
    expected_gas = float(common.loc["S3", "gas"] / common.loc["S0", "gas"])
    expected_electricity = float(
        common.loc["S3", "electricity"] / common.loc["S0", "electricity"]
    )
    published_coordinate = coordinates.loc[
        coordinates["coordinate_scope"].eq(
            "six-LAD equal-weight common reference"
        ) & coordinates["scenario_id"].eq("S3")
    ].iloc[0]
    for metric, value in {
        "gas_unit_price_multiplier": expected_gas,
        "electricity_unit_price_multiplier": expected_electricity,
    }.items():
        observed = float(published_coordinate[metric])
        checks.append(_check(
            f"independent_common_s3_{metric}",
            abs(observed - value) < 2e-12, observed, value,
            tolerance="2e-12",
        ))

    pair_ok = True
    pair_count = 0
    for name in PUBLIC_ARTIFACTS:
        csv_path = run_dir / "analytical" / f"{name}.csv"
        parquet_path = run_dir / "analytical" / f"{name}.parquet"
        if not csv_path.exists() or not parquet_path.exists():
            pair_ok = False
            continue
        csv_frame = pd.read_csv(csv_path)
        parquet_frame = pd.read_parquet(parquet_path)
        pair_count += 1
        if (
            list(csv_frame.columns) != list(parquet_frame.columns)
            or len(csv_frame) != len(parquet_frame)
        ):
            pair_ok = False
    checks.append(_check(
        "independent_csv_parquet_shapes",
        pair_ok and pair_count == len(PUBLIC_ARTIFACTS),
        pair_count, len(PUBLIC_ARTIFACTS),
    ))
    manifest_path = run_dir / "qa/run_manifest.json"
    if require_manifest:
        manifest_ok = manifest_path.exists()
        checks.append(_check(
            "independent_manifest_present", manifest_ok, manifest_ok, True
        ))
        if manifest_ok:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            hashes_ok = all(
                (run_dir / relative).exists()
                and sha256_file(run_dir / relative) == metadata["sha256"]
                for relative, metadata in manifest["outputs"].items()
            )
            checks.append(_check(
                "independent_manifest_output_hashes",
                hashes_ok, hashes_ok, True,
            ))
    return pd.DataFrame(checks)
