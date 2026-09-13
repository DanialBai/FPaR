"""Calculation-independent validation for the versioned MQD income layer."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import betaln, expit


ANCHORS = {
    "msoa_mean": "msoa_income_mean",
    "msoa_upper": "msoa_income_upper",
    "msoa_lower": "msoa_income_lower",
}
QUANTILES = (0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90)


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cdf(value: np.ndarray, a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    x = np.asarray(value, dtype=float)
    safe = np.where(x > 0.0, x, 1.0)
    result = np.power(expit(a * (np.log(safe) - np.log(b))), p)
    return np.where(x > 0.0, result, 0.0)


def _mixture_cdf(value: np.ndarray, weight: np.ndarray, a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    x = np.asarray(value, dtype=float)
    component = _cdf(x[:, None], a, b, p)
    return np.sum(weight * component, axis=1)


def _quantile(probability: float, weight: np.ndarray, a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    u = float(probability)
    component_q = b * np.exp(-np.log(np.expm1(-math.log(u) / p)) / a)
    upper = np.max(np.where(weight > 0.0, component_q, 0.0), axis=1)
    lower = np.zeros(len(weight), dtype=float)
    for _ in range(180):
        midpoint = lower + (upper - lower) / 2.0
        move_upper = _mixture_cdf(midpoint, weight, a, b, p) >= u
        upper[move_upper] = midpoint[move_upper]
        lower[~move_upper] = midpoint[~move_upper]
    return upper


def _component_arrays(lsoa: pd.DataFrame, anchor: str):
    prefix = f"income_dist_{anchor}_"
    weight = lsoa[[f"{prefix}component_1_weight", f"{prefix}component_2_weight"]].to_numpy(float)
    active = weight > 0.0
    a = lsoa[[f"{prefix}component_1_a", f"{prefix}component_2_a"]].to_numpy(float)
    b = lsoa[[f"{prefix}component_1_b_gbp", f"{prefix}component_2_b_gbp"]].to_numpy(float)
    p = lsoa[[f"{prefix}component_1_p", f"{prefix}component_2_p"]].to_numpy(float)
    return weight, np.where(active, a, 3.0), np.where(active, b, 1.0), np.where(active, p, 1.0)


def validate_run(run_dir: Path, *, verify_manifest: bool = True) -> pd.DataFrame:
    run = Path(run_dir)
    checks: list[dict[str, object]] = []
    def add(check_id: str, passed: bool, observed, expected, detail: str) -> None:
        checks.append({"check_id": check_id, "status": "PASS" if passed else "FAIL", "observed": str(observed), "expected": str(expected), "detail": detail})

    lsoa_csv = pd.read_csv(run / "analytical" / "lsoa_income_context.csv", dtype={"lsoa21cd": "string", "msoa21cd": "string", "ladcd": "string"})
    lsoa = pd.read_parquet(run / "analytical" / "lsoa_income_context.parquet")
    components_csv = pd.read_csv(run / "analytical" / "lsoa_income_distribution_components.csv", dtype={"lsoa21cd": "string", "msoa21cd": "string", "ladcd": "string"})
    components = pd.read_parquet(run / "analytical" / "lsoa_income_distribution_components.parquet")
    bridge = pd.read_parquet(run / "analytical" / "property_income_context_bridge.parquet")
    add("csv_parquet_lsoa", _frames_equal(lsoa_csv, lsoa), lsoa_csv.shape, lsoa.shape, "LSOA CSV and Parquet values agree.")
    add("csv_parquet_components", _frames_equal(components_csv, components), components_csv.shape, components.shape, "Component CSV and Parquet values agree.")
    add("geography_counts", (len(lsoa), lsoa["msoa21cd"].nunique(), lsoa["ladcd"].nunique()) == (1781, 362, 6), (len(lsoa), lsoa["msoa21cd"].nunique(), lsoa["ladcd"].nunique()), (1781, 362, 6), "Complete six-area target geography.")
    add("bridge_count_and_keys", len(bridge) == 1_033_255 and bridge["property_id"].is_unique, (len(bridge), bridge["property_id"].nunique()), (1_033_255, 1_033_255), "The accepted property bridge is preserved.")
    add("bridge_pinned_hash", _sha256(run / "analytical" / "property_income_context_bridge.parquet") == "1b354f6ac3ff94c0b2921993ecad9361494b4e37f2459aaeb9cd4362f3f8a776", _sha256(run / "analytical" / "property_income_context_bridge.parquet"), "1b354f6a...", "Property bridge is byte-identical to v1.")
    add("component_cardinality", len(components) == 5_379 and components.groupby(["lsoa21cd", "income_anchor"]).size().between(1, 2).all(), len(components), 5_379, "Every anchor has one or two explicit Dagum components.")
    add("merged_target_count", lsoa["income_dist_msoa_mean_component_count"].eq(2).sum() == 12, int(lsoa["income_dist_msoa_mean_component_count"].eq(2).sum()), 12, "All twelve official merged targets retain a mixture.")
    add("family_contract", all(set(lsoa[f"income_dist_{anchor}_distribution_family"].astype(str)) == {"dagum"} for anchor in ANCHORS), "dagum", "dagum", "No pseudo-lognormal representation is present.")

    for anchor, anchor_column in ANCHORS.items():
        prefix = f"income_dist_{anchor}_"
        weight, a, b, p = _component_arrays(lsoa, anchor)
        active = weight > 0.0
        parameters_ok = bool(
            np.allclose(weight.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
            and np.all(a[active] > 2.0)
            and np.all(b[active] > 0.0)
            and np.all(p[active] > 0.0)
        )
        add(f"{anchor}_parameters", parameters_ok, parameters_ok, True, "Weights and finite-variance Dagum parameters are valid.")
        means = np.exp(np.log(b) + betaln(p + 1.0 / a, 1.0 - 1.0 / a) - betaln(p, 1.0))
        reconstructed_mean = np.sum(weight * means, axis=1)
        mean_error = float(np.max(np.abs(reconstructed_mean - lsoa[f"{prefix}mean_income"].to_numpy(float))))
        add(f"{anchor}_mean_reconstruction", mean_error <= 1e-7, mean_error, "<=1e-7", "Stored LSOA means reconstruct from component moments.")
        maximum_quantile_error = 0.0
        for probability in QUANTILES:
            expected = _quantile(probability, weight, a, b, p)
            observed = lsoa[f"{prefix}q{int(probability*100):02d}"].to_numpy(float)
            maximum_quantile_error = max(maximum_quantile_error, float(np.max(np.abs(expected - observed))))
        add(f"{anchor}_quantile_reconstruction", maximum_quantile_error <= 1e-6, maximum_quantile_error, "<=1e-6", "All stored quantiles reconstruct from the explicit mixture CDF.")
        weighted = lsoa.groupby("msoa21cd", sort=False).apply(
            lambda x: np.average(x[f"{prefix}mean_income"], weights=x["fuel_poverty_households"]),
            include_groups=False,
        )
        official = lsoa.groupby("msoa21cd", sort=False)[anchor_column].first()
        calibration_error = float(np.max(np.abs(weighted.to_numpy(float) - official.to_numpy(float))))
        add(f"{anchor}_official_mean", calibration_error <= 1e-8, calibration_error, "<=1e-8", "MSOA household-weighted mean equals the official anchor.")

    source_summary = json.loads((run / "audit" / "run_summary.json").read_text(encoding="utf-8"))
    source_validation = json.loads((run / "audit" / "independent_validation_summary.json").read_text(encoding="utf-8"))
    add("source_mqd_validation", source_validation.get("status") == "PASS" and source_validation.get("fail_count") == 0, source_validation, "PASS / 0 FAIL", "The isolated MQD source run passed independent validation.")
    add("source_fit_counts", source_summary.get("source_lsoa11_fit_count") == 1744 and source_summary.get("target_lsoa21_count") == 1781, (source_summary.get("source_lsoa11_fit_count"), source_summary.get("target_lsoa21_count")), (1744, 1781), "Source and target counts match the locked conversion.")
    add("no_lognormal_fields", not any(column.endswith(("_mu", "_sigma")) for column in lsoa.columns), [column for column in lsoa if column.endswith(("_mu", "_sigma"))], [], "No lognormal parameter aliases are published.")

    if verify_manifest:
        manifest_path = run / "manifest" / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = []
        for relative, expected in manifest.get("output_sha256", {}).items():
            path = run / relative
            if not path.is_file() or _sha256(path) != expected:
                mismatches.append(relative)
        add("manifest_hashes", not mismatches, mismatches, [], "Every manifest-managed artifact rehashes exactly.")
    return pd.DataFrame(checks)


def _frames_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=False, rtol=1e-11, atol=1e-8)
        return True
    except AssertionError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    checks = validate_run(args.run)
    summary = {"status": "PASS" if not checks["status"].eq("FAIL").any() else "FAIL", "pass_count": int(checks["status"].eq("PASS").sum()), "fail_count": int(checks["status"].eq("FAIL").sum())}
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] != "PASS":
        print(checks.loc[checks["status"].eq("FAIL")].to_string(index=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
