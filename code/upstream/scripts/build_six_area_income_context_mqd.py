"""Build or promote a versioned six-area MQD/Dagum income-context run.

The build consumes the calculation-independent MQD candidate, preserves all
non-income fields from the accepted v1 context, and publishes a new explicit
finite-mixture contract. Candidate construction never changes a canonical
pointer; promotion is a separate, validation-gated action.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import uuid

import numpy as np
import pandas as pd
from scipy.special import betaln

from income_distribution_mqd import component_arrays, mixture_quantile
from six_area_income_context_mqd_validation import validate_run


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTEXT_RUN = (
    REPO_ROOT / "outputs" / "six_area_income_context_v1" / "run_20260724_02"
)
DEFAULT_MQD_RUN = (
    REPO_ROOT
    / "scratch"
    / "mqd_independent_v1"
    / "results"
    / "run_20260904_full_coverage_02"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "six_area_income_context_v2"
RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
ANCHORS = {
    "msoa_mean": "msoa_income_mean",
    "msoa_upper": "msoa_income_upper",
    "msoa_lower": "msoa_income_lower",
}
QUANTILES = (0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90)
EXPECTED_HASHES = {
    "v1_lsoa_context": "0c71ac7b9c1aad2063aeed607e09f1fe614b5547ed6329a5248177ef657356b3",
    "v1_property_bridge": "1b354f6ac3ff94c0b2921993ecad9361494b4e37f2459aaeb9cd4362f3f8a776",
    "mqd_targets": "b523e08c231937fdf41dcdccaed4c2673826505865fbd94bbede8d4f8dd83435",
    "mqd_components": "32f14b36c934ed46f96e1ea189d63efb2568f4fb58724bec935f0c6d8d4fef88",
    "mqd_validation": "c8016c3ae8aedb980439eaf005c3713311593460a20e090d81e98bde1f587a81",
    "mqd_run_summary": "a78f22336cecabea249d50e0473aac9ef7930ebd32b57d4c8f381be285c7c090",
}


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _verify(path: Path, expected: str, source_id: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing or unsafe input for {source_id}: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"hash mismatch for {source_id}: {observed} != {expected}")


def _dagum_mean(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.exp(np.log(b) + betaln(p + 1.0 / a, 1.0 - 1.0 / a) - betaln(p, 1.0))


def _input_paths(context_run: Path, mqd_run: Path) -> dict[str, Path]:
    return {
        "v1_lsoa_context": context_run / "analytical" / "lsoa_income_context.parquet",
        "v1_property_bridge": context_run / "analytical" / "property_income_context_bridge.parquet",
        "mqd_targets": mqd_run / "lsoa21_income_distributions.csv",
        "mqd_components": mqd_run / "lsoa21_distribution_components.csv",
        "mqd_validation": mqd_run / "independent_validation_summary.json",
        "mqd_run_summary": mqd_run / "run_summary.json",
    }


def _validate_inputs(context_run: Path, mqd_run: Path) -> dict[str, Path]:
    paths = _input_paths(context_run, mqd_run)
    for source_id, expected in EXPECTED_HASHES.items():
        _verify(paths[source_id], expected, source_id)
    pointer = json.loads((context_run.parent / "canonical_run.json").read_text(encoding="utf-8"))
    if pointer.get("relative_path") != context_run.name:
        raise ValueError("accepted v1 context pointer does not target the pinned run")
    validation = json.loads(paths["mqd_validation"].read_text(encoding="utf-8"))
    if validation.get("status") != "PASS" or validation.get("fail_count") != 0:
        raise ValueError("MQD candidate did not pass its independent validation")
    return paths


def _flatten_components(
    lsoa: pd.DataFrame, components: pd.DataFrame, anchor: str, ratio: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scale_by_lsoa = ratio.to_dict()
    long = components.copy()
    long["income_anchor"] = anchor
    long["component_index"] = long.groupby("lsoa21cd", sort=False).cumcount() + 1
    long["param_b_gbp"] = (
        pd.to_numeric(long["calibrated_param_b_gbp"], errors="raise")
        * long["lsoa21cd"].map(scale_by_lsoa).to_numpy(float)
    )
    long["component_mean_gbp"] = (
        pd.to_numeric(long["calibrated_component_mean_gbp"], errors="raise")
        * long["lsoa21cd"].map(scale_by_lsoa).to_numpy(float)
    )
    keep = [
        "lsoa21cd", "msoa21cd", "ladcd", "ladnm", "income_anchor",
        "component_index", "component_weight", "param_a", "param_b_gbp",
        "param_p", "component_mean_gbp", "source_lsoa11cd",
        "variance_constraint_binding", "lsoa_mape_pct",
    ]
    long = long.loc[:, keep].sort_values(
        ["lsoa21cd", "income_anchor", "component_index"], kind="mergesort"
    ).reset_index(drop=True)

    wide = lsoa.loc[:, ["lsoa21cd"]].copy()
    prefix = f"income_dist_{anchor}_"
    for slot in (1, 2):
        selected = long.loc[long["component_index"].eq(slot)].set_index("lsoa21cd")
        for source, field in (
            ("component_weight", "weight"),
            ("param_a", "a"),
            ("param_b_gbp", "b_gbp"),
            ("param_p", "p"),
        ):
            wide[f"{prefix}component_{slot}_{field}"] = wide["lsoa21cd"].map(selected[source])
    wide[f"{prefix}component_2_weight"] = wide[f"{prefix}component_2_weight"].fillna(0.0)
    return wide, long


def _build_tables(context: pd.DataFrame, targets: pd.DataFrame, components: pd.DataFrame):
    if len(context) != 1_781 or len(targets) != 1_781:
        raise ValueError("the income contract requires exactly 1,781 LSOAs")
    if set(context["lsoa21cd"].astype(str)) != set(targets["lsoa21cd"].astype(str)):
        raise ValueError("v1 context and MQD candidate have different LSOA sets")
    base_columns = [column for column in context.columns if not column.startswith("income_dist_")]
    result = context.loc[:, base_columns].merge(
        targets,
        on=["lsoa21cd", "msoa21cd", "ladcd", "ladnm"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_mqd"),
    )
    if result["distribution_representation"].isna().any():
        raise ValueError("one or more LSOAs lack an MQD distribution")

    all_components: list[pd.DataFrame] = []
    target_columns = [
        "distribution_family", "distribution_representation", "component_count",
        "mean_income", "common_scale_factor", "source_fit_mape_pct_weighted",
        "abis_income_coverage_pct_weighted", "variance_constraint_binding_any",
        "raw_mean_to_fitted_p50_ratio", "mapping_method", "change_indicator",
        *(f"q{int(q * 100):02d}" for q in QUANTILES),
        *(f"component_{slot}_{field}" for slot in (1, 2) for field in ("weight", "a", "b_gbp", "p")),
    ]
    anchor_frames: list[pd.DataFrame] = []
    for anchor, anchor_column in ANCHORS.items():
        ratio = pd.Series(
            result[anchor_column].to_numpy(float) / result["msoa_income_mean_mqd"].to_numpy(float),
            index=result["lsoa21cd"].astype(str),
        )
        flat, long = _flatten_components(result, components, anchor, ratio)
        all_components.append(long)
        attached = result.loc[:, ["lsoa21cd"]].merge(flat, on="lsoa21cd", validate="one_to_one")
        rename_to_runtime = {
            f"income_dist_{anchor}_component_{slot}_{field}": f"income_component_{slot}_{field}"
            for slot in (1, 2)
            for field in ("weight", "a", "b_gbp", "p")
        }
        runtime = attached.rename(columns=rename_to_runtime)
        weights, a, b, p = component_arrays(runtime)
        component_mean = _dagum_mean(a, b, p)
        mean = np.sum(weights * component_mean, axis=1)
        frame = pd.DataFrame({"lsoa21cd": result["lsoa21cd"].astype(str)})
        frame["distribution_family"] = "dagum"
        frame["distribution_representation"] = result["distribution_representation"].astype(str)
        frame["component_count"] = result["source_lsoa11_count"].to_numpy(int)
        frame["mean_income"] = mean
        frame["common_scale_factor"] = (
            result["common_scale_factor"].to_numpy(float) * ratio.to_numpy(float)
        )
        frame["source_fit_mape_pct_weighted"] = result["source_fit_mape_pct_weighted"].to_numpy(float)
        frame["abis_income_coverage_pct_weighted"] = result["abis_income_coverage_pct_weighted"].to_numpy(float)
        frame["variance_constraint_binding_any"] = result["variance_constraint_binding_any"].to_numpy(bool)
        frame["raw_mean_to_fitted_p50_ratio"] = result["raw_mean_to_p50_ratio"].to_numpy(float)
        frame["mapping_method"] = result["mapping_method"].astype(str)
        frame["change_indicator"] = result["change_indicator"].astype(str)
        for probability in QUANTILES:
            label = f"q{int(probability * 100):02d}"
            frame[label] = mixture_quantile(probability, weights, a, b, p)
        for old, new in rename_to_runtime.items():
            frame[new.removeprefix("income_")] = runtime[new].to_numpy()
        prefix = f"income_dist_{anchor}_"
        frame = frame.rename(columns={column: f"{prefix}{column}" for column in target_columns if column in frame})
        anchor_frames.append(frame)

    clean = result.loc[:, base_columns].copy()
    for frame in anchor_frames:
        clean = clean.merge(frame, on="lsoa21cd", validate="one_to_one")
    long_components = pd.concat(all_components, ignore_index=True).sort_values(
        ["lsoa21cd", "income_anchor", "component_index"], kind="mergesort"
    ).reset_index(drop=True)
    return clean.sort_values("lsoa21cd", kind="mergesort").reset_index(drop=True), long_components


def _qa_checks(lsoa: pd.DataFrame, bridge: pd.DataFrame, components: pd.DataFrame) -> pd.DataFrame:
    checks: list[dict[str, object]] = []
    def add(name: str, passed: bool, observed, expected, detail: str) -> None:
        checks.append({"check_id": name, "status": "PASS" if passed else "FAIL", "observed": str(observed), "expected": str(expected), "detail": detail})

    add("lsoa_count", len(lsoa) == 1_781, len(lsoa), 1_781, "One row per 2021 LSOA.")
    add("msoa_count", lsoa["msoa21cd"].nunique() == 362, lsoa["msoa21cd"].nunique(), 362, "All study MSOAs.")
    add("lad_count", lsoa["ladcd"].nunique() == 6, lsoa["ladcd"].nunique(), 6, "All study LADs.")
    add("property_count", len(bridge) == 1_033_255, len(bridge), 1_033_255, "Property bridge is unchanged.")
    add("property_unique", bridge["property_id"].is_unique, bridge["property_id"].nunique(), len(bridge), "Property IDs remain unique.")
    add("component_rows", len(components) == 5_379, len(components), 5_379, "Three anchors times 1,793 component relations.")
    for anchor, anchor_column in ANCHORS.items():
        prefix = f"income_dist_{anchor}_"
        weights = lsoa[[f"{prefix}component_1_weight", f"{prefix}component_2_weight"]].sum(axis=1)
        add(f"{anchor}_weight_sum", np.allclose(weights, 1.0, rtol=0, atol=1e-12), float(np.max(np.abs(weights - 1.0))), 0.0, "Component weights sum to one.")
        ordered = np.diff(lsoa[[f"{prefix}q{int(q*100):02d}" for q in QUANTILES]].to_numpy(float), axis=1) > 0
        add(f"{anchor}_quantile_order", bool(ordered.all()), bool(ordered.all()), True, "Stored quantiles are strictly ordered.")
        grouped = lsoa.groupby("msoa21cd", sort=False).apply(
            lambda x: np.average(x[f"{prefix}mean_income"], weights=x["fuel_poverty_households"]),
            include_groups=False,
        )
        targets = lsoa.groupby("msoa21cd", sort=False)[anchor_column].first()
        error = float(np.max(np.abs(grouped.to_numpy(float) - targets.to_numpy(float))))
        add(f"{anchor}_msoa_mean_reconciliation", error <= 1e-8, error, "<=1e-8", "Household-weighted LSOA means reproduce the official MSOA anchor.")
    add("no_lognormal_parameters", not any(column.endswith(("_mu", "_sigma")) for column in lsoa), [c for c in lsoa if c.endswith(("_mu", "_sigma"))], [], "The v2 contract does not expose pseudo-lognormal parameters.")
    return pd.DataFrame(checks)


def build_run(run_id: str, context_run: Path, mqd_run: Path, output_root: Path) -> Path:
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("run-id is not filesystem safe")
    paths = _validate_inputs(context_run, mqd_run)
    output_root = output_root.resolve(strict=False)
    output_root.mkdir(parents=True, exist_ok=True)
    final = output_root / f"run_{run_id}"
    if final.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {final}")
    temporary = output_root / f".tmp_run_{run_id}_{uuid.uuid4().hex}"
    temporary.mkdir()
    try:
        for folder in ("analytical", "audit", "manifest", "notes", "qa"):
            (temporary / folder).mkdir()
        context = pd.read_parquet(paths["v1_lsoa_context"])
        bridge = pd.read_parquet(paths["v1_property_bridge"])
        targets = pd.read_csv(paths["mqd_targets"], dtype={"lsoa21cd": "string", "msoa21cd": "string", "ladcd": "string"})
        components = pd.read_csv(paths["mqd_components"], dtype={"lsoa21cd": "string", "msoa21cd": "string", "ladcd": "string", "source_lsoa11cd": "string"})
        lsoa, component_table = _build_tables(context, targets, components)
        lsoa.to_csv(temporary / "analytical" / "lsoa_income_context.csv", index=False)
        lsoa.to_parquet(temporary / "analytical" / "lsoa_income_context.parquet", index=False, compression="zstd")
        component_table.to_csv(temporary / "analytical" / "lsoa_income_distribution_components.csv", index=False)
        component_table.to_parquet(temporary / "analytical" / "lsoa_income_distribution_components.parquet", index=False, compression="zstd")
        shutil.copy2(paths["v1_property_bridge"], temporary / "analytical" / "property_income_context_bridge.parquet")

        audit_names = (
            "lsoa11_mqd_dagum_fits.csv", "lsoa11_quantile_residuals.csv",
            "msoa_common_mean_calibration.csv", "geography_conversion_summary.csv",
            "fit_tail_stability_summary.csv", "ons_crosswalk_six_area_subset.csv",
            "tail_constraint_buffer_sensitivity.csv", "tail_constraint_buffer_sensitivity.json",
            "run_summary.json", "independent_validation.csv", "independent_validation_summary.json",
        )
        for name in audit_names:
            shutil.copy2(mqd_run / name, temporary / "audit" / name)
        checks = _qa_checks(lsoa, bridge, component_table)
        checks.to_csv(temporary / "qa" / "qa_checks.csv", index=False)
        summary = {"status": "PASS" if not checks["status"].eq("FAIL").any() else "FAIL", "pass_count": int(checks["status"].eq("PASS").sum()), "fail_count": int(checks["status"].eq("FAIL").sum())}
        _write_json(temporary / "qa" / "qa_summary.json", summary)
        if summary["status"] != "PASS":
            raise ValueError("income v2 production QA failed")

        independent = validate_run(temporary, verify_manifest=False)
        independent.to_csv(temporary / "qa" / "independent_validation.csv", index=False)
        independent_summary = {
            "status": "PASS" if not independent["status"].eq("FAIL").any() else "FAIL",
            "pass_count": int(independent["status"].eq("PASS").sum()),
            "fail_count": int(independent["status"].eq("FAIL").sum()),
        }
        _write_json(temporary / "qa" / "independent_validation_summary.json", independent_summary)
        if independent_summary["status"] != "PASS":
            raise ValueError("income v2 independent validation failed")

        source_manifest = pd.DataFrame([
            {"source_id": key, "relative_path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"), "byte_size": path.stat().st_size, "sha256": sha256_file(path)}
            for key, path in sorted(paths.items())
        ])
        source_manifest.to_csv(temporary / "manifest" / "source_manifest.csv", index=False)
        notes = (
            "# MQD income-context candidate\n\n"
            "Nine 2018 administrative quantiles identify each source LSOA's relative income shape and position. "
            "Finite-variance Dagum distributions are fitted by two-step feasible minimum quantile distance. "
            "A common scale factor within each MSOA aligns household-weighted LSOA means to the FYE 2023 official AHC mean; upper and lower official anchors are shape-preserving sensitivities. "
            "Merged 2021 LSOAs retain exact two-component Dagum mixtures.\n"
        )
        (temporary / "notes" / "method.md").write_text(notes, encoding="utf-8")
        hashes = {}
        for path in sorted(p for p in temporary.rglob("*") if p.is_file() and p.name != "run_manifest.json"):
            hashes[path.relative_to(temporary).as_posix()] = sha256_file(path)
        manifest = {
            "run_id": run_id,
            "package_version": "2.0.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "command": f"python scripts/build_six_area_income_context_mqd.py --run-id {run_id}",
            "model": "two_step_feasible_MQD_finite_variance_Dagum_with_exact_merge_mixtures",
            "output_sha256": hashes,
            "qa_counts": {
                "production_PASS": summary["pass_count"],
                "production_FAIL": summary["fail_count"],
                "independent_PASS": independent_summary["pass_count"],
                "independent_FAIL": independent_summary["fail_count"],
            },
        }
        _write_json(temporary / "manifest" / "run_manifest.json", manifest)
        temporary.replace(final)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return final


def promote_existing_run(run_id: str, output_root: Path = DEFAULT_OUTPUT_ROOT) -> Path:
    """Atomically promote one explicitly accepted, immutable income run."""
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("run-id is not filesystem safe")
    output = Path(output_root).resolve(strict=False)
    run = output / f"run_{run_id}"
    if not run.is_dir() or run.is_symlink():
        raise FileNotFoundError(f"candidate run does not exist or is unsafe: {run}")
    manifest = run / "manifest" / "run_manifest.json"
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError("candidate run manifest is missing or unsafe")
    production = json.loads((run / "qa" / "qa_summary.json").read_text(encoding="utf-8"))
    recorded_independent = json.loads(
        (run / "qa" / "independent_validation_summary.json").read_text(encoding="utf-8")
    )
    if production.get("status") != "PASS" or production.get("fail_count") != 0:
        raise ValueError("candidate production QA is not PASS")
    if (
        recorded_independent.get("status") != "PASS"
        or recorded_independent.get("fail_count") != 0
    ):
        raise ValueError("candidate recorded independent QA is not PASS")
    checks = validate_run(run, verify_manifest=True)
    if checks["status"].eq("FAIL").any():
        raise ValueError("candidate final-tree validation failed")

    output.mkdir(parents=True, exist_ok=True)
    pointer = output / "canonical_run.json"
    if pointer.is_symlink():
        raise ValueError("canonical pointer must not be a symbolic link")
    previous = pointer.read_bytes() if pointer.exists() else None
    temporary = output / f".canonical_run.{uuid.uuid4().hex}.tmp"
    payload = {
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
        "qa_status": "PASS",
        "relative_path": run.name,
        "run_id": run_id,
        "run_manifest_sha256": sha256_file(manifest),
    }
    try:
        temporary.write_bytes(
            (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        os.replace(temporary, pointer)
        observed = json.loads(pointer.read_text(encoding="utf-8"))
        if observed != payload or sha256_file(manifest) != payload["run_manifest_sha256"]:
            raise ValueError("post-pointer identity check failed")
        post_checks = validate_run(run, verify_manifest=True)
        if post_checks["status"].eq("FAIL").any():
            raise ValueError("post-pointer final-tree validation failed")
    except BaseException:
        if previous is None:
            if pointer.is_file() and not pointer.is_symlink():
                pointer.unlink()
        else:
            rollback = output / f".canonical_run.rollback.{uuid.uuid4().hex}.tmp"
            rollback.write_bytes(previous)
            os.replace(rollback, pointer)
        raise
    finally:
        if temporary.exists():
            temporary.unlink()
    return pointer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--context-run", type=Path, default=DEFAULT_CONTEXT_RUN)
    parser.add_argument("--mqd-run", type=Path, default=DEFAULT_MQD_RUN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--promote-existing",
        action="store_true",
        help="Revalidate and atomically promote the explicitly named existing run.",
    )
    args = parser.parse_args()
    if args.promote_existing:
        pointer = promote_existing_run(args.run_id, args.output_root)
        print(f"Promoted validated MQD income run {args.run_id}: {pointer}")
        return 0
    final = build_run(args.run_id, args.context_run, args.mqd_run, args.output_root)
    print(f"Built validated noncanonical MQD income candidate: {final}")
    print("Canonical pointer unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
