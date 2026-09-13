"""Privacy-safe artefact, dictionary, and manifest writers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import pandas as pd

from .config import (
    ALLOWED_UPRN_DERIVED_COLUMNS,
    FORBIDDEN_OUTPUT_COLUMN_TOKENS,
    INCOME_SCENARIOS,
)
from .qa import QACheck, qa_frame, qa_summary

REQUIRED_INPUT_ROLES = (
    "canonical_epc_foundation",
    "ons_msoa_ahc_income",
    "iod_deprivation",
    "iod_population",
    "official_fuel_poverty",
)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest for ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Write deterministic, UTF-8 JSON with a final newline."""
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def build_input_manifest(
    paths: Mapping[str, Path],
    repo_root: Path,
) -> pd.DataFrame:
    """Return repository-relative size and SHA-256 records for input files."""
    if set(paths) != set(REQUIRED_INPUT_ROLES):
        raise ValueError(
            "Input manifest roles must be exactly "
            f"{list(REQUIRED_INPUT_ROLES)}; received {sorted(paths)}"
        )
    resolved_root = repo_root.resolve()
    records = []
    for role, path in paths.items():
        resolved = Path(path).resolve()
        records.append(
            {
                "input_role": role,
                "relative_path": resolved.relative_to(resolved_root).as_posix(),
                "size_bytes": resolved.stat().st_size,
                "sha256": sha256_file(resolved),
            }
        )
    return pd.DataFrame(records).sort_values("input_role").reset_index(drop=True)


BASE_FIELD_DERIVATIONS = {
    "property_id": "Pseudonymous canonical property key from the EPC foundation.",
    "source_lad_code": "Locked source local-authority code.",
    "ladcd": "2021 lookup local-authority code.",
    "ladnm": "2021 lookup local-authority name.",
    "lsoa21cd": "2021 LSOA code.",
    "msoa21cd": "2021 MSOA code.",
    "msoa21nm": "ONS MSOA name.",
    "lsoa21nm": "IoD 2025 LSOA name.",
    "sample_coverage": "Main latest-known coverage-sample flag.",
    "sample_valid10": "Selected EPC valid within ten years at snapshot.",
    "sample_strict_uprn": "Coverage property with non-missing UPRN linkage signal.",
    "sample_valid10_strict_uprn": "Intersection of valid10 and strict-UPRN flags.",
    "coverage_property_count": "Coverage properties assigned to the LSOA.",
    "valid10_property_count": "Valid10 properties assigned to the LSOA.",
    "strict_uprn_property_count": "Strict-UPRN properties assigned to the LSOA.",
    "valid10_strict_uprn_property_count": "Combined-sensitivity properties in the LSOA.",
    "income_source_ladcd": "ONS income-source local-authority code.",
    "income_source_ladnm": "ONS income-source local-authority name.",
    "income_region_code": "ONS income-source region code.",
    "income_region_name": "ONS income-source region name.",
    "msoa_income_mean": "ONS MSOA equivalised disposable annual AHC income estimate.",
    "msoa_income_upper": "ONS upper confidence limit for the MSOA AHC income estimate.",
    "msoa_income_lower": "ONS lower confidence limit for the MSOA AHC income estimate.",
    "iod_source_ladcd": "IoD 2025 local-authority code.",
    "iod_source_ladnm": "IoD 2025 local-authority name.",
    "imd_score": "IoD 2025 Index of Multiple Deprivation score.",
    "imd_rank": "IoD 2025 Index of Multiple Deprivation rank.",
    "imd_decile": "IoD 2025 Index of Multiple Deprivation decile.",
    "iod_income_score": "IoD 2025 Income Score used as a soft lower-tail target.",
    "iod_income_rank": "IoD 2025 Income Domain rank.",
    "iod_income_decile": "IoD 2025 Income Domain decile.",
    "iod_total_population_file7": "IoD File 7 total population, mid-2022.",
    "iod_total_population": "IoD File 6 total population, mid-2022.",
    "iod_dependent_children": "IoD dependent children aged 0-15, mid-2022.",
    "iod_population_16_59": "IoD population aged 16-59, mid-2022.",
    "iod_older_population": "IoD population aged 60 and over, mid-2022.",
    "iod_working_age_population": "IoD working-age population aged 18-66, mid-2022.",
    "fuel_poverty_lsoa_name": "Official fuel-poverty table LSOA name.",
    "fuel_poverty_source_ladcd": "Official fuel-poverty local-authority code.",
    "fuel_poverty_source_ladnm": "Official fuel-poverty local-authority name.",
    "fuel_poverty_region": "Official fuel-poverty region name.",
    "fuel_poverty_households": "Official LSOA household denominator.",
    "fuel_poverty_households_in_fuel_poverty": "Official LSOA fuel-poor household count.",
    "official_fuel_poverty_percent": "Official 2024 LSOA fuel-poverty percentage.",
    "official_fuel_poverty_rate": "Official 2024 LSOA fuel-poverty proportion on a zero-to-one scale.",
}

SCENARIO_SUFFIX_DERIVATIONS = {
    "mean_income": "Fixed MSOA after-housing-cost income anchor.",
    "mu": "Lognormal log-location derived from fixed mean and selected sigma.",
    "sigma": "Analytic bounded soft-calibration log-scale dispersion.",
    "tail_prob_under_22177": "Fitted probability below GBP 22,177.",
    "tail_abs_error": "Absolute fitted-tail minus IoD Income Score residual.",
    "tail_loss": "Squared fitted-tail residual.",
    "tail_constraint_exact": "Tail residual no greater than 1e-6.",
    "sigma_at_lower_bound": "Selected sigma within 1e-6 of 0.10.",
    "sigma_at_upper_bound": "Selected sigma within 1e-6 of 1.40.",
    "unbounded_exact_solution_exists": "Whether any positive-sigma exact root exists without bounds.",
    "q10": "Lognormal income quantile at probability 0.10.",
    "q25": "Lognormal income quantile at probability 0.25.",
    "q50": "Lognormal income quantile at probability 0.50.",
    "q75": "Lognormal income quantile at probability 0.75.",
    "q90": "Lognormal income quantile at probability 0.90.",
}


def _field_derivation(field: str) -> str:
    if field in BASE_FIELD_DERIVATIONS:
        return BASE_FIELD_DERIVATIONS[field]
    for scenario in INCOME_SCENARIOS:
        prefix = f"income_dist_{scenario.name}_"
        if field.startswith(prefix):
            suffix = field.removeprefix(prefix)
            if suffix in SCENARIO_SUFFIX_DERIVATIONS:
                return f"{scenario.name}: {SCENARIO_SUFFIX_DERIVATIONS[suffix]}"
    raise KeyError(f"No data-dictionary derivation for published field: {field}")


def _assert_safe_output_columns(*frames: pd.DataFrame) -> None:
    forbidden = sorted(
        {
            str(column)
            for frame in frames
            for column in frame.columns
            if (
                str(column).lower() not in ALLOWED_UPRN_DERIVED_COLUMNS
                and any(
                    token in str(column).lower()
                    for token in FORBIDDEN_OUTPUT_COLUMN_TOKENS
                )
            )
        }
    )
    if forbidden:
        raise ValueError(f"Published output has forbidden fields: {forbidden}")


def build_data_dictionary(
    bridge: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.DataFrame:
    """Return one privacy-safe derivation record for every published field."""
    records = []
    for artifact, frame in (
        ("property_income_context_bridge.parquet", bridge),
        ("lsoa_income_context.parquet", context),
    ):
        for field, dtype in frame.dtypes.items():
            records.append(
                {
                    "artifact": artifact,
                    "field": field,
                    "dtype": str(dtype),
                    "direct_identifier": False,
                    "source_or_derivation": _field_derivation(field),
                }
            )
    return pd.DataFrame(records)


def write_run_artifacts(
    *,
    run_dir: Path,
    bridge: pd.DataFrame,
    context: pd.DataFrame,
    input_manifest: pd.DataFrame,
    join_qa: pd.DataFrame,
    calibration_qa: pd.DataFrame,
    residuals: pd.DataFrame,
    checks: list[QACheck],
    run_notes: str,
) -> None:
    """Write the complete locked public artefact tree for one run directory."""
    checks_frame = qa_frame(checks)
    _assert_safe_output_columns(
        bridge,
        context,
        input_manifest,
        join_qa,
        calibration_qa,
        residuals,
        checks_frame,
    )
    data_dictionary = build_data_dictionary(bridge, context)
    _assert_safe_output_columns(data_dictionary)
    analytical_dir = run_dir / "analytical"
    manifest_dir = run_dir / "manifest"
    qa_dir = run_dir / "qa"
    for directory in (analytical_dir, manifest_dir, qa_dir):
        directory.mkdir(parents=True, exist_ok=True)

    bridge.to_parquet(
        analytical_dir / "property_income_context_bridge.parquet",
        index=False,
        compression="zstd",
    )
    context.to_parquet(
        analytical_dir / "lsoa_income_context.parquet",
        index=False,
        compression="zstd",
    )
    context.to_csv(
        analytical_dir / "lsoa_income_context.csv",
        index=False,
        encoding="utf-8-sig",
    )
    input_manifest.to_csv(
        manifest_dir / "input_file_manifest.csv",
        index=False,
    )
    data_dictionary.to_csv(
        qa_dir / "data_dictionary.csv",
        index=False,
    )
    join_qa.to_csv(qa_dir / "join_qa_by_lad.csv", index=False)
    calibration_qa.to_csv(
        qa_dir / "calibration_qa_by_lad_scenario.csv",
        index=False,
    )
    residuals.to_csv(
        qa_dir / "largest_tail_residual_lsoas.csv",
        index=False,
    )
    checks_frame.to_csv(qa_dir / "qa_checks.csv", index=False)
    write_json(qa_dir / "qa_summary.json", qa_summary(checks))
    (qa_dir / "run_notes.md").write_text(run_notes, encoding="utf-8")
