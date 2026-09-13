"""Build, QA, atomically publish, and validate Work Package 1."""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import pyarrow
import scipy

from . import __version__
from .artifacts import (
    build_data_dictionary,
    build_input_manifest,
    sha256_file,
    write_json,
    write_run_artifacts,
)
from .calibration import calibrate_lsoa_table
from .config import (
    CANONICAL_EXPECTATIONS,
    DEFAULT_FOUNDATION_MASTER,
    DEFAULT_FUEL_POVERTY,
    DEFAULT_IOD,
    DEFAULT_IOD_POPULATION,
    DEFAULT_MSOA_INCOME,
    DEFAULT_OUTPUT_ROOT,
    PROPERTY_BRIDGE_COLUMNS,
    REPO_ROOT,
    GeographyExpectations,
)
from .geography import join_lsoa_context, load_property_bridge, summarise_lsoa_geography
from .inputs import (
    load_iod_deprivation,
    load_iod_population,
    load_msoa_income,
    load_official_fuel_poverty,
)
from .qa import (
    PipelineQAFailure,
    QACheck,
    build_checks,
    calibration_diagnostics,
    join_qa_by_lad,
    largest_tail_residuals,
    qa_summary,
)


_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}
_CANONICAL_INPUTS = (
    ("canonical_epc_foundation", DEFAULT_FOUNDATION_MASTER),
    ("ons_msoa_ahc_income", DEFAULT_MSOA_INCOME),
    ("iod_deprivation", DEFAULT_IOD),
    ("iod_population", DEFAULT_IOD_POPULATION),
    ("official_fuel_poverty", DEFAULT_FUEL_POVERTY),
)
_LOCKED_PUBLISHED_FILES = frozenset(
    {
        "analytical/lsoa_income_context.csv",
        "analytical/lsoa_income_context.parquet",
        "analytical/property_income_context_bridge.parquet",
        "manifest/input_file_manifest.csv",
        "manifest/run_manifest.json",
        "qa/calibration_qa_by_lad_scenario.csv",
        "qa/data_dictionary.csv",
        "qa/join_qa_by_lad.csv",
        "qa/largest_tail_residual_lsoas.csv",
        "qa/qa_checks.csv",
        "qa/qa_summary.json",
        "qa/run_notes.md",
    }
)
_LOCKED_PUBLISHED_DIRECTORIES = frozenset({"analytical", "manifest", "qa"})
_HASHED_PUBLISHED_FILES = (
    _LOCKED_PUBLISHED_FILES - {"manifest/run_manifest.json"}
)
_RUN_MANIFEST_FIELDS = frozenset(
    {
        "pipeline_version",
        "run_id",
        "started_at_utc",
        "completed_at_utc",
        "python_version",
        "pandas_version",
        "numpy_version",
        "scipy_version",
        "pyarrow_version",
        "git_commit_at_run_start",
        "git_dirty_at_run_start",
        "input_sha256",
        "output_relative_paths",
        "output_sha256",
        "output_row_counts",
        "qa_pass_count",
        "qa_warn_count",
        "qa_fail_count",
        "official_fuel_poverty_used_in_calibration",
        "legacy_westminster_input_read",
        "recommendations_processed",
        "interventions_processed",
    }
)


def _git_state(repo_root: Path) -> tuple[Optional[str], Optional[bool]]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _validate_run_id(run_id: str) -> None:
    """Reject identifiers that are unsafe as a Windows directory component."""
    if not isinstance(run_id, str) or not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("run_id must be a non-empty filesystem-safe identifier")
    if run_id.endswith((".", " ")) or run_id.upper().split(".", 1)[0] in _WINDOWS_RESERVED_NAMES:
        raise ValueError("run_id must be a non-empty filesystem-safe identifier")


def _canonical_input_paths(
    *,
    foundation_master: Union[Path, str],
    msoa_income: Union[Path, str],
    iod: Union[Path, str],
    iod_population: Union[Path, str],
    fuel_poverty: Union[Path, str],
    repo_root: Path,
) -> dict[str, Path]:
    """Preflight exact canonical paths before opening any input source."""
    supplied = (
        foundation_master,
        msoa_income,
        iod,
        iod_population,
        fuel_poverty,
    )
    paths: dict[str, Path] = {}
    for (role, configured), value in zip(_CANONICAL_INPUTS, supplied):
        relative = configured.relative_to(REPO_ROOT)
        supplied_path = Path(value)
        expected = repo_root / relative
        if supplied_path.is_absolute():
            lexical_match = _path_parts(supplied_path) == _path_parts(expected)
        else:
            lexical_match = _path_parts(supplied_path) == _path_parts(relative)
        if not lexical_match:
            raise ValueError(
                f"{role} must use the canonical input path {relative.as_posix()}"
            )
        paths[role] = expected
    return paths


def _path_parts(path: Path) -> tuple[str, ...]:
    """Return Windows-normalised lexical path parts without resolving aliases."""
    return tuple(part.casefold() for part in path.parts)


def _assert_new_run_paths(output_root: Path, run_id: str) -> tuple[Path, Path]:
    temp_dir = output_root / f".tmp_run_{run_id}"
    final_dir = output_root / f"run_{run_id}"
    for path in (temp_dir, final_dir):
        try:
            path.resolve(strict=False).relative_to(output_root)
        except ValueError as error:
            raise ValueError("run_id must be a non-empty filesystem-safe identifier") from error
    if final_dir.exists() or final_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite run {run_id}")
    try:
        temp_dir.mkdir(exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f"Refusing to overwrite run {run_id}") from error
    return temp_dir, final_dir


def _write_canonical_pointer(output_root: Path, run_id: str, completed_at: datetime) -> None:
    """Atomically replace the canonical pointer only after a published rename."""
    pointer = output_root / "canonical_run.json"
    temporary = output_root / f".tmp_canonical_run_{uuid.uuid4().hex}.json"
    write_json(
        temporary,
        {
            "run_id": run_id,
            "relative_path": f"run_{run_id}",
            "published_at_utc": completed_at.isoformat(),
        },
    )
    os.replace(temporary, pointer)


def run_income_context(
    *,
    foundation_master: Union[Path, str] = DEFAULT_FOUNDATION_MASTER,
    msoa_income: Union[Path, str] = DEFAULT_MSOA_INCOME,
    iod: Union[Path, str] = DEFAULT_IOD,
    iod_population: Union[Path, str] = DEFAULT_IOD_POPULATION,
    fuel_poverty: Union[Path, str] = DEFAULT_FUEL_POVERTY,
    output_root: Union[Path, str] = DEFAULT_OUTPUT_ROOT,
    run_id: str,
    expectations: GeographyExpectations = CANONICAL_EXPECTATIONS,
    repo_root: Optional[Union[Path, str]] = None,
) -> Path:
    """Build and publish one QA-passing income-context run without overwrite."""
    _validate_run_id(run_id)
    selected_repo_root = (
        Path(repo_root).resolve() if repo_root is not None else REPO_ROOT.resolve()
    )
    input_paths = _canonical_input_paths(
        foundation_master=foundation_master,
        msoa_income=msoa_income,
        iod=iod,
        iod_population=iod_population,
        fuel_poverty=fuel_poverty,
        repo_root=selected_repo_root,
    )
    for role, path in input_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {role}: {path}")

    resolved_output_root = Path(output_root).resolve(strict=False)
    resolved_output_root.mkdir(parents=True, exist_ok=True)
    temp_dir, final_dir = _assert_new_run_paths(resolved_output_root, run_id)
    git_commit, git_dirty = _git_state(selected_repo_root)
    started_at = datetime.now(timezone.utc)

    bridge = load_property_bridge(input_paths["canonical_epc_foundation"])
    geography = summarise_lsoa_geography(bridge)
    context = join_lsoa_context(
        geography,
        load_msoa_income(input_paths["ons_msoa_ahc_income"]),
        load_iod_deprivation(input_paths["iod_deprivation"]),
        load_iod_population(input_paths["iod_population"]),
        load_official_fuel_poverty(input_paths["official_fuel_poverty"]),
    )
    context = calibrate_lsoa_table(context)
    checks = build_checks(
        bridge=bridge,
        context=context,
        input_paths=list(input_paths.values()),
        expectations=expectations,
        repo_root=selected_repo_root,
    )
    summary = qa_summary(checks)
    input_manifest = build_input_manifest(input_paths, selected_repo_root)
    write_run_artifacts(
        run_dir=temp_dir,
        bridge=bridge,
        context=context,
        input_manifest=input_manifest,
        join_qa=join_qa_by_lad(bridge, context),
        calibration_qa=calibration_diagnostics(context),
        residuals=largest_tail_residuals(context),
        checks=checks,
        run_notes=(
            "# Six-area income context run\n\n"
            "This run applies one bounded soft-lognormal calibration to all "
            "six LADs. Official fuel-poverty rates are joined only for later "
            "construct comparison and are not calibration targets. Non-exact "
            "IoD-tail recovery and sigma-bound hits are diagnostics, not "
            "exclusions. No Westminster legacy master, recommendation file, "
            "intervention field, address, postcode, UPRN or certificate "
            "number is read into the published layer.\n"
        ),
    )

    completed_at = datetime.now(timezone.utc)
    output_paths = sorted(
        [
            path.relative_to(temp_dir).as_posix()
            for path in temp_dir.rglob("*")
            if path.is_file()
        ]
        + ["manifest/run_manifest.json"]
    )
    output_sha256 = {
        relative_path: sha256_file(temp_dir / relative_path)
        for relative_path in sorted(_HASHED_PUBLISHED_FILES)
    }
    run_manifest = {
        "pipeline_version": __version__,
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pyarrow_version": pyarrow.__version__,
        "git_commit_at_run_start": git_commit,
        "git_dirty_at_run_start": git_dirty,
        "input_sha256": dict(
            zip(input_manifest["input_role"], input_manifest["sha256"])
        ),
        "output_relative_paths": output_paths,
        "output_sha256": output_sha256,
        "output_row_counts": {
            "analytical/property_income_context_bridge.parquet": len(bridge),
            "analytical/lsoa_income_context.parquet": len(context),
            "analytical/lsoa_income_context.csv": len(context),
        },
        "qa_pass_count": summary["PASS"],
        "qa_warn_count": summary["WARN"],
        "qa_fail_count": summary["FAIL"],
        "official_fuel_poverty_used_in_calibration": False,
        "legacy_westminster_input_read": False,
        "recommendations_processed": False,
        "interventions_processed": False,
    }
    write_json(temp_dir / "manifest" / "run_manifest.json", run_manifest)

    if summary["FAIL"]:
        raise PipelineQAFailure(
            f"Run {run_id} has {summary['FAIL']} hard QA failures; retained at {temp_dir}"
        )
    if final_dir.exists() or final_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite run {run_id}")
    temp_dir.rename(final_dir)
    _write_canonical_pointer(resolved_output_root, run_id, completed_at)
    return final_dir


def validate_published_run(
    run_dir: Union[Path, str],
    *,
    expectations: GeographyExpectations = CANONICAL_EXPECTATIONS,
    repo_root: Optional[Union[Path, str]] = None,
) -> list[QACheck]:
    """Independently validate the locked published tree without writing to it."""
    resolved_run_dir = Path(run_dir).resolve()
    selected_repo_root = (
        Path(repo_root).resolve() if repo_root is not None else REPO_ROOT.resolve()
    )
    try:
        return _validate_published_run(
            resolved_run_dir,
            expectations,
            selected_repo_root,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        pd.errors.ParserError,
        pyarrow.ArrowException,
    ) as error:
        return [_integrity_failure(f"critical published-run read error: {error}")]


def _validate_published_run(
    run_dir: Path,
    expectations: GeographyExpectations,
    repo_root: Path,
) -> list[QACheck]:
    errors = _published_tree_errors(run_dir)
    if errors:
        return [_integrity_failure(*errors)]

    manifest_path = run_dir / "manifest" / "run_manifest.json"
    run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(run_manifest, dict) or set(run_manifest) != _RUN_MANIFEST_FIELDS:
        return [_integrity_failure("run manifest keys differ from the locked schema")]
    errors.extend(_output_hash_errors(run_dir, run_manifest))
    if errors:
        return [_integrity_failure(*errors)]
    input_manifest = pd.read_csv(run_dir / "manifest" / "input_file_manifest.csv")
    bridge = pd.read_parquet(
        run_dir / "analytical" / "property_income_context_bridge.parquet"
    )
    context = pd.read_parquet(
        run_dir / "analytical" / "lsoa_income_context.parquet"
    )
    context_csv = pd.read_csv(run_dir / "analytical" / "lsoa_income_context.csv")

    errors.extend(
        _run_manifest_errors(
            run_dir,
            run_manifest,
            input_manifest,
            bridge,
            context,
            context_csv,
        )
    )
    if errors:
        return [_integrity_failure(*errors)]

    canonical_input_paths = _validator_canonical_input_paths(repo_root)
    errors.extend(
        _canonical_input_errors(
            canonical_input_paths,
            input_manifest,
            run_manifest,
        )
    )
    errors.extend(
        _frame_value_errors(
            context_csv,
            context,
            sort_by=("lsoa21cd",),
            label="published LSOA CSV and Parquet",
        )
    )
    if errors:
        return [_integrity_failure(*errors)]

    expected_bridge, expected_context = _rebuild_expected_analytical_tables(
        canonical_input_paths
    )
    errors.extend(
        _frame_value_errors(
            bridge.loc[:, list(PROPERTY_BRIDGE_COLUMNS)],
            expected_bridge.loc[:, list(PROPERTY_BRIDGE_COLUMNS)],
            sort_by=("property_id",),
            label="published bridge and canonical foundation",
        )
    )
    errors.extend(
        _frame_value_errors(
            context,
            expected_context,
            sort_by=("lsoa21cd",),
            label="published and rebuilt LSOA context",
        )
    )
    if errors:
        return [_integrity_failure(*errors)]

    checks = build_checks(
        bridge=bridge,
        context=context,
        input_paths=[Path(path) for path in input_manifest["relative_path"].tolist()],
        expectations=expectations,
        repo_root=repo_root,
    )
    errors.extend(_persisted_qa_errors(run_dir, run_manifest, checks))
    errors.extend(_derived_artifact_errors(run_dir, bridge, context))
    if errors:
        return [_integrity_failure(*errors)]
    return checks


def _validator_canonical_input_paths(repo_root: Path) -> dict[str, Path]:
    """Resolve validator inputs only from locked paths under the trusted root."""
    return {
        role: repo_root / configured.relative_to(REPO_ROOT)
        for role, configured in _CANONICAL_INPUTS
    }


def _canonical_input_errors(
    canonical_paths: dict[str, Path],
    input_manifest: pd.DataFrame,
    run_manifest: dict[str, object],
) -> list[str]:
    """Rehash trusted canonical files against both advertised manifests."""
    by_role = input_manifest.set_index("input_role")
    errors = []
    for role, path in canonical_paths.items():
        if not path.is_file():
            errors.append(f"canonical input is missing or not a file: {role}")
            continue
        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        if int(by_role.at[role, "size_bytes"]) != actual_size:
            errors.append(f"canonical input size mismatch: {role}")
        if str(by_role.at[role, "sha256"]) != actual_hash:
            errors.append(f"canonical input hash mismatch in input manifest: {role}")
        if run_manifest["input_sha256"].get(role) != actual_hash:
            errors.append(f"canonical input hash mismatch in run manifest: {role}")
    return errors


def _frame_value_errors(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    sort_by: tuple[str, ...],
    label: str,
) -> list[str]:
    """Compare aligned values under expected-column type-family contracts."""
    if list(actual.columns) != list(expected.columns):
        return [f"{label} columns or column order differ"]
    if len(actual) != len(expected):
        return [f"{label} row counts differ"]
    actual_stable = actual.sort_values(
        list(sort_by),
        kind="mergesort",
    ).reset_index(drop=True)
    expected_stable = expected.sort_values(
        list(sort_by),
        kind="mergesort",
    ).reset_index(drop=True)

    for column in expected_stable.columns:
        actual_values = actual_stable[column]
        expected_values = expected_stable[column]
        actual_family = _series_value_family(actual_values)
        expected_family = _series_value_family(expected_values)
        if actual_family != expected_family:
            return [
                f"{label} type family differs for {column}: "
                f"actual={actual_family}, expected={expected_family}"
            ]
        try:
            if expected_family == "numeric":
                pd.testing.assert_series_equal(
                    actual_values,
                    expected_values,
                    check_dtype=False,
                    check_exact=False,
                    rtol=1e-12,
                    atol=1e-12,
                )
            else:
                pd.testing.assert_series_equal(
                    actual_values,
                    expected_values,
                    check_dtype=False,
                    check_exact=True,
                    check_categorical=False,
                )
        except AssertionError:
            return [
                f"{label} values differ for {column} "
                "(text/booleans exact; numeric rtol=1e-12, atol=1e-12)"
            ]
    return []


def _series_value_family(series: pd.Series) -> str:
    """Classify storage-compatible families while keeping booleans distinct."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if (
        isinstance(dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(dtype)
        or pd.api.types.is_object_dtype(dtype)
    ):
        return "text"
    return "other"


def _rebuild_expected_analytical_tables(
    canonical_paths: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild the two analytical tables from the five trusted inputs."""
    bridge = load_property_bridge(
        canonical_paths["canonical_epc_foundation"]
    )
    context = join_lsoa_context(
        summarise_lsoa_geography(bridge),
        load_msoa_income(canonical_paths["ons_msoa_ahc_income"]),
        load_iod_deprivation(canonical_paths["iod_deprivation"]),
        load_iod_population(canonical_paths["iod_population"]),
        load_official_fuel_poverty(
            canonical_paths["official_fuel_poverty"]
        ),
    )
    return bridge, calibrate_lsoa_table(context)


def _integrity_failure(*errors: str) -> QACheck:
    return QACheck(
        check_id="published_run_integrity",
        status="FAIL",
        actual=list(errors),
        expected="locked 12-file published-run contract",
        notes="The validator did not mutate the run.",
    )


def _published_tree_errors(run_dir: Path) -> list[str]:
    if not run_dir.is_dir():
        return [f"published run directory is missing: {run_dir}"]
    actual_paths = {
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file()
    }
    actual_directories = {
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_dir()
    }
    if (
        actual_paths != _LOCKED_PUBLISHED_FILES
        or actual_directories != _LOCKED_PUBLISHED_DIRECTORIES
    ):
        return [
            "published file tree differs from the locked contract: "
            f"missing={sorted(_LOCKED_PUBLISHED_FILES - actual_paths)}; "
            f"unexpected={sorted(actual_paths - _LOCKED_PUBLISHED_FILES)}; "
            f"missing_directories={sorted(_LOCKED_PUBLISHED_DIRECTORIES - actual_directories)}; "
            f"unexpected_directories={sorted(actual_directories - _LOCKED_PUBLISHED_DIRECTORIES)}"
        ]
    return []


def _output_hash_errors(run_dir: Path, run_manifest: dict[str, object]) -> list[str]:
    output_sha256 = run_manifest["output_sha256"]
    if not isinstance(output_sha256, dict):
        return ["run manifest output_sha256 must be an object"]
    if set(output_sha256) != _HASHED_PUBLISHED_FILES:
        return ["run manifest output_sha256 keys are not the exact locked eleven"]
    errors = []
    for relative_path in sorted(_HASHED_PUBLISHED_FILES):
        expected = output_sha256[relative_path]
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            errors.append(f"run manifest output hash is invalid: {relative_path}")
            continue
        if sha256_file(run_dir / relative_path) != expected:
            errors.append(f"published output hash mismatch: {relative_path}")
    return errors


def _run_manifest_errors(
    run_dir: Path,
    run_manifest: object,
    input_manifest: pd.DataFrame,
    bridge: pd.DataFrame,
    context: pd.DataFrame,
    context_csv: pd.DataFrame,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(run_manifest, dict):
        return ["run manifest must be a JSON object"]
    expected_run_id = run_dir.name.removeprefix("run_")
    if (
        not run_dir.name.startswith("run_")
        or not expected_run_id
        or run_manifest["run_id"] != expected_run_id
    ):
        errors.append("run manifest run_id does not match the run directory")
    try:
        _validate_run_id(run_manifest["run_id"])
    except ValueError:
        errors.append("run manifest run_id is not filesystem-safe")

    versions = {
        "pipeline_version": __version__,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pyarrow_version": pyarrow.__version__,
    }
    if any(run_manifest[key] != value for key, value in versions.items()):
        errors.append("run manifest pipeline or library versions are not current")
    if run_manifest["output_relative_paths"] != sorted(_LOCKED_PUBLISHED_FILES):
        errors.append("run manifest output_relative_paths are not exact")
    expected_counts = {
        "analytical/property_income_context_bridge.parquet": len(bridge),
        "analytical/lsoa_income_context.parquet": len(context),
        "analytical/lsoa_income_context.csv": len(context_csv),
    }
    if run_manifest["output_row_counts"] != expected_counts:
        errors.append("run manifest output row counts do not match published artefacts")
    if len(context) != len(context_csv):
        errors.append("published LSOA parquet and CSV row counts differ")
    for flag in (
        "official_fuel_poverty_used_in_calibration",
        "legacy_westminster_input_read",
        "recommendations_processed",
        "interventions_processed",
    ):
        if run_manifest[flag] is not False:
            errors.append(f"run manifest contamination flag is not false: {flag}")

    expected_roles = [role for role, _ in _CANONICAL_INPUTS]
    expected_paths = {
        role: configured.relative_to(REPO_ROOT).as_posix()
        for role, configured in _CANONICAL_INPUTS
    }
    required_columns = {"input_role", "relative_path", "size_bytes", "sha256"}
    if set(input_manifest.columns) != required_columns or len(input_manifest) != len(expected_roles):
        errors.append("input manifest schema or row count is invalid")
        return errors
    if set(input_manifest["input_role"]) != set(expected_roles):
        errors.append("input manifest roles are not the exact canonical five")
        return errors
    by_role = input_manifest.set_index("input_role")
    relative_paths = by_role["relative_path"].astype(str).to_dict()
    if relative_paths != expected_paths:
        errors.append("input manifest relative paths are not exact")
    sizes = pd.to_numeric(by_role["size_bytes"], errors="coerce")
    if (
        sizes.isna().any()
        or not np.isfinite(sizes).all()
        or not sizes.gt(0).all()
        or not np.equal(sizes, np.floor(sizes)).all()
    ):
        errors.append("input manifest sizes must be positive integers")
    hashes = by_role["sha256"].astype(str).to_dict()
    if not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes.values()):
        errors.append("input manifest hashes must be 64-character lowercase SHA-256 values")
    if run_manifest["input_sha256"] != hashes:
        errors.append("run manifest input_sha256 does not agree with the input manifest")
    return errors


def _persisted_qa_errors(
    run_dir: Path,
    run_manifest: dict[str, object],
    checks: list[QACheck],
) -> list[str]:
    errors: list[str] = []
    persisted_checks = pd.read_csv(run_dir / "qa" / "qa_checks.csv")
    persisted_summary = json.loads(
        (run_dir / "qa" / "qa_summary.json").read_text(encoding="utf-8")
    )
    expected_summary = qa_summary(checks)
    if list(persisted_checks.columns) != [
        "check_id",
        "status",
        "actual",
        "expected",
        "notes",
    ]:
        errors.append("persisted QA checks schema is invalid")
        return errors
    expected_check_statuses = [
        (check.check_id, check.status) for check in checks
    ]
    actual_check_statuses = list(
        zip(persisted_checks["check_id"], persisted_checks["status"])
    )
    if actual_check_statuses != expected_check_statuses:
        errors.append("persisted QA checks do not match recomputed QA statuses")
    if persisted_summary != expected_summary:
        errors.append("persisted QA summary does not match recomputed QA")
    manifest_summary = {
        "PASS": run_manifest["qa_pass_count"],
        "WARN": run_manifest["qa_warn_count"],
        "FAIL": run_manifest["qa_fail_count"],
    }
    if manifest_summary != expected_summary:
        errors.append("run manifest QA counts do not match recomputed QA")
    return errors


def _derived_artifact_errors(
    run_dir: Path,
    bridge: pd.DataFrame,
    context: pd.DataFrame,
) -> list[str]:
    expected_artifacts = {
        "qa/data_dictionary.csv": build_data_dictionary(bridge, context),
        "qa/join_qa_by_lad.csv": join_qa_by_lad(bridge, context),
        "qa/calibration_qa_by_lad_scenario.csv": calibration_diagnostics(context),
        "qa/largest_tail_residual_lsoas.csv": largest_tail_residuals(context),
    }
    errors: list[str] = []
    for relative_path, expected in expected_artifacts.items():
        actual = pd.read_csv(run_dir / relative_path)
        try:
            pd.testing.assert_frame_equal(
                actual,
                expected,
                check_dtype=False,
                check_like=False,
            )
        except AssertionError:
            errors.append(f"persisted derived artifact differs: {relative_path}")
    return errors
