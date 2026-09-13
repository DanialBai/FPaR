"""Build, independently validate, and atomically publish Work Package 3."""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import re
import secrets
import stat
import uuid

import pandas as pd

from .artifacts import (
    build_data_dictionary,
    build_formula_reference_cases,
    build_source_manifest,
    sha256_file,
    write_aggregate_pair,
    write_csv,
    write_fact_batches,
    write_notes,
    write_property_parquet,
    write_registry_copies,
    write_run_manifest,
)
from .config import (
    BASELINE_COLUMNS,
    CANONICAL_EXPECTATIONS,
    DESIGN_PATH,
    PLAN_PATH,
    REPO_ROOT,
    SERVICE_WEIGHT_COLUMNS,
)
from .diagnostics import build_diagnostic_bundle
from .eligibility import classify_eligibility, inspect_price_availability
from .independent import (
    IndependentCheck,
    validate_published_required_cost_run,
    validate_required_cost_contents,
)
from .inputs import RequiredCostInputs, load_accepted_inputs, reject_legacy_required_cost_path
from .qa import QAExpectations, checks_frame, qa_summary, run_hard_qa
from .repricing import (
    iter_core_scenario_batches,
    iter_oil_scenario_batches,
    iter_partial_scenario_batches,
    prepare_price_tables,
)
from .sap import build_required_cost_baseline
from .services import build_service_weights


_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}


class RequiredCostPipelineError(RuntimeError):
    """A hard QA or independent-validation failure prevented publication."""


class PublicationLockReleaseError(RequiredCostPipelineError):
    """Publication succeeded, but its cooperating lock could not be released."""

    def __init__(self, final_dir: Path, release_error: BaseException):
        super().__init__(
            "publication completed and validated, but publication lock release failed"
        )
        self.publication_completed = True
        self.final_dir = Path(final_dir)
        self.publication_lock_release_error = release_error


def _validate_run_id(run_id: str) -> None:
    if (
        not isinstance(run_id, str)
        or not _RUN_ID.fullmatch(run_id)
        or run_id.endswith((".", " "))
        or run_id.upper().split(".", 1)[0] in _WINDOWS_RESERVED
    ):
        raise ValueError("run_id must be a non-empty filesystem-safe identifier")


def _expectations(inputs: RequiredCostInputs) -> QAExpectations:
    source = inputs.qa_expectations or CANONICAL_EXPECTATIONS
    return QAExpectations(
        property_rows=int(source.property_rows),
        lad_count=int(source.lad_count),
        lsoa_count=int(source.lsoa_count),
        msoa_count=int(source.msoa_count),
        sample_counts=dict(source.sample_counts),
        method_counts=dict(source.method_counts),
        transition_uncertain=int(source.transition_uncertain),
        score_100=int(source.score_100),
    )


def _all_pass(checks: list[IndependentCheck]) -> bool:
    return bool(checks) and all(check.status != "FAIL" for check in checks)


def _qa_counts(frame: pd.DataFrame, prefix: str) -> dict[str, int]:
    return {
        f"{prefix}_{status}": int(
            frame.loc[frame["status"].eq(status), "count"].sum()
        )
        for status in ("PASS", "WARN", "FAIL")
    }


def _build_notes(run_id: str) -> tuple[str, str]:
    build = f"""# Work Package 3 build notes

Run `{run_id}` is an offline, deterministic six-area structural required-cost and scenario-repricing build.

The structural baseline is a point index reconstructed directly from a rounded published integer EPC energy-efficiency score using the inferred SAP/RdSAP method. It is not an observed household bill. EPC heating, hot-water, and lighting costs supply service-fuel shares only; they do not replace the reconstructed baseline. Unit-price movements reprice those shares, while fixed-charge movements are added as a separate meter-exposure overlay.

Core gas/electricity, heating-oil, and supported-service-only partial exposure are physically separate products. Partial and unsupported exposure is excluded from canonical downstream burden and risk eligibility. Fuel poverty, Fuel Price-at-Risk, burden, and hidden exposure are not evaluated in WP3.
"""
    validation = """# Work Package 3 validation notes

Publication requires zero production hard-QA failures and zero independently reconstructed failures. Warnings disclose retained construct boundaries: method composition, the Full SAP transition window, and partial or unsupported service exposure. The independent validator rehashes trusted inputs, reconstructs baseline inversion, service weights, eligibility, scenario algebra, fact cardinalities, privacy schemas, final artifact hashes, and the canonical pointer.
"""
    return build, validation


def _build_temporary_run(
    inputs: RequiredCostInputs,
    temp_dir: Path,
    run_id: str,
) -> str:
    accepted = load_accepted_inputs(inputs)
    price_tables = prepare_price_tables(
        accepted.regional_prices,
        accepted.common_prices,
        accepted.scenario_registry,
    )
    availability = inspect_price_availability(
        accepted.regional_prices,
        accepted.common_prices,
        accepted.scenario_registry,
    )

    central_raw = build_required_cost_baseline(
        accepted.foundation, accepted.method_registry, transition_mode="central"
    )
    transition = build_required_cost_baseline(
        accepted.foundation, accepted.method_registry, transition_mode="sap2012"
    )
    central_weights = build_service_weights(
        accepted.foundation,
        accepted.property_price_bridge,
        accepted.service_crosswalk,
        hot_water_mapping_mode="reviewed_crosswalk",
    )
    mapping_weights = build_service_weights(
        accepted.foundation,
        accepted.property_price_bridge,
        accepted.service_crosswalk,
        hot_water_mapping_mode="main_carrier_only",
    )
    central = classify_eligibility(
        central_raw, central_weights, accepted.property_price_bridge, availability
    )
    mapping_sensitivity = classify_eligibility(
        central_raw, mapping_weights, accepted.property_price_bridge, availability
    )

    analytical = temp_dir / "analytical"
    qa_dir = temp_dir / "qa"
    analytical.mkdir(parents=True, exist_ok=False)
    qa_dir.mkdir(parents=True, exist_ok=False)
    (temp_dir / "notes").mkdir(parents=True, exist_ok=False)

    write_property_parquet(
        analytical / "property_required_cost_baseline.parquet",
        central.loc[:, BASELINE_COLUMNS],
        BASELINE_COLUMNS,
    )
    write_property_parquet(
        analytical / "property_service_fuel_weights.parquet",
        central_weights.loc[:, SERVICE_WEIGHT_COLUMNS],
        SERVICE_WEIGHT_COLUMNS,
    )

    scenario_properties = (
        central.merge(central_weights, on="property_id", validate="one_to_one")
        .merge(
            accepted.property_price_bridge.loc[:, ["property_id", "ofgem_region"]],
            on="property_id",
            validate="one_to_one",
        )
    )
    core_properties = scenario_properties.loc[
        scenario_properties["core_scenario_eligible"]
    ].copy()
    oil_properties = scenario_properties.loc[
        scenario_properties["oil_scenario_eligible"]
    ].copy()
    partial_properties = scenario_properties.loc[
        scenario_properties["partial_exposure_only"]
    ].copy()
    write_fact_batches(
        analytical / "property_core_scenario_costs.parquet",
        iter_core_scenario_batches(core_properties, price_tables),
    )
    write_fact_batches(
        analytical / "property_oil_scenario_costs.parquet",
        iter_oil_scenario_batches(oil_properties, price_tables),
    )
    write_fact_batches(
        analytical / "property_partial_supported_service_costs.parquet",
        iter_partial_scenario_batches(partial_properties, price_tables),
    )
    del core_properties, oil_properties, partial_properties
    gc.collect()

    diagnostic_properties = central.merge(
        central_weights, on="property_id", validate="one_to_one"
    )
    bundle = build_diagnostic_bundle(
        diagnostic_properties,
        analytical / "property_core_scenario_costs.parquet",
        price_tables,
        transition_properties=transition,
        mapping_sensitivity_properties=mapping_sensitivity,
    )
    for name in (
        "lad_eligibility_summary",
        "lsoa_eligibility_summary",
        "method_version_summary",
        "service_mapping_summary",
        "component_bridge_diagnostics",
        "scenario_engine_diagnostics",
        "sample_sensitivity_summary",
    ):
        write_aggregate_pair(temp_dir, name, getattr(bundle, name))

    write_registry_copies(
        temp_dir,
        inputs.method_registry,
        inputs.service_crosswalk,
        accepted.scenario_registry,
    )
    write_csv(
        qa_dir / "source_manifest.csv",
        build_source_manifest(accepted.receipts),
    )
    write_csv(
        qa_dir / "formula_reference_cases.csv",
        build_formula_reference_cases(accepted.method_registry),
    )
    write_csv(qa_dir / "data_dictionary.csv", build_data_dictionary(temp_dir))
    build_notes, validation_notes = _build_notes(run_id)
    write_notes(temp_dir, build_notes, validation_notes)

    production_checks = run_hard_qa(temp_dir, _expectations(inputs))
    production_summary = qa_summary(production_checks)
    write_csv(qa_dir / "qa_checks.csv", checks_frame(production_checks))
    write_csv(qa_dir / "qa_summary.csv", production_summary)
    if int(
        production_summary.loc[
            production_summary["status"].eq("FAIL"), "count"
        ].sum()
    ):
        raise RequiredCostPipelineError("production hard QA failed")

    independent_checks = validate_required_cost_contents(
        temp_dir, inputs.trusted_repo_root
    )
    independent_frame = pd.DataFrame(
        [check.__dict__ for check in independent_checks],
        columns=("check_id", "status", "actual", "expected", "message", "tolerance"),
    )
    write_csv(qa_dir / "independent_validation_summary.csv", independent_frame)
    if not _all_pass(independent_checks):
        raise RequiredCostPipelineError(
            "independent reconstruction failed before manifest finalisation"
        )

    independent_counts = pd.DataFrame(
        {
            "status": ("PASS", "WARN", "FAIL"),
            "count": tuple(
                int(independent_frame["status"].eq(status).sum())
                for status in ("PASS", "WARN", "FAIL")
            ),
        }
    )
    counts = {
        **_qa_counts(production_summary, "production"),
        **_qa_counts(independent_counts, "independent"),
    }
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return write_run_manifest(
        temp_dir,
        run_id=run_id,
        repo_root=inputs.trusted_repo_root,
        design_path=DESIGN_PATH,
        plan_path=PLAN_PATH,
        command=(
            "python scripts/build_six_area_required_cost_scenarios.py "
            f"--run-id {run_id}"
        ),
        timestamp_utc=timestamp,
        qa_counts=counts,
    )


def _pointer_bytes(run_id: str, manifest_sha: str, published_at: str) -> bytes:
    return json.dumps(
        {
            "published_at_utc": published_at,
            "qa_status": "PASS",
            "relative_path": f"run_{run_id}",
            "run_id": run_id,
            "run_manifest_sha256": manifest_sha,
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _pointer_state(pointer: Path) -> bytes | None:
    if pointer.is_symlink():
        raise ValueError("canonical pointer must not be a symbolic link")
    if pointer.exists() and not pointer.is_file():
        raise ValueError("canonical pointer must be a regular file")
    return pointer.read_bytes() if pointer.exists() else None


def _replace_pointer(
    output_root: Path, payload: bytes, *, expected_previous: bytes | None
) -> None:
    pointer = output_root / "canonical_run.json"
    if _pointer_state(pointer) != expected_previous:
        raise RequiredCostPipelineError(
            "canonical pointer changed concurrently before publication"
        )
    temporary = output_root / f".tmp_canonical_run_{uuid.uuid4().hex}.json"
    try:
        temporary.write_bytes(payload)
        if _pointer_state(pointer) != expected_previous:
            raise RequiredCostPipelineError(
                "canonical pointer changed concurrently before replacement"
            )
        os.replace(temporary, pointer)
    finally:
        if temporary.exists():
            temporary.unlink()


def _restore_pointer(
    pointer: Path, previous: bytes | None, *, expected_current: bytes
) -> bool:
    if _pointer_state(pointer) != expected_current:
        return False
    if previous is None:
        pointer.unlink()
        return True
    temporary = pointer.with_name(f".tmp_restore_{uuid.uuid4().hex}.json")
    try:
        temporary.write_bytes(previous)
        if _pointer_state(pointer) != expected_current:
            return False
        os.replace(temporary, pointer)
        return True
    finally:
        if temporary.exists():
            temporary.unlink()


def _rollback_final(final_dir: Path, temp_dir: Path) -> None:
    output = temp_dir.parent.resolve(strict=True)
    if (
        final_dir.parent.resolve(strict=True) != output
        or temp_dir.parent.resolve(strict=True) != output
        or final_dir.name != temp_dir.name.replace(".tmp_run_", "run_", 1)
    ):
        raise RequiredCostPipelineError("refusing unsafe final-run rollback")
    if not final_dir.exists():
        return
    if final_dir.is_symlink() or not final_dir.is_dir() or temp_dir.exists():
        raise RequiredCostPipelineError("cannot safely roll final run back")
    final_dir.rename(temp_dir)


def _acquire_publication_lock(output_root: Path) -> tuple[Path, bytes]:
    lock = output_root / ".six_area_required_cost.publication.lock"
    token = secrets.token_hex(32).encode("ascii")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(lock, flags, 0o600)
    except FileExistsError as exc:
        raise RequiredCostPipelineError(
            "publication lock is already held or unsafe"
        ) from exc
    try:
        with os.fdopen(descriptor, "wb") as owner:
            written = owner.write(token)
            if written != len(token):
                raise OSError("publication lock token write was incomplete")
            owner.flush()
            os.fsync(owner.fileno())
    except BaseException:
        try:
            if lock.is_file() and not lock.is_symlink() and lock.read_bytes() == token:
                lock.unlink()
        finally:
            raise
    return lock, token


def _release_publication_lock(lock: Path, expected_token: bytes) -> None:
    try:
        observed_stat = os.lstat(lock)
    except OSError as exc:
        raise RequiredCostPipelineError(
            "publication lock ownership cannot be established"
        ) from exc
    if not stat.S_ISREG(observed_stat.st_mode) or stat.S_ISLNK(observed_stat.st_mode):
        raise RequiredCostPipelineError(
            "publication lock ownership cannot be established"
        )
    if lock.read_bytes() != expected_token:
        raise RequiredCostPipelineError(
            "publication lock token does not prove ownership"
        )
    lock.unlink()


def _run_locked(
    inputs: RequiredCostInputs, output: Path, run_id: str
) -> Path:
    temp_dir = output / f".tmp_run_{run_id}"
    final_dir = output / f"run_{run_id}"
    for candidate in (temp_dir, final_dir):
        candidate.resolve(strict=False).relative_to(output)
        if candidate.exists() or candidate.is_symlink():
            raise FileExistsError(f"refusing to overwrite run {run_id}")
    pointer = output / "canonical_run.json"
    previous_pointer = _pointer_state(pointer)
    temp_dir.mkdir()
    manifest_sha = _build_temporary_run(inputs, temp_dir, run_id)
    temporary_checks = validate_required_cost_contents(
        temp_dir, inputs.trusted_repo_root
    )
    if not _all_pass(temporary_checks):
        raise RequiredCostPipelineError(
            "independent validation failed for the temporary run"
        )
    temp_dir.rename(final_dir)
    published_payload: bytes | None = None
    pointer_replaced = False
    try:
        final_checks = validate_required_cost_contents(
            final_dir, inputs.trusted_repo_root
        )
        if not _all_pass(final_checks):
            raise RequiredCostPipelineError(
                "independent validation failed for the final run"
            )
        published_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        published_payload = _pointer_bytes(run_id, manifest_sha, published_at)
        _replace_pointer(
            output, published_payload, expected_previous=previous_pointer
        )
        pointer_replaced = True
        published_checks = validate_published_required_cost_run(
            final_dir, inputs.trusted_repo_root
        )
        if not _all_pass(published_checks):
            raise RequiredCostPipelineError(
                "independent validation failed after canonical publication"
            )
    except BaseException as primary:
        restore_error: BaseException | None = None
        try:
            if pointer_replaced and published_payload is not None:
                restored = _restore_pointer(
                    pointer,
                    previous_pointer,
                    expected_current=published_payload,
                )
                if not restored:
                    restore_error = RequiredCostPipelineError(
                        "canonical pointer changed concurrently during rollback"
                    )
        except BaseException as exc:
            restore_error = exc
        try:
            _rollback_final(final_dir, temp_dir)
        except BaseException as rollback_error:
            primary.rollback_error = rollback_error
        if restore_error is not None:
            primary.pointer_restore_error = restore_error
        raise
    return final_dir


def run_required_cost_pipeline(
    inputs: RequiredCostInputs,
    output_root: Path,
    run_id: str,
) -> Path:
    """Run an offline build while holding the cooperating publication lock."""
    if not isinstance(inputs, RequiredCostInputs):
        raise TypeError("inputs must be RequiredCostInputs")
    _validate_run_id(run_id)
    trusted = Path(inputs.trusted_repo_root)
    if trusted.is_symlink() or not trusted.exists() or not trusted.is_dir():
        raise ValueError("trusted repository root must be a regular directory")
    trusted = trusted.resolve(strict=True)
    output = Path(output_root)
    reject_legacy_required_cost_path(trusted, output)
    if output.exists() and output.is_symlink():
        raise ValueError("output_root must not be a symbolic link")
    output = output.resolve(strict=False)
    output.relative_to(trusted)
    output.mkdir(parents=True, exist_ok=True)
    if not output.is_dir():
        raise ValueError("output_root must be a directory")
    lock, token = _acquire_publication_lock(output)
    final_dir: Path | None = None
    try:
        final_dir = _run_locked(inputs, output, run_id)
    except BaseException as primary:
        try:
            _release_publication_lock(lock, token)
        except BaseException as release_error:
            primary.publication_lock_release_error = release_error
        raise
    try:
        _release_publication_lock(lock, token)
    except BaseException as release_error:
        assert final_dir is not None
        raise PublicationLockReleaseError(final_dir, release_error) from release_error
    assert final_dir is not None
    return final_dir

