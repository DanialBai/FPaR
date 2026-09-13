"""Atomic candidate build, read-only preflight, validation, and promotion for WP4."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import time
import uuid

import pandas as pd

from .aggregates import build_aggregate_bundle
from .artifacts import (
    DeterministicParquetSink,
    build_data_dictionary,
    build_formula_reference_cases,
    build_source_manifest,
    sha256_file,
    write_aggregate_pair,
    write_csv,
    write_notes,
    write_property_parquet,
    write_registry_copies,
    write_run_manifest,
)
from .config import (
    AGGREGATE_ARTIFACTS,
    BASELINE_BURDEN_COLUMNS,
    CANONICAL_EXPECTATIONS,
    DESIGN_PATH,
    OIL_RISK_COLUMNS,
    PLAN_PATH,
    PROPERTY_BATCH_SIZE,
    PROPERTY_OUTPUT_COLUMNS,
    REPO_ROOT,
    WP3_FACT_COLUMNS,
)
from .diagnostics import (
    PreflightReport,
    audit_fact_order,
    build_warning_inventory,
    projected_output_bytes,
)
from .eligibility import build_property_risk_eligibility
from .engine import (
    calculate_core_product_batch,
    calculate_oil_product,
    iter_complete_property_fact_batches,
)
from .income import attach_income_anchor, calculate_baseline_burden
from .independent import (
    independent_checks_frame,
    independent_summary,
    validate_independently,
)
from .inputs import RiskInputs, load_accepted_inputs
from .qa import checks_frame, qa_summary, run_hard_qa


_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}
_LOCK_NAME = ".six_area_income_linked_risk.publication.lock"


class RiskPipelineError(RuntimeError):
    """A hard WP4 gate prevented candidate publication or pointer promotion."""


def _validate_run_id(run_id: str) -> None:
    if (
        not isinstance(run_id, str)
        or not _RUN_ID.fullmatch(run_id)
        or run_id.endswith((".", " "))
        or run_id.upper().split(".", 1)[0] in _WINDOWS_RESERVED
    ):
        raise ValueError("run_id must be a non-empty filesystem-safe identifier")


def _expectations(inputs: RiskInputs):
    return inputs.qa_expectations or CANONICAL_EXPECTATIONS


def _trusted_output(inputs: RiskInputs, output_root: Path, *, create: bool) -> Path:
    if not isinstance(inputs, RiskInputs):
        raise TypeError("inputs must be RiskInputs")
    trusted = Path(inputs.trusted_repo_root)
    if trusted.is_symlink() or not trusted.is_dir():
        raise ValueError("trusted repository root must be a regular directory")
    trusted = trusted.resolve(strict=True)
    output = Path(output_root)
    if output.exists() and output.is_symlink():
        raise ValueError("output_root must not be a symbolic link")
    output = output.resolve(strict=False)
    output.relative_to(trusted)
    if create:
        output.mkdir(parents=True, exist_ok=True)
        if not output.is_dir():
            raise ValueError("output_root must be a directory")
    elif output.exists() and not output.is_dir():
        raise ValueError("output_root must be a directory when present")
    return output


def _acquire_lock(output: Path) -> tuple[Path, bytes]:
    lock = output / _LOCK_NAME
    token = secrets.token_hex(32).encode("ascii")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(lock, flags, 0o600)
    except FileExistsError as exc:
        raise RiskPipelineError("publication lock is already held or unsafe") from exc
    try:
        with os.fdopen(descriptor, "wb") as owner:
            if owner.write(token) != len(token):
                raise OSError("publication lock token write was incomplete")
            owner.flush()
            os.fsync(owner.fileno())
    except BaseException:
        if lock.is_file() and not lock.is_symlink() and lock.read_bytes() == token:
            lock.unlink()
        raise
    return lock, token


def _release_lock(lock: Path, token: bytes) -> None:
    observed = os.lstat(lock)
    if not stat.S_ISREG(observed.st_mode) or stat.S_ISLNK(observed.st_mode):
        raise RiskPipelineError("publication lock ownership cannot be established")
    if lock.read_bytes() != token:
        raise RiskPipelineError("publication lock token does not prove ownership")
    lock.unlink()


def _contexts(accepted, eligibility: pd.DataFrame) -> dict[str, pd.DataFrame]:
    status = eligibility.loc[
        :,
        ["property_id", "risk_estimability_status", "risk_estimability_reason_codes"],
    ]
    contexts = {}
    for anchor in ("msoa_mean", "msoa_upper", "msoa_lower"):
        attached = attach_income_anchor(
            accepted.baseline, accepted.lsoa_income, anchor
        ).merge(status, on="property_id", validate="one_to_one")
        contexts[anchor] = calculate_baseline_burden(attached).sort_values(
            "property_id", kind="mergesort"
        ).reset_index(drop=True)
    return contexts


def _current_rss() -> int:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return 0


def _peak_rss() -> int:
    try:
        import psutil

        memory = psutil.Process(os.getpid()).memory_info()
        return int(getattr(memory, "peak_wset", memory.rss))
    except Exception:
        return _current_rss()


def _existing_disk_anchor(path: Path) -> Path:
    candidate = Path(path)
    while not candidate.exists():
        if candidate.parent == candidate:
            raise ValueError("cannot resolve a disk anchor for output_root")
        candidate = candidate.parent
    return candidate


def run_risk_preflight(inputs: RiskInputs, output_root: Path) -> PreflightReport:
    """Read accepted inputs, run one bounded batch, and publish no artifact."""
    output = _trusted_output(inputs, output_root, create=False)
    if (output / _LOCK_NAME).exists() or (output / _LOCK_NAME).is_symlink():
        raise RiskPipelineError("preflight refuses an existing publication lock")
    accepted = load_accepted_inputs(inputs)
    expectations = _expectations(inputs)
    eligibility = build_property_risk_eligibility(
        accepted.baseline, accepted.lsoa_income, accepted.partial_fact_ids
    )
    facts = next(
        iter_complete_property_fact_batches(
            accepted.core_fact_path,
            record_batch_rows=PROPERTY_BATCH_SIZE * 48,
            logical_property_batch=PROPERTY_BATCH_SIZE,
        )
    )
    status = eligibility.loc[
        :,
        ["property_id", "risk_estimability_status", "risk_estimability_reason_codes"],
    ]
    central_attached = attach_income_anchor(
        accepted.baseline, accepted.lsoa_income, "msoa_mean"
    ).merge(status, on="property_id", validate="one_to_one")
    central_context = calculate_baseline_burden(central_attached).sort_values(
        "property_id", kind="mergesort"
    ).reset_index(drop=True)
    representative_ids = facts["property_id"].astype(str).drop_duplicates().tolist()
    representative_baseline = accepted.baseline.loc[
        accepted.baseline["property_id"].astype(str).isin(representative_ids)
    ].copy()
    representative_status = status.loc[
        status["property_id"].astype(str).isin(representative_ids)
    ].copy()
    started = time.perf_counter()
    representative_contexts = {
        "msoa_mean": central_context.loc[
            central_context["property_id"].astype(str).isin(representative_ids)
        ].copy()
    }
    for anchor in ("msoa_upper", "msoa_lower"):
        attached = attach_income_anchor(
            representative_baseline, accepted.lsoa_income, anchor
        ).merge(representative_status, on="property_id", validate="one_to_one")
        representative_contexts[anchor] = calculate_baseline_burden(attached).sort_values(
            "property_id", kind="mergesort"
        ).reset_index(drop=True)
    products = calculate_core_product_batch(facts, representative_contexts)
    elapsed = time.perf_counter() - started
    peak_memory = max(_peak_rss(), 1)

    core_audit = audit_fact_order(accepted.core_fact_path, rows_per_property=48)
    oil_audit = audit_fact_order(accepted.oil_fact_path, rows_per_property=2)
    representative_property_count = len(representative_ids)
    product_frames = {
        "core_risk": products.core_risk,
        "scenario_burdens": products.scenario_burdens,
        "income_sensitivity": products.income_sensitivity,
        "payment_sensitivity": products.payment_sensitivity,
        "price_comparison": products.price_geography_comparison,
    }
    projected_final = projected_output_bytes(
        product_frames,
        representative_properties=representative_property_count,
        total_properties=int(expectations.core_properties),
        coverage_frames=(eligibility, central_context),
    )
    projected_required = int(projected_final * 2.5)  # temp + final + 25% margin
    free_disk = int(shutil.disk_usage(_existing_disk_anchor(output)).free)
    warnings = build_warning_inventory(eligibility, central_context)
    hard_gate = bool(
        core_audit.globally_ordered
        and core_audit.complete_groups
        and core_audit.property_count == int(expectations.core_properties)
        and oil_audit.globally_ordered
        and oil_audit.complete_groups
        and oil_audit.property_count == int(expectations.oil_properties)
        and representative_property_count <= PROPERTY_BATCH_SIZE
        and free_disk >= projected_required
        and not (output / _LOCK_NAME).exists()
    )
    return PreflightReport(
        coverage_properties=int(len(eligibility)),
        core_properties=int(core_audit.property_count),
        oil_properties=int(oil_audit.property_count),
        partial_fact_properties=int(
            eligibility["risk_estimability_status"]
            .eq("partial_diagnostic_available_not_in_risk")
            .sum()
        ),
        unsupported_no_fact_properties=int(
            eligibility["risk_estimability_status"]
            .eq("unsupported_or_unpriced_not_estimable")
            .sum()
        ),
        lsoa_count=int(eligibility["lsoa21cd"].nunique()),
        lad_count=int(eligibility["ladcd"].nunique()),
        source_receipt_count=len(accepted.receipts),
        core_fact_audit=core_audit,
        oil_fact_audit=oil_audit,
        representative_property_count=int(representative_property_count),
        representative_fact_rows=int(len(facts)),
        representative_elapsed_seconds=float(elapsed),
        peak_memory_bytes=peak_memory,
        projected_final_output_bytes=int(projected_final),
        projected_required_disk_bytes=int(projected_required),
        free_disk_bytes=free_disk,
        warning_inventory=warnings,
        hard_gate_passed=hard_gate,
    )


def _build_notes(run_id: str) -> tuple[str, str, str, str]:
    build = f"""# Work Package 4 build notes

Candidate `{run_id}` is an offline deterministic six-area income-linked structural burden and fuel-price-risk build. It consumes only the accepted WP1 income layer and accepted WP3 method-specific SAP-reference cost facts.

The outputs are structural diagnostics, not observed bills or official fuel-poverty status. Partial and unsupported properties remain explicit and never receive zero or fallback risk. Hidden exposure is not evaluated in WP4.
"""
    validation = """# Work Package 4 validation notes

Candidate publication requires zero production hard-QA failures and zero independently reconstructed failures. The independent validator rehashes trusted sources and locally reconstructs eligibility, baseline burden, every central core and oil formula, scenario mechanisms, primary aggregate handoffs, privacy, and final artifact hashes.
"""
    interpretation = """# Construct interpretation

Every monetary input is a method-specific SAP-reference structural required-cost index. It is not a nominal contemporary household bill. The 10% threshold is a diagnostic energy-burden boundary, not the statutory English fuel-poverty measure. S3-minus-S4 is historical tariff-price buffering, not a causal policy effect.
"""
    handoff = """# WP5 hidden-exposure handoff

WP4 supplies the independently validated structural risk denominator and LSOA handoff only. Official fuel-poverty context is intentionally absent. WP5 must join it separately, predeclare the divergence construct, and keep continuous divergence distinct from any descriptive hidden-exposure class. No policy priority or intervention conclusion is licensed by WP4.
"""
    return build, validation, interpretation, handoff


def _aggregate_inputs(analytical: Path) -> dict[str, pd.DataFrame]:
    core_columns = [
        "property_id",
        "ladcd",
        "lsoa21cd",
        *(
            "sample_coverage",
            "sample_valid10",
            "sample_strict_uprn",
            "sample_valid10_strict_uprn",
        ),
        "inferred_method_class",
        "sap_version_transition_uncertain",
        "sap_zero_cost_flag",
        "price_geography",
        "payment_method",
        "income_anchor",
        "baseline_burden_P90",
        "FPaR_P90",
        "BurdenUpliftAtRisk_P90",
        "threshold_crossing_risk_gt_10",
        "new_threshold_crossing_prob_gt_10",
        "AGaR_P90",
    ]
    sensitivity_columns = [
        "property_id",
        "lsoa21cd",
        "income_anchor",
        "price_geography",
        "payment_method",
        "FPaR_P90",
    ]
    scenario_columns = [
        "property_id",
        "ladcd",
        "scenario_id",
        "scenario_role",
        "scenario_structural_required_cost_index",
        "scenario_burden_at_mean_income",
        "scenario_threshold_prob_gt_10",
        "scenario_AGaR_P90",
        "unit_electricity_burden_contribution",
        "unit_gas_burden_contribution",
        "unit_oil_burden_contribution",
        "standing_total_burden_contribution",
        "zero_floor_burden_contribution",
        "total_uplift_burden_contribution",
    ]
    return {
        "eligibility": pd.read_parquet(analytical / "property_risk_eligibility.parquet"),
        "baseline_burden": pd.read_parquet(
            analytical / "property_baseline_burden_metrics.parquet",
            columns=["property_id", "lsoa21cd", "baseline_burden_P90"],
        ),
        "core_risk": pd.read_parquet(
            analytical / "property_core_risk_metrics.parquet", columns=core_columns
        ),
        "income_sensitivity": pd.read_parquet(
            analytical / "property_income_sensitivity_metrics.parquet",
            columns=sensitivity_columns,
        ),
        "payment_sensitivity": pd.read_parquet(
            analytical / "property_payment_path_sensitivity_metrics.parquet",
            columns=sensitivity_columns,
        ),
        "price_comparison": pd.read_parquet(
            analytical / "property_price_geography_comparison.parquet"
        ),
        "oil_risk": pd.read_parquet(analytical / "property_oil_risk_metrics.parquet"),
        "scenario_burdens": pd.read_parquet(
            analytical / "property_core_scenario_burdens.parquet",
            columns=scenario_columns,
        ),
    }


def _qa_counts(summary: pd.DataFrame, prefix: str) -> dict[str, int]:
    return {
        f"{prefix}_{status}": int(
            summary.loc[summary["status"].eq(status), "count"].sum()
        )
        for status in ("PASS", "WARN", "FAIL")
    }


def _build_temporary_run(
    inputs: RiskInputs, temp_dir: Path, run_id: str
) -> str:
    accepted = load_accepted_inputs(inputs)
    expectations = _expectations(inputs)
    eligibility = build_property_risk_eligibility(
        accepted.baseline, accepted.lsoa_income, accepted.partial_fact_ids
    )
    contexts = _contexts(accepted, eligibility)
    analytical = temp_dir / "analytical"
    qa_dir = temp_dir / "qa"
    notes_dir = temp_dir / "notes"
    analytical.mkdir(parents=True, exist_ok=False)
    qa_dir.mkdir(parents=True, exist_ok=False)
    notes_dir.mkdir(parents=True, exist_ok=False)

    write_property_parquet(
        analytical / "property_risk_eligibility.parquet",
        eligibility.loc[:, PROPERTY_OUTPUT_COLUMNS["property_risk_eligibility.parquet"]],
        PROPERTY_OUTPUT_COLUMNS["property_risk_eligibility.parquet"],
    )
    write_property_parquet(
        analytical / "property_baseline_burden_metrics.parquet",
        contexts["msoa_mean"].loc[:, BASELINE_BURDEN_COLUMNS],
        BASELINE_BURDEN_COLUMNS,
    )

    streamed = {
        "core_risk": "property_core_risk_metrics.parquet",
        "scenario_burdens": "property_core_scenario_burdens.parquet",
        "income_sensitivity": "property_income_sensitivity_metrics.parquet",
        "payment_sensitivity": "property_payment_path_sensitivity_metrics.parquet",
        "price_geography_comparison": "property_price_geography_comparison.parquet",
    }
    with ExitStack() as stack:
        sinks = {
            field: stack.enter_context(
                DeterministicParquetSink(
                    analytical / name, PROPERTY_OUTPUT_COLUMNS[name]
                )
            )
            for field, name in streamed.items()
        }
        # Use the locked 10,000-property logical ceiling in production as well
        # as preflight.  Chunk-equivalence tests prove analytical identity;
        # the larger record batch removes avoidable inverse-CDF setup overhead.
        for facts in iter_complete_property_fact_batches(
            accepted.core_fact_path,
            record_batch_rows=PROPERTY_BATCH_SIZE * 48,
            logical_property_batch=PROPERTY_BATCH_SIZE,
        ):
            products = calculate_core_product_batch(facts, contexts)
            for field, sink in sinks.items():
                frame = getattr(products, field)
                name = streamed[field]
                sink.write(frame.loc[:, PROPERTY_OUTPUT_COLUMNS[name]])

    oil_facts = pd.read_parquet(
        accepted.oil_fact_path, columns=list(WP3_FACT_COLUMNS)
    )
    oil = calculate_oil_product(oil_facts, contexts["msoa_mean"])
    write_property_parquet(
        analytical / "property_oil_risk_metrics.parquet",
        oil.loc[:, OIL_RISK_COLUMNS],
        OIL_RISK_COLUMNS,
    )
    del oil_facts, oil
    gc.collect()

    aggregate_inputs = _aggregate_inputs(analytical)
    bundle = build_aggregate_bundle(
        **aggregate_inputs,
        dominant_method_min_support=(
            1 if not inputs.canonical else 20
        ),
    )
    for name in AGGREGATE_ARTIFACTS:
        write_aggregate_pair(temp_dir, name, getattr(bundle, name))

    write_registry_copies(
        temp_dir,
        {
            "metric_registry.csv": inputs.metric_registry,
            "scenario_mixture_registry.csv": inputs.scenario_mixture_registry,
            "income_anchor_registry.csv": inputs.income_anchor_registry,
            "eligibility_reason_registry.csv": inputs.eligibility_reason_registry,
        },
    )
    write_csv(qa_dir / "source_manifest.csv", build_source_manifest(accepted.receipts))
    write_csv(qa_dir / "formula_reference_cases.csv", build_formula_reference_cases())
    build, validation, interpretation, handoff = _build_notes(run_id)
    write_notes(
        temp_dir,
        build_notes=build,
        validation_notes=validation,
        construct_interpretation=interpretation,
        wp5_handoff=handoff,
    )
    write_csv(qa_dir / "data_dictionary.csv", build_data_dictionary(temp_dir))

    production_checks = run_hard_qa(temp_dir, expectations)
    production_summary = qa_summary(production_checks)
    write_csv(qa_dir / "qa_checks.csv", checks_frame(production_checks))
    write_csv(qa_dir / "qa_summary.csv", production_summary)
    if int(
        production_summary.loc[
            production_summary["status"].eq("FAIL"), "count"
        ].sum()
    ):
        raise RiskPipelineError("production hard QA failed")

    independent_checks = validate_independently(
        temp_dir,
        inputs=inputs,
        expectations=expectations,
        require_run_manifest=False,
        validate_pointer=False,
    )
    independent_frame = independent_checks_frame(independent_checks)
    write_csv(qa_dir / "independent_validation_summary.csv", independent_frame)
    if independent_frame["status"].eq("FAIL").any():
        raise RiskPipelineError("independent pre-manifest reconstruction failed")
    independent_counts = independent_summary(independent_checks)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return write_run_manifest(
        temp_dir,
        run_id=run_id,
        repo_root=inputs.trusted_repo_root,
        design_path=DESIGN_PATH if inputs.canonical else None,
        plan_path=PLAN_PATH if inputs.canonical else None,
        command=(
            "python scripts/build_six_area_income_linked_risk.py "
            f"--run-id {run_id}"
        ),
        timestamp_utc=timestamp,
        qa_counts={
            **_qa_counts(production_summary, "production"),
            **_qa_counts(independent_counts, "independent"),
        },
    )


def run_income_linked_risk_pipeline(
    inputs: RiskInputs, output_root: Path, run_id: str
) -> Path:
    """Build and atomically publish a validated noncanonical candidate run."""
    _validate_run_id(run_id)
    output = _trusted_output(inputs, output_root, create=True)
    final_dir = output / f"run_{run_id}"
    final_dir.resolve(strict=False).relative_to(output)
    if final_dir.exists() or final_dir.is_symlink():
        raise FileExistsError(f"refusing to overwrite run {run_id}")
    lock, token = _acquire_lock(output)
    # Keep the temporary leaf short enough for long Windows pytest/workspace roots.
    # The cryptographic suffix makes the directory unique without embedding run_id.
    temp_dir = output / f".tmp_wp4_{uuid.uuid4().hex[:12]}"
    try:
        if final_dir.exists() or final_dir.is_symlink():
            raise FileExistsError(f"refusing to overwrite run {run_id}")
        temp_dir.mkdir()
        _build_temporary_run(inputs, temp_dir, run_id)
        if final_dir.exists() or final_dir.is_symlink():
            raise FileExistsError(f"refusing to overwrite run {run_id}")
        temp_dir.rename(final_dir)
        final_checks = validate_independently(
            final_dir,
            inputs=inputs,
            expectations=_expectations(inputs),
            require_run_manifest=True,
            validate_pointer=False,
        )
        if independent_checks_frame(final_checks)["status"].eq("FAIL").any():
            final_dir.rename(temp_dir)
            raise RiskPipelineError("final-tree independent validation failed")
        return final_dir
    finally:
        _release_lock(lock, token)


def validate_risk_run(
    inputs: RiskInputs,
    run_dir: Path,
    *,
    validate_pointer: bool = False,
):
    """Read-only validation entry point used by the validator CLI."""
    run_dir = Path(run_dir)
    root = Path(inputs.trusted_repo_root).resolve(strict=True)
    resolved = run_dir.resolve(strict=True)
    resolved.relative_to(root)
    return validate_independently(
        resolved,
        inputs=inputs,
        expectations=_expectations(inputs),
        require_run_manifest=True,
        validate_pointer=validate_pointer,
    )


def _pointer_payload(run_id: str, manifest_sha: str) -> bytes:
    return json.dumps(
        {
            "published_at_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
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


def _replace_pointer(pointer: Path, payload: bytes, previous: bytes | None) -> None:
    if _pointer_state(pointer) != previous:
        raise RiskPipelineError("canonical pointer changed concurrently")
    temporary = pointer.with_name(f".tmp_canonical_{uuid.uuid4().hex}.json")
    try:
        temporary.write_bytes(payload)
        if _pointer_state(pointer) != previous:
            raise RiskPipelineError("canonical pointer changed before replacement")
        os.replace(temporary, pointer)
    finally:
        if temporary.exists():
            temporary.unlink()


def _restore_pointer(pointer: Path, previous: bytes | None, current: bytes) -> None:
    if _pointer_state(pointer) != current:
        raise RiskPipelineError("canonical pointer changed during rollback")
    if previous is None:
        pointer.unlink()
        return
    temporary = pointer.with_name(f".tmp_restore_{uuid.uuid4().hex}.json")
    try:
        temporary.write_bytes(previous)
        if _pointer_state(pointer) != current:
            raise RiskPipelineError("canonical pointer changed before rollback")
        os.replace(temporary, pointer)
    finally:
        if temporary.exists():
            temporary.unlink()


def promote_risk_run(
    inputs: RiskInputs, output_root: Path, run_id: str
) -> Path:
    """Promote exactly one explicitly named, fully validated final run."""
    _validate_run_id(run_id)
    output = _trusted_output(inputs, output_root, create=False)
    if not output.is_dir():
        raise FileNotFoundError("WP4 output root does not exist")
    final_dir = output / f"run_{run_id}"
    if not final_dir.is_dir() or final_dir.is_symlink():
        raise FileNotFoundError(f"named candidate run does not exist: {run_id}")
    lock, token = _acquire_lock(output)
    pointer = output / "canonical_run.json"
    previous = _pointer_state(pointer)
    payload: bytes | None = None
    try:
        checks = validate_risk_run(inputs, final_dir, validate_pointer=False)
        if independent_checks_frame(checks)["status"].eq("FAIL").any():
            raise RiskPipelineError("named candidate does not pass final validation")
        production = pd.read_csv(final_dir / "qa" / "qa_summary.csv")
        recorded_independent = pd.read_csv(
            final_dir / "qa" / "independent_validation_summary.csv"
        )
        if production.loc[production["status"].eq("FAIL"), "count"].sum() or recorded_independent[
            "status"
        ].eq("FAIL").any():
            raise RiskPipelineError("named candidate contains a recorded hard failure")
        manifest = final_dir / "qa" / "run_manifest.json"
        payload = _pointer_payload(run_id, sha256_file(manifest))
        _replace_pointer(pointer, payload, previous)
        published_checks = validate_risk_run(
            inputs, final_dir, validate_pointer=True
        )
        if independent_checks_frame(published_checks)["status"].eq("FAIL").any():
            _restore_pointer(pointer, previous, payload)
            raise RiskPipelineError("post-promotion pointer validation failed")
        return pointer
    finally:
        _release_lock(lock, token)
