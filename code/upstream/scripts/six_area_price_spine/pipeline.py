"""Build, independently validate, and atomically publish the price spine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
import uuid

import geopandas as gpd
import pandas as pd

from .artifacts import (
    build_data_dictionary,
    build_run_manifest,
    build_source_manifest,
    write_analytical_artifacts,
    write_restricted_artifacts,
)
from .carriers import (
    FOUNDATION_BRIDGE_COLUMNS,
    attach_carriers,
    build_property_price_region_bridge,
    load_carrier_crosswalk,
)
from .config import (
    CAP_PERIODS,
    PRICE_SCENARIOS,
    REPO_ROOT,
    SOURCE_CATALOG_COLUMNS,
    CapPeriod,
)
from .geography import (
    assign_postcode_regions,
    build_region_qa,
    load_dno_regions,
    load_filtered_onspd,
    load_foundation_postcodes,
    load_gsp_regions,
    validate_statistical_boundaries,
)
from .independent import (
    DESIGN_RELATIVE,
    PLAN_RELATIVE,
    reject_legacy_price_path,
    validate_price_spine_contents,
    validate_published_price_spine,
)
from .ofgem import build_context_rows, parse_ofgem_period
from .policy_oil import (
    build_oil_scenarios,
    load_desnz_heating_oil,
    load_epg_regional_rates,
)
from .prices import (
    assemble_regional_price_spine,
    build_common_reference,
    build_price_source_reconciliation,
    build_scenario_registry,
)
from .qa import QAExpectations, run_hard_qa
from .sources import SourceReceipt


_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}
_REGULATED_SOURCE_SCENARIOS = ("S0", "S1", "S2", "S3", "S6a", "S6b", "S6c")


class PriceSpinePipelineError(RuntimeError):
    """A hard QA or independent-validation failure prevented publication."""


class PublicationLockReleaseError(PriceSpinePipelineError):
    """Publication completed, but its cooperating lock could not be released."""

    def __init__(self, final_dir: Path, release_error: BaseException):
        super().__init__(
            "publication completed and validated, but publication lock "
            "release failed; the final run and canonical pointer remain "
            "published"
        )
        self.publication_completed = True
        self.final_dir = Path(final_dir)
        self.publication_lock_release_error = release_error


@dataclass(frozen=True)
class PriceSpineInputs:
    """Explicit, already-acquired inputs for one offline build."""

    foundation_master: Path
    source_catalog: Path
    carrier_crosswalk: Path
    gsp_crosswalk: Path
    external_root: Path
    trusted_repo_root: Path = REPO_ROOT
    canonical: bool = True
    qa_expectations: QAExpectations | None = None


def _validate_run_id(run_id: str) -> None:
    if (
        not isinstance(run_id, str)
        or not _RUN_ID.fullmatch(run_id)
        or run_id.endswith((".", " "))
        or run_id.upper().split(".", 1)[0] in _WINDOWS_RESERVED
    ):
        raise ValueError("run_id must be a non-empty filesystem-safe identifier")


def _trusted_root(path: Path) -> Path:
    supplied = Path(path)
    reject_legacy_price_path(REPO_ROOT, supplied)
    if supplied.is_symlink():
        raise ValueError("trusted repository root must not be a symbolic link")
    resolved = supplied.resolve(strict=True)
    reject_legacy_price_path(REPO_ROOT, resolved)
    if not resolved.is_dir():
        raise ValueError("trusted repository root must be a directory")
    return resolved


def _inside(root: Path, path: Path, *, file_required: bool = True) -> Path:
    root = Path(root).resolve()
    supplied = Path(path)
    reject_legacy_price_path(root, supplied)
    if supplied.is_symlink():
        raise ValueError("input paths must not be symbolic links")
    resolved = supplied.resolve(strict=file_required)
    resolved.relative_to(root)
    reject_legacy_price_path(root, resolved)
    if file_required and not resolved.is_file():
        raise FileNotFoundError(f"missing accepted input: {resolved}")
    return resolved


def _accepted_catalog(inputs: PriceSpineInputs) -> tuple[pd.DataFrame, dict[str, Path]]:
    trusted = _trusted_root(inputs.trusted_repo_root)
    catalog_path = _inside(trusted, inputs.source_catalog)
    catalog = pd.read_csv(catalog_path, dtype="string", keep_default_na=False)
    if tuple(catalog.columns) != SOURCE_CATALOG_COLUMNS:
        raise ValueError("source catalog schema differs from the locked contract")
    if catalog.empty or catalog["source_id"].duplicated().any():
        raise ValueError("source catalog IDs must be non-empty and unique")
    source_paths: dict[str, Path] = {}
    from .artifacts import sha256_file

    for row in catalog.itertuples(index=False):
        relative = Path(str(row.local_relative_path))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("catalog source paths must be repository relative")
        reject_legacy_price_path(trusted, relative)
        path = _inside(trusted, trusted / relative)
        try:
            accepted_size = int(row.accepted_bytes)
        except ValueError as exc:
            raise ValueError(
                f"source acceptance is incomplete: {row.source_id}"
            ) from exc
        accepted_hash = str(row.accepted_sha256)
        if (
            accepted_size <= 0
            or accepted_size != path.stat().st_size
            or not re.fullmatch(r"[0-9a-f]{64}", accepted_hash)
            or sha256_file(path) != accepted_hash
            or not re.fullmatch(r"https://\S+", str(row.source_url))
            or not re.fullmatch(
                r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                str(row.retrieved_at_utc),
            )
        ):
            raise ValueError(
                f"source acceptance does not match final bytes: {row.source_id}"
            )
        source_paths[str(row.source_id)] = path
    return catalog, source_paths


def _receipt(row, path: Path) -> SourceReceipt:
    return SourceReceipt(
        source_id=str(row.source_id),
        source_url=str(row.source_url),
        retrieved_at_utc=str(row.retrieved_at_utc),
        byte_size=int(row.accepted_bytes),
        sha256=str(row.accepted_sha256),
        destination=str(path),
    )


def _one_catalog_row(catalog: pd.DataFrame, family: str):
    selected = catalog.loc[catalog["source_family"].eq(family)]
    if len(selected) != 1:
        raise ValueError(f"source family must be unique: {family}")
    return next(selected.itertuples(index=False))


def _price_frames(
    catalog: pd.DataFrame, source_paths: dict[str, Path]
) -> dict[str, object]:
    parsed_all = []
    for row in catalog.loc[catalog["source_family"].eq("ofgem_cap")].itertuples(
        index=False
    ):
        period = CapPeriod(
            str(row.period_start),
            str(row.period_end),
            str(row.parser_family),
        )
        parsed_all.append(
            parse_ofgem_period(
                source_paths[str(row.source_id)],
                period,
                _receipt(row, source_paths[str(row.source_id)]),
            )
        )
    if len(parsed_all) != len(CAP_PERIODS):
        raise ValueError("source catalog must provide exactly 19 Ofgem periods")
    scenario_dates = {
        (scenario.period_start, scenario.period_end)
        for scenario in PRICE_SCENARIOS
        if scenario.scenario_id in _REGULATED_SOURCE_SCENARIOS
    }
    parsed_scenarios = [
        parsed
        for parsed in parsed_all
        if (parsed.period.period_start, parsed.period.period_end) in scenario_dates
    ]
    s3 = next(
        parsed
        for parsed in parsed_scenarios
        if parsed.period.period_start == "2022-10-01"
    )
    epg_row = _one_catalog_row(catalog, "govuk_epg")
    epg = load_epg_regional_rates(
        source_paths[str(epg_row.source_id)], s3.regional_rows
    )
    oil_row = _one_catalog_row(catalog, "desnz_oil")
    oil = build_oil_scenarios(
        load_desnz_heating_oil(source_paths[str(oil_row.source_id)])
    )
    regional = assemble_regional_price_spine(parsed_scenarios, epg, oil)
    common = build_common_reference(regional)
    return {
        "parsed_all": parsed_all,
        "parsed_scenarios": parsed_scenarios,
        "epg": epg,
        "oil": oil,
        "regional": regional,
        "common": common,
        "context": build_context_rows(parsed_all),
        "reconciliation": build_price_source_reconciliation(
            parsed_scenarios,
            epg,
            oil,
            regional,
            common,
        ),
    }


def _geography_frames(
    inputs: PriceSpineInputs,
    catalog: pd.DataFrame,
    source_paths: dict[str, Path],
) -> dict[str, pd.DataFrame]:
    trusted = _trusted_root(inputs.trusted_repo_root)
    foundation_path = _inside(trusted, inputs.foundation_master)
    carrier_path = _inside(trusted, inputs.carrier_crosswalk)
    gsp_crosswalk_path = _inside(trusted, inputs.gsp_crosswalk)
    external_root = _inside(
        trusted, inputs.external_root, file_required=False
    )
    if not external_root.is_dir() or external_root.is_symlink():
        raise ValueError("external_root must be a trusted existing directory")

    foundation = pd.read_parquet(
        foundation_path, columns=list(FOUNDATION_BRIDGE_COLUMNS)
    )
    reviewed_crosswalk = load_carrier_crosswalk(carrier_path)
    carriers = attach_carriers(foundation, reviewed_crosswalk)
    foundation_postcodes = load_foundation_postcodes(foundation_path)
    foundation_geography = foundation_postcodes[
        [
            "postcode_norm",
            "foundation_lsoa21cd",
            "foundation_msoa21cd",
            "foundation_ladcd",
        ]
    ].drop_duplicates()
    if foundation_geography["postcode_norm"].duplicated().any():
        raise ValueError("one postcode maps to conflicting foundation geography")
    requirements = foundation[["property_id", "postcode_norm"]].merge(
        carriers[["property_id", "price_region_required_flag"]],
        on="property_id",
        how="left",
        validate="one_to_one",
    )
    requirements = (
        requirements.groupby("postcode_norm", as_index=False)[
            "price_region_required_flag"
        ]
        .max()
    )
    onspd_path = _inside(
        trusted,
        external_root
        / "filtered"
        / "onspd_six_area_postcodes.parquet",
    )
    onspd = load_filtered_onspd(onspd_path)
    if set(onspd["postcode_norm"]) != set(foundation_geography["postcode_norm"]):
        raise ValueError("filtered ONSPD and foundation postcode keys differ")
    postcode_points = onspd.merge(
        foundation_geography,
        on="postcode_norm",
        how="left",
        validate="one_to_one",
    ).merge(
        requirements,
        on="postcode_norm",
        how="left",
        validate="one_to_one",
    )
    postcode_points = gpd.GeoDataFrame(
        postcode_points, geometry="geometry", crs=onspd.crs
    )
    gsp_crosswalk = pd.read_csv(gsp_crosswalk_path)
    dno_path = _inside(
        trusted,
        source_paths[
            str(_one_catalog_row(catalog, "neso_dno").source_id)
        ],
    )
    gsp_path = _inside(
        trusted,
        source_paths[
            str(_one_catalog_row(catalog, "neso_gsp").source_id)
        ],
    )
    dno = load_dno_regions(dno_path, gsp_crosswalk)
    gsp = load_gsp_regions(gsp_path, gsp_crosswalk)
    assigned = assign_postcode_regions(postcode_points, dno, gsp)
    bridge = build_property_price_region_bridge(
        foundation,
        carriers,
        assigned,
        reviewed_crosswalk=reviewed_crosswalk,
    )
    region_qa_bridge = bridge.merge(
        foundation[["property_id", "postcode_norm"]],
        on="property_id",
        how="left",
        validate="one_to_one",
    )
    lsoa_qa, lad_qa = build_region_qa(region_qa_bridge)
    boundary_rows = catalog.loc[catalog["source_family"].eq("ons_boundary")]
    lsoa_row = boundary_rows.loc[
        boundary_rows["source_id"].eq("ons_lsoa_2021_bgc_v5")
    ]
    lad_row = boundary_rows.loc[
        boundary_rows["source_id"].eq("ons_lad_2024_bgc")
    ]
    if len(lsoa_row) != 1 or len(lad_row) != 1:
        raise ValueError("statistical boundary sources are incomplete")
    lsoa_boundary_path = _inside(
        trusted,
        source_paths[str(lsoa_row.iloc[0]["source_id"])],
    )
    lad_boundary_path = _inside(
        trusted,
        source_paths[str(lad_row.iloc[0]["source_id"])],
    )
    lsoa_boundaries = gpd.read_file(
        lsoa_boundary_path
    ).to_crs("EPSG:27700")
    lad_boundaries = gpd.read_file(
        lad_boundary_path
    ).to_crs("EPSG:27700")
    statistical_audit = validate_statistical_boundaries(
        assigned, lsoa_boundaries, lad_boundaries
    )
    from .artifacts import RESTRICTED_COLUMNS

    restricted = pd.DataFrame(assigned).loc[:, list(RESTRICTED_COLUMNS)]
    return {
        "foundation": foundation,
        "reviewed_crosswalk": reviewed_crosswalk,
        "bridge": bridge,
        "lsoa_qa": lsoa_qa,
        "lad_qa": lad_qa,
        "restricted": restricted,
        "statistical_audit": statistical_audit,
    }


def _git_state(repo_root: Path) -> tuple[str, bool]:
    try:
        head = subprocess.run(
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
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PriceSpinePipelineError("unable to record repository Git state") from exc
    if not re.fullmatch(r"[0-9a-fA-F]{40}", head):
        raise PriceSpinePipelineError("repository Git HEAD is invalid")
    return head, dirty


def _build_temporary_run(
    inputs: PriceSpineInputs, temp_dir: Path, run_id: str
) -> str:
    """Build the complete temporary tree and return Task 8's manifest hash."""
    catalog, source_paths = _accepted_catalog(inputs)
    price = _price_frames(catalog, source_paths)
    geography = _geography_frames(inputs, catalog, source_paths)
    metadata = {
        str(row.source_id): {
            "source_url": str(row.source_url),
            "retrieved_at_utc": str(row.retrieved_at_utc),
        }
        for row in catalog.itertuples(index=False)
    }
    source_manifest = build_source_manifest(
        temp_dir, source_paths, metadata=metadata
    )
    scenario_registry = build_scenario_registry()
    checks = run_hard_qa(
        source_manifest=source_manifest,
        regional_price_spine=price["regional"],
        common_price_spine=price["common"],
        contextual_timeline=price["context"],
        property_bridge=geography["bridge"],
        postcode_crosswalk=geography["restricted"],
        lsoa_region_qa=geography["lsoa_qa"],
        lad_region_qa=geography["lad_qa"],
        fuel_carrier_crosswalk=geography["reviewed_crosswalk"],
        scenario_registry=scenario_registry,
        price_source_reconciliation=price["reconciliation"],
        official_epg_rows=price["epg"],
        foundation_fuel_evidence=geography["foundation"][
            ["property_id", "main_fuel"]
        ],
        authoritative_carrier_crosswalk=geography["reviewed_crosswalk"],
        statistical_boundary_audit=geography["statistical_audit"],
        foundation_row_count=len(geography["foundation"]),
        canonical=inputs.canonical,
        expectations=inputs.qa_expectations,
    )
    failures = [check for check in checks if check.status == "FAIL"]
    if failures:
        raise PriceSpinePipelineError(
            f"hard QA failure: {len(failures)} publication gates failed"
        )
    artifacts = {
        "regional_price_spine": price["regional"],
        "six_lad_common_price_spine": price["common"],
        "contextual_cap_period_timeline": price["context"],
        "property_price_region_bridge": geography["bridge"],
        "lsoa_price_region_qa": geography["lsoa_qa"],
        "lad_price_region_qa": geography["lad_qa"],
        "fuel_carrier_crosswalk": geography["reviewed_crosswalk"],
        "scenario_registry": scenario_registry,
        "price_source_reconciliation": price["reconciliation"],
    }
    write_analytical_artifacts(
        temp_dir,
        artifacts,
        checks=checks,
        build_notes=(
            "# Six-area price-spine build\n\n"
            "All sources were acquired before this offline build. No network "
            "request, proxy tariff, fallback parser, intervention scenario, "
            "or legacy Westminster price output was used.\n"
        ),
        validation_notes=(
            "# Independent validation\n\n"
            "The independent validator is executed against the temporary tree, "
            "again after the atomic final-directory rename, and once more after "
            "the canonical pointer is atomically replaced.\n"
        ),
    )
    write_restricted_artifacts(temp_dir, geography["restricted"])
    build_data_dictionary(temp_dir, artifacts)
    trusted = _trusted_root(inputs.trusted_repo_root)
    design = _inside(trusted, trusted / DESIGN_RELATIVE)
    plan = _inside(trusted, trusted / PLAN_RELATIVE)
    head, dirty = _git_state(REPO_ROOT)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _, manifest_sha = build_run_manifest(
        temp_dir,
        run_id=run_id,
        command=subprocess.list2cmdline(
            [
                "build_six_area_price_spine",
                "--foundation-master",
                str(inputs.foundation_master),
                "--source-catalog",
                str(inputs.source_catalog),
                "--carrier-crosswalk",
                str(inputs.carrier_crosswalk),
                "--gsp-crosswalk",
                str(inputs.gsp_crosswalk),
                "--external-root",
                str(inputs.external_root),
                "--output-root",
                str(temp_dir.parent),
                "--run-id",
                run_id,
            ]
        ),
        timestamp_utc=timestamp,
        git_head=head,
        git_dirty=dirty,
        design_path=design,
        plan_path=plan,
        source_manifest=source_manifest,
        checks=checks,
    )
    return manifest_sha


def _all_pass(checks) -> bool:
    return bool(checks) and all(check.status != "FAIL" for check in checks)


def _pointer_bytes(
    run_id: str, manifest_sha: str, published_at: str
) -> bytes:
    payload = {
        "published_at_utc": published_at,
        "qa_status": "PASS",
        "relative_path": f"run_{run_id}",
        "run_id": run_id,
        "run_manifest_sha256": manifest_sha,
    }
    return json.dumps(
        payload,
        ensure_ascii=False,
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
    output_root: Path,
    payload: bytes,
    *,
    expected_previous: bytes | None,
) -> None:
    pointer = output_root / "canonical_run.json"
    if _pointer_state(pointer) != expected_previous:
        raise PriceSpinePipelineError(
            "canonical pointer changed concurrently before publication"
        )
    temporary = output_root / f".tmp_canonical_run_{uuid.uuid4().hex}.json"
    try:
        temporary.write_bytes(payload)
        if _pointer_state(pointer) != expected_previous:
            raise PriceSpinePipelineError(
                "canonical pointer changed concurrently before replacement"
            )
        os.replace(temporary, pointer)
    finally:
        if temporary.exists():
            temporary.unlink()


def _restore_pointer(
    pointer: Path,
    previous: bytes | None,
    *,
    expected_current: bytes,
) -> bool:
    try:
        if _pointer_state(pointer) != expected_current:
            return False
    except (OSError, ValueError):
        return False
    if previous is None:
        if _pointer_state(pointer) == expected_current:
            pointer.unlink()
            return True
        return False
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
        raise PriceSpinePipelineError("refusing unsafe final-run cleanup")
    if not final_dir.exists() and not final_dir.is_symlink():
        return
    if not temp_dir.exists() and not temp_dir.is_symlink():
        try:
            final_dir.rename(temp_dir)
            return
        except FileExistsError:
            pass
    if final_dir.is_symlink() or final_dir.is_file():
        final_dir.unlink()
    elif final_dir.is_dir():
        shutil.rmtree(final_dir)
    if final_dir.exists() or final_dir.is_symlink():
        raise PriceSpinePipelineError("failed to unpublish final run directory")


def _same_regular_file(
    created: os.stat_result, observed: os.stat_result
) -> bool:
    return bool(
        stat.S_ISREG(created.st_mode)
        and stat.S_ISREG(observed.st_mode)
        and not stat.S_ISLNK(observed.st_mode)
        and os.path.samestat(created, observed)
    )


def _cleanup_failed_publication_lock(
    lock: Path,
    created: os.stat_result,
    token: bytes,
    written: int,
) -> tuple[bool, tuple[BaseException, ...]]:
    """Delete only the failed attempt's unchanged inode and token bytes."""
    errors: list[BaseException] = []
    try:
        before_read = os.lstat(lock)
    except FileNotFoundError:
        return True, ()
    except BaseException as exc:
        return False, (exc,)
    if not _same_regular_file(created, before_read):
        return False, ()
    expected = token if written == len(token) else token[:written]
    try:
        observed_token = lock.read_bytes()
    except FileNotFoundError:
        return True, ()
    except BaseException as exc:
        return False, (exc,)
    try:
        before_unlink = os.lstat(lock)
    except FileNotFoundError:
        return True, ()
    except BaseException as exc:
        return False, (exc,)
    if (
        observed_token != expected
        or not _same_regular_file(created, before_unlink)
        or not os.path.samestat(before_read, before_unlink)
    ):
        return False, ()
    try:
        lock.unlink()
    except FileNotFoundError:
        return True, ()
    except BaseException as exc:
        errors.append(exc)
        return False, tuple(errors)
    return True, ()


def _recover_failed_publication_lock(
    *,
    owner,
    close_attempted: bool,
    lock: Path,
    created: os.stat_result | None,
    token: bytes,
    written: int,
) -> tuple[bool, tuple[BaseException, ...], bool]:
    """Collect every recovery failure without masking the first failure."""
    errors: list[BaseException] = []
    if not close_attempted:
        try:
            owner.close()
        except BaseException as exc:
            errors.append(exc)
    try:
        owner_closed = bool(owner.closed)
    except BaseException as exc:
        errors.append(exc)
        owner_closed = False
    cleanup_completed = False
    if owner_closed and created is not None:
        try:
            cleanup_completed, cleanup_errors = (
                _cleanup_failed_publication_lock(
                    lock, created, token, written
                )
            )
            errors.extend(cleanup_errors)
        except BaseException as exc:
            errors.append(exc)
    elif owner_closed:
        errors.append(
            PriceSpinePipelineError(
                "publication lock cleanup identity is unavailable"
            )
        )
    return cleanup_completed, tuple(errors), owner_closed


def _attach_acquisition_recovery(
    primary: BaseException,
    *,
    owner,
    cleanup_completed: bool,
    cleanup_errors: tuple[BaseException, ...],
    owner_closed: bool,
) -> None:
    primary.publication_lock_cleanup_completed = cleanup_completed
    primary.publication_lock_cleanup_errors = cleanup_errors
    if not owner_closed:
        primary.publication_lock_owner = owner
    if cleanup_errors:
        primary.__cause__ = cleanup_errors[0]
        primary.__suppress_context__ = True


def _exclusive_publication_lock_opener(path, flags):
    return os.open(path, flags | getattr(os, "O_BINARY", 0), 0o600)


def _acquire_publication_lock(output_root: Path) -> tuple[Path, bytes]:
    """Acquire the lock shared by cooperating price-spine publishers."""
    lock = output_root / ".six_area_price_spine.publication.lock"
    token = secrets.token_hex(32).encode("ascii")
    try:
        owner = io.FileIO(
            lock,
            mode="xb",
            opener=_exclusive_publication_lock_opener,
        )
    except FileExistsError as exc:
        raise PriceSpinePipelineError(
            "publication lock is already held or unsafe"
        ) from exc
    except OSError as primary:
        path_exists = True
        try:
            lock.lstat()
        except OSError:
            path_exists = False
        if path_exists:
            raise PriceSpinePipelineError(
                "publication lock is already held or unsafe"
            ) from primary
        primary.publication_lock_cleanup_completed = False
        primary.publication_lock_cleanup_errors = ()
        raise
    except BaseException as primary:
        primary.publication_lock_cleanup_completed = False
        primary.publication_lock_cleanup_errors = ()
        raise
    written = 0
    created: os.stat_result | None = None
    close_attempted = False
    try:
        created = os.fstat(owner.fileno())
        while written < len(token):
            count = owner.write(token[written:])
            if (
                not isinstance(count, int)
                or isinstance(count, bool)
                or count <= 0
                or count > len(token) - written
            ):
                raise OSError("publication lock token write was incomplete")
            written += count
        owner.flush()
        os.fsync(owner.fileno())
        close_attempted = True
        owner.close()
        if not owner.closed:
            raise PriceSpinePipelineError(
                "publication lock owner did not close"
            )
    except BaseException as primary:
        try:
            cleanup_completed, cleanup_errors, owner_closed = (
                _recover_failed_publication_lock(
                    owner=owner,
                    close_attempted=close_attempted,
                    lock=lock,
                    created=created,
                    token=token,
                    written=written,
                )
            )
        except BaseException as recovery_error:
            cleanup_completed = False
            cleanup_errors = (recovery_error,)
            owner_closed = False
        _attach_acquisition_recovery(
            primary,
            owner=owner,
            cleanup_completed=cleanup_completed,
            cleanup_errors=cleanup_errors,
            owner_closed=owner_closed,
        )
        raise
    return lock, token


def _release_publication_lock(lock: Path, expected_token: bytes) -> None:
    """Remove a cooperating publisher's lock only with its exact token."""
    if lock.is_symlink() or not lock.is_file():
        raise PriceSpinePipelineError(
            "publication lock ownership cannot be established"
        )
    try:
        observed = lock.read_bytes()
    except OSError as exc:
        raise PriceSpinePipelineError(
            "publication lock ownership cannot be established"
        ) from exc
    if observed != expected_token:
        raise PriceSpinePipelineError(
            "publication lock token does not prove ownership"
        )
    lock.unlink()


def _run_price_spine_locked(
    inputs: PriceSpineInputs, output: Path, run_id: str
) -> Path:
    temp_dir = output / f".tmp_run_{run_id}"
    final_dir = output / f"run_{run_id}"
    for candidate in (temp_dir, final_dir):
        candidate.resolve(strict=False).relative_to(output)
        if candidate.exists() or candidate.is_symlink():
            raise FileExistsError(f"Refusing to overwrite run {run_id}")
    pointer = output / "canonical_run.json"
    if pointer.is_symlink():
        raise ValueError("canonical pointer must not be a symbolic link")
    if pointer.exists() and not pointer.is_file():
        raise ValueError("canonical pointer must be a regular file")
    previous_pointer = pointer.read_bytes() if pointer.exists() else None
    temp_dir.mkdir()
    manifest_sha = _build_temporary_run(inputs, temp_dir, run_id)
    temporary_checks = validate_price_spine_contents(
        temp_dir, inputs.trusted_repo_root
    )
    if not _all_pass(temporary_checks):
        raise PriceSpinePipelineError(
            "independent validation failed for the temporary run"
        )
    temp_dir.rename(final_dir)
    published_payload: bytes | None = None
    pointer_replaced = False
    try:
        final_checks = validate_price_spine_contents(
            final_dir, inputs.trusted_repo_root
        )
        if not _all_pass(final_checks):
            raise PriceSpinePipelineError(
                "independent validation failed for the final run"
            )
        published_at = datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        published_payload = _pointer_bytes(run_id, manifest_sha, published_at)
        _replace_pointer(
            output,
            published_payload,
            expected_previous=previous_pointer,
        )
        pointer_replaced = True
        published_checks = validate_published_price_spine(
            final_dir, inputs.trusted_repo_root
        )
        if not _all_pass(published_checks):
            raise PriceSpinePipelineError(
                "independent validation failed after canonical publication"
            )
    except Exception:
        try:
            if pointer_replaced and published_payload is not None:
                _restore_pointer(
                    pointer,
                    previous_pointer,
                    expected_current=published_payload,
                )
        finally:
            _rollback_final(final_dir, temp_dir)
        raise
    return final_dir


def run_price_spine(
    inputs: PriceSpineInputs, output_root: Path, run_id: str
) -> Path:
    """Validate and publish while holding the cooperating-publisher lock.

    The lock serialises callers of this pipeline from the first canonical
    pointer read through validation and any rollback.  It cannot protect
    against a malicious process that writes ``canonical_run.json`` directly;
    the expected-byte checks retain fail-closed behaviour for that case.
    """
    if not isinstance(inputs, PriceSpineInputs):
        raise TypeError("inputs must be PriceSpineInputs")
    _validate_run_id(run_id)
    trusted = _trusted_root(inputs.trusted_repo_root)
    for candidate in (
        inputs.foundation_master,
        inputs.source_catalog,
        inputs.carrier_crosswalk,
        inputs.gsp_crosswalk,
        inputs.external_root,
        output_root,
    ):
        reject_legacy_price_path(trusted, candidate)
    output = Path(output_root)
    if output.exists() and output.is_symlink():
        raise ValueError("output_root must not be a symbolic link")
    output = output.resolve(strict=False)
    reject_legacy_price_path(trusted, output)
    output.mkdir(parents=True, exist_ok=True)
    lock, token = _acquire_publication_lock(output)
    try:
        final_dir = _run_price_spine_locked(inputs, output, run_id)
    except BaseException as primary_error:
        try:
            _release_publication_lock(lock, token)
        except BaseException as release_error:
            primary_error.publication_lock_release_error = release_error
            primary_error.__cause__ = release_error
            primary_error.__suppress_context__ = True
        raise
    try:
        _release_publication_lock(lock, token)
    except BaseException as release_error:
        raise PublicationLockReleaseError(
            final_dir, release_error
        ) from release_error
    return final_dir
