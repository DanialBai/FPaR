"""End-to-end orchestration for the six-area EPC certificate foundation."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import __version__
from .config import (
    AREA_SPECS,
    CERTIFICATE_SOURCE_COLUMNS,
    EXPECTED_RAW_CERTIFICATE_ROWS,
    REQUIRED_ANALYTICAL_FIELDS,
    SAMPLE_FLAG_FIELDS,
    SNAPSHOT_DATE,
    AreaSpec,
)
from .geography import (
    attach_geography,
    build_geography_qa,
    load_relevant_postcode_lookup,
    load_reference_area_geographies,
)
from .identity import resolve_property_identity
from .io import inventory_raw_inputs, stage_certificates_by_lad
from .qa import (
    build_foundation_checks,
    qa_csv_headers_have_no_direct_identifiers,
    qa_frame,
    qa_summary,
)
from .samples import (
    build_analytical_master,
    build_attrition_table,
    build_sample_membership,
)
from .selection import (
    HARD_EXCLUSION_FLAG_FIELDS,
    build_hard_exclusion_flags,
    derive_sample_time_flags,
    select_latest_certificate,
)


DIRECT_IDENTIFIER_COLUMNS = {
    "address",
    "address1",
    "address2",
    "address3",
    "postcode",
    "posttown",
    "uprn",
    "uprn_norm",
    "uprn_source",
    "address_key",
}


class PipelineQAFailure(RuntimeError):
    """Raised when a temporary run has one or more hard QA failures."""


class _ParquetAppender:
    """Append pandas frames to one schema-stable Parquet file."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer: pq.ParquetWriter | None = None
        self._schema: pa.Schema | None = None
        self._empty_template: pd.DataFrame | None = None

    def append(self, frame: pd.DataFrame) -> None:
        if self._empty_template is None:
            self._empty_template = frame.iloc[0:0].copy()
        if frame.empty:
            return
        normalised = frame.copy()
        for field in normalised.select_dtypes(include=["object"]).columns:
            normalised[field] = normalised[field].astype("string")
        table = pa.Table.from_pandas(
            normalised, preserve_index=False
        ).replace_schema_metadata(None)
        if self._writer is None:
            self._schema = table.schema
            self._writer = pq.ParquetWriter(
                self.path,
                self._schema,
                compression="zstd",
            )
        else:
            if table.schema.names != self._schema.names:
                raise ValueError(f"Parquet append schema names differ for {self.path}")
            if table.schema != self._schema:
                table = table.cast(self._schema, safe=False)
        self._writer.write_table(table)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        elif self._empty_template is not None:
            self._empty_template.to_parquet(
                self.path, index=False, compression="zstd"
            )


def _schema_manifest(area_specs: Sequence[AreaSpec]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "lad_code": area.lad_code,
                "column_position": position,
                "column_name": field,
            }
            for area in area_specs
            for position, field in enumerate(CERTIFICATE_SOURCE_COLUMNS, start=1)
        ]
    )


def _git_state(repo_root: Path) -> tuple[str, bool]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def _iter_parquet_row_groups(path: Path, columns: Iterable[str] | None = None):
    parquet_file = pq.ParquetFile(path)
    for row_group in range(parquet_file.num_row_groups):
        yield parquet_file.read_row_group(row_group, columns=columns).to_pandas()


def _parquet_rows(path: Path) -> int:
    return int(pq.ParquetFile(path).metadata.num_rows)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _hard_exclusion_summary(
    selected: pd.DataFrame,
    area_specs: Sequence[AreaSpec],
) -> pd.DataFrame:
    rows = []
    for area in area_specs:
        group = selected.loc[selected["source_lad_code"].eq(area.lad_code)]
        for reason in HARD_EXCLUSION_FLAG_FIELDS:
            rows.append(
                {
                    "source_lad_code": area.lad_code,
                    "reason": reason,
                    "selected_properties": len(group),
                    "excluded_properties": int(group[reason].fillna(False).sum()),
                    "rate_of_selected": (
                        float(group[reason].fillna(False).mean()) if len(group) else 0.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def _sanitise_master(master: pd.DataFrame) -> pd.DataFrame:
    return master.drop(
        columns=[field for field in DIRECT_IDENTIFIER_COLUMNS if field in master.columns]
    )


def _data_dictionary_from_parquet(path: Path) -> pd.DataFrame:
    schema = pq.read_schema(path)
    return pd.DataFrame(
        {
            "field": schema.names,
            "parquet_type": [str(field.type) for field in schema],
            "direct_identifier": [
                field.lower() in DIRECT_IDENTIFIER_COLUMNS for field in schema.names
            ],
        }
    )


def run_certificate_foundation(
    *,
    raw_root: Path | str,
    postcode_lookup: Path | str,
    output_root: Path | str,
    run_id: str,
    snapshot_date=SNAPSHOT_DATE,
    certificate_chunk_size: int = 100_000,
    postcode_chunk_size: int = 500_000,
    area_specs: Sequence[AreaSpec] = AREA_SPECS,
    expected_raw_certificate_rows: int = EXPECTED_RAW_CERTIFICATE_ROWS,
    enforce_reference_geography: bool = True,
) -> Path:
    """Build, QA, and atomically publish a certificates-only EPC run."""

    if not run_id or any(character in run_id for character in "\\/:"):
        raise ValueError("run_id must be a non-empty filesystem-safe identifier")
    raw_root = Path(raw_root).resolve()
    postcode_lookup = Path(postcode_lookup).resolve()
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = output_root / f".tmp_run_{run_id}"
    final_dir = output_root / f"run_{run_id}"
    if temp_dir.exists() or final_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing temporary or final run for {run_id}"
        )
    started_at = datetime.now(timezone.utc)

    manifest_dir = temp_dir / "manifest"
    restricted_dir = temp_dir / "restricted"
    analytical_dir = temp_dir / "analytical"
    qa_dir = temp_dir / "qa"
    staged_dir = restricted_dir / "certificates_by_lad"
    hard_clean_dir = restricted_dir / "hard_clean_by_lad"
    for directory in (manifest_dir, restricted_dir, analytical_dir, qa_dir):
        directory.mkdir(parents=True, exist_ok=True)

    inventory = inventory_raw_inputs(
        raw_root, area_specs=area_specs, chunk_size=certificate_chunk_size
    )
    inventory.to_csv(manifest_dir / "raw_file_manifest.csv", index=False)
    _schema_manifest(area_specs).to_csv(
        manifest_dir / "raw_schema_manifest.csv", index=False
    )
    staged_paths = stage_certificates_by_lad(
        raw_root,
        staged_dir,
        area_specs=area_specs,
        chunk_size=certificate_chunk_size,
    )

    crosswalk_writer = _ParquetAppender(
        restricted_dir / "certificate_property_crosswalk.parquet"
    )
    ambiguity_writer = _ParquetAppender(restricted_dir / "identity_ambiguities.parquet")
    event_log_writer = _ParquetAppender(
        restricted_dir / "selection_event_exclusion_log.parquet"
    )
    selected_writer = _ParquetAppender(
        restricted_dir / "latest_certificates_pre_exclusion.parquet"
    )
    hard_writer = _ParquetAppender(restricted_dir / "hard_exclusion_log.parquet")

    seen_certificate_numbers: set[str] = set()
    staged_certificate_numbers_unique = True
    no_older_certificate_fallback = True
    identity_qa_parts = []
    candidate_postcodes: set[str] = set()
    hard_clean_paths: dict[str, Path] = {}

    for area, staged_path in zip(area_specs, staged_paths):
        minimal_columns = [
            "certificate_number",
            "source_lad_code",
            "source_row_number",
            "address_key",
            "uprn_norm",
            "effective_lodgement_date",
            "lodgement_datetime",
        ]
        identity_input = pd.read_parquet(staged_path, columns=minimal_columns)
        certificate_numbers = identity_input["certificate_number"].astype("string")
        local_duplicates = certificate_numbers.isna().any() or certificate_numbers.duplicated().any()
        current_set = set(certificate_numbers.dropna().astype(str))
        cross_lad_duplicates = bool(seen_certificate_numbers.intersection(current_set))
        staged_certificate_numbers_unique &= not (
            local_duplicates or cross_lad_duplicates
        )
        seen_certificate_numbers.update(current_set)

        crosswalk, unresolved, identity_qa = resolve_property_identity(identity_input)
        crosswalk_writer.append(crosswalk)
        ambiguity_writer.append(unresolved)
        identity_qa_parts.append(identity_qa)

        history = identity_input.loc[
            :,
            [
                "certificate_number",
                "source_lad_code",
                "source_row_number",
                "effective_lodgement_date",
                "lodgement_datetime",
            ],
        ].merge(
            crosswalk.loc[
                :,
                [
                    "certificate_number",
                    "source_lad_code",
                    "source_row_number",
                    "property_id",
                ],
            ],
            on=["certificate_number", "source_lad_code", "source_row_number"],
            how="left",
            validate="one_to_one",
        )
        selected_minimal, event_log = select_latest_certificate(
            history,
            snapshot_date=snapshot_date,
            return_event_log=True,
        )
        event_log_writer.append(event_log)
        if selected_minimal["property_id"].duplicated().any():
            no_older_certificate_fallback = False
        selected_mapping = selected_minimal.loc[
            :, ["certificate_number", "property_id"]
        ].merge(
            crosswalk.loc[:, ["certificate_number", "identity_method"]],
            on="certificate_number",
            how="left",
            validate="one_to_one",
        )
        selected_ids = set(selected_mapping["certificate_number"].astype(str))

        hard_clean_path = hard_clean_dir / f"{area.lad_code}.parquet"
        hard_clean_appender = _ParquetAppender(hard_clean_path)
        recovered_selected = 0
        for chunk in _iter_parquet_row_groups(staged_path):
            selected_chunk = chunk.loc[
                chunk["certificate_number"].astype(str).isin(selected_ids)
            ].copy()
            if selected_chunk.empty:
                continue
            selected_chunk = selected_chunk.merge(
                selected_mapping,
                on="certificate_number",
                how="left",
                validate="one_to_one",
            )
            selected_chunk = derive_sample_time_flags(
                selected_chunk, snapshot_date=snapshot_date
            )
            selected_chunk = build_hard_exclusion_flags(selected_chunk)
            selected_chunk["selected_latest_flag"] = True
            selected_writer.append(selected_chunk)
            hard_rows = selected_chunk.loc[selected_chunk["hard_exclusion_any"]].copy()
            hard_writer.append(hard_rows)
            hard_clean = selected_chunk.loc[~selected_chunk["hard_exclusion_any"]].copy()
            hard_clean_appender.append(hard_clean)
            candidate_postcodes.update(
                hard_clean["postcode_norm"].dropna().astype(str).tolist()
            )
            recovered_selected += len(selected_chunk)
        hard_clean_appender.close()
        hard_clean_paths[area.lad_code] = hard_clean_path
        if recovered_selected != len(selected_mapping):
            no_older_certificate_fallback = False

    for writer in (
        crosswalk_writer,
        ambiguity_writer,
        event_log_writer,
        selected_writer,
        hard_writer,
    ):
        writer.close()

    identity_qa = pd.concat(identity_qa_parts, ignore_index=True)
    lookup = load_relevant_postcode_lookup(
        postcode_lookup,
        candidate_postcodes,
        chunk_size=postcode_chunk_size,
    )
    reference_geography = load_reference_area_geographies(
        postcode_lookup,
        [area.lad_code for area in area_specs],
        chunk_size=postcode_chunk_size,
    )
    lookup.to_parquet(
        restricted_dir / "relevant_postcode_lookup.parquet",
        index=False,
        compression="zstd",
    )
    reference_geography.to_parquet(
        restricted_dir / "reference_area_geographies.parquet",
        index=False,
        compression="zstd",
    )

    geography_assignment_writer = _ParquetAppender(
        restricted_dir / "geography_assignment_status.parquet"
    )
    geography_exclusion_writer = _ParquetAppender(
        restricted_dir / "geography_exclusion_log.parquet"
    )
    eligibility_writer = _ParquetAppender(
        restricted_dir / "analytical_eligibility_exclusion_log.parquet"
    )
    master_path = analytical_dir / "epc_property_master.parquet"
    membership_path = analytical_dir / "sample_membership.parquet"
    master_writer = _ParquetAppender(master_path)
    membership_writer = _ParquetAppender(membership_path)

    for area in area_specs:
        hard_clean_path = hard_clean_paths[area.lad_code]
        for hard_clean_chunk in _iter_parquet_row_groups(hard_clean_path):
            attached = attach_geography(hard_clean_chunk, lookup)
            geography_assignment_writer.append(
                attached.loc[
                    :,
                    [
                        "property_id",
                        "source_lad_code",
                        "geography_status",
                        "lsoa21cd",
                        "msoa21cd",
                        "ladcd",
                    ],
                ]
            )
            master, _, geography_exclusions, eligibility_exclusions = (
                build_analytical_master(attached)
            )
            geography_exclusion_writer.append(geography_exclusions)
            eligibility_writer.append(eligibility_exclusions)
            membership_writer.append(build_sample_membership(master))
            master_writer.append(_sanitise_master(master))

    for writer in (
        geography_assignment_writer,
        geography_exclusion_writer,
        eligibility_writer,
        master_writer,
        membership_writer,
    ):
        writer.close()

    crosswalk_for_qa = pd.read_parquet(
        restricted_dir / "certificate_property_crosswalk.parquet",
        columns=["source_lad_code", "property_id"],
    )
    selected_columns = [
        "property_id",
        "certificate_number",
        "source_lad_code",
        "effective_lodgement_date",
        "hard_exclusion_any",
        *HARD_EXCLUSION_FLAG_FIELDS,
    ]
    selected_for_qa = pd.read_parquet(
        restricted_dir / "latest_certificates_pre_exclusion.parquet",
        columns=selected_columns,
    )
    geography_for_qa = pd.read_parquet(
        restricted_dir / "geography_assignment_status.parquet"
    )
    eligibility_for_qa = pd.read_parquet(
        restricted_dir / "analytical_eligibility_exclusion_log.parquet",
        columns=["source_lad_code", "property_id"],
    )
    master_qa_columns = list(
        dict.fromkeys(
            [
                *REQUIRED_ANALYTICAL_FIELDS,
                "hard_exclusion_any",
                *SAMPLE_FLAG_FIELDS,
            ]
        )
    )
    master_for_qa = pd.read_parquet(master_path, columns=master_qa_columns)
    membership = pd.read_parquet(membership_path)
    attrition = build_attrition_table(
        inventory,
        crosswalk_for_qa,
        selected_for_qa,
        geography_for_qa,
        eligibility_for_qa,
        master_for_qa,
    )
    geography_qa = build_geography_qa(
        geography_for_qa, reference_geography=reference_geography
    )

    inventory.loc[
        :,
        ["lad_code", "area_label", "row_count", "column_count", "size_bytes"],
    ].to_csv(qa_dir / "raw_inventory_by_lad.csv", index=False)
    identity_qa.to_csv(qa_dir / "identity_qa_by_lad.csv", index=False)
    _hard_exclusion_summary(selected_for_qa, area_specs).to_csv(
        qa_dir / "hard_exclusion_by_lad_reason.csv", index=False
    )
    geography_qa.to_csv(qa_dir / "geography_qa_by_lad.csv", index=False)
    attrition.to_csv(qa_dir / "sample_attrition_by_lad_stage.csv", index=False)
    _data_dictionary_from_parquet(master_path).to_csv(
        qa_dir / "data_dictionary.csv", index=False
    )
    (qa_dir / "run_notes.md").write_text(
        "# EPC certificate foundation run\n\n"
        "This run processes certificates only. Recommendation files were not read, "
        "linked, parsed or used for sample inclusion. Full address and UPRN fields "
        "are confined to ignored restricted outputs.\n",
        encoding="utf-8",
    )

    headers_safe = qa_csv_headers_have_no_direct_identifiers(qa_dir)
    checks = build_foundation_checks(
        inventory=inventory,
        crosswalk=crosswalk_for_qa,
        selected=selected_for_qa,
        master=master_for_qa,
        membership=membership,
        attrition=attrition,
        geography_qa=geography_qa,
        expected_raw_certificate_rows=expected_raw_certificate_rows,
        snapshot_date=snapshot_date,
        staged_certificate_numbers_unique=staged_certificate_numbers_unique,
        no_older_certificate_fallback=no_older_certificate_fallback,
        qa_summaries_have_no_direct_identifiers=headers_safe,
        enforce_reference_geography=enforce_reference_geography,
    )
    checks_frame = qa_frame(checks)
    checks_frame.to_csv(qa_dir / "qa_checks.csv", index=False)
    summary = qa_summary(checks)
    _write_json(qa_dir / "qa_summary.json", summary)

    completed_at = datetime.now(timezone.utc)
    repo_root = Path(__file__).resolve().parents[2]
    git_commit, git_dirty = _git_state(repo_root)
    output_paths = sorted(
        path.relative_to(temp_dir).as_posix()
        for path in temp_dir.rglob("*")
        if path.is_file()
    )
    output_row_counts = {
        path.relative_to(temp_dir).as_posix(): _parquet_rows(path)
        for path in temp_dir.rglob("*.parquet")
        if path.is_file()
    }
    import pyarrow

    manifest = {
        "pipeline_version": __version__,
        "run_id": run_id,
        "snapshot_date": str(pd.Timestamp(snapshot_date).date()),
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "pyarrow_version": pyarrow.__version__,
        "raw_file_sha256": dict(
            zip(inventory["relative_path"], inventory["sha256"])
        ),
        "raw_row_counts": dict(zip(inventory["lad_code"], inventory["row_count"])),
        "expected_raw_certificate_rows": expected_raw_certificate_rows,
        "enforce_reference_geography": enforce_reference_geography,
        "recommendations_processed": False,
        "output_relative_paths": output_paths,
        "output_row_counts": output_row_counts,
        "qa_pass_count": summary["PASS"],
        "qa_warn_count": summary["WARN"],
        "qa_fail_count": summary["FAIL"],
        "git_commit_at_run_start": git_commit,
        "git_dirty_at_run_start": git_dirty,
    }
    _write_json(manifest_dir / "run_manifest.json", manifest)

    if summary["FAIL"]:
        raise PipelineQAFailure(
            f"Run {run_id} has {summary['FAIL']} hard QA failure(s); retained at {temp_dir}"
        )
    temp_dir.rename(final_dir)
    _write_json(
        output_root / "canonical_run.json",
        {
            "run_id": run_id,
            "relative_path": final_dir.name,
            "published_at_utc": completed_at.isoformat(),
            "recommendations_processed": False,
        },
    )
    return final_dir


def validate_published_run(run_dir: Path | str):
    """Independently recompute post-build hard checks without modifying outputs."""

    run_dir = Path(run_dir).resolve()
    manifest = json.loads(
        (run_dir / "manifest" / "run_manifest.json").read_text(encoding="utf-8")
    )
    inventory = pd.read_csv(run_dir / "manifest" / "raw_file_manifest.csv")
    crosswalk_path = run_dir / "restricted" / "certificate_property_crosswalk.parquet"
    crosswalk = pd.read_parquet(crosswalk_path)
    selected_path = run_dir / "restricted" / "latest_certificates_pre_exclusion.parquet"
    selected = pd.read_parquet(
        selected_path,
        columns=[
            "property_id",
            "certificate_number",
            "source_lad_code",
            "effective_lodgement_date",
            "hard_exclusion_any",
            *HARD_EXCLUSION_FLAG_FIELDS,
        ],
    )
    master_path = run_dir / "analytical" / "epc_property_master.parquet"
    master = pd.read_parquet(
        master_path,
        columns=list(
            dict.fromkeys(
                [
                    *REQUIRED_ANALYTICAL_FIELDS,
                    "hard_exclusion_any",
                    *SAMPLE_FLAG_FIELDS,
                ]
            )
        ),
    )
    membership = pd.read_parquet(run_dir / "analytical" / "sample_membership.parquet")
    attrition = pd.read_csv(run_dir / "qa" / "sample_attrition_by_lad_stage.csv")
    geography_qa = pd.read_csv(run_dir / "qa" / "geography_qa_by_lad.csv")

    staged_unique = True
    seen: set[str] = set()
    latest_matches = True
    selected_by_lad = {
        lad: set(group["certificate_number"].astype(str))
        for lad, group in selected.groupby("source_lad_code")
    }
    for staged_path in sorted(
        (run_dir / "restricted" / "certificates_by_lad").glob("*.parquet")
    ):
        lad = staged_path.stem
        staged = pd.read_parquet(
            staged_path,
            columns=[
                "certificate_number",
                "source_lad_code",
                "source_row_number",
                "effective_lodgement_date",
                "lodgement_datetime",
            ],
        )
        identifiers = staged["certificate_number"].astype("string")
        current = set(identifiers.dropna().astype(str))
        staged_unique &= not identifiers.isna().any()
        staged_unique &= not identifiers.duplicated().any()
        staged_unique &= not bool(seen.intersection(current))
        seen.update(current)
        lad_crosswalk = crosswalk.loc[
            crosswalk["source_lad_code"].eq(lad),
            [
                "certificate_number",
                "source_lad_code",
                "source_row_number",
                "property_id",
            ],
        ]
        history = staged.merge(
            lad_crosswalk,
            on=["certificate_number", "source_lad_code", "source_row_number"],
            how="left",
            validate="one_to_one",
        )
        recomputed = select_latest_certificate(
            history, snapshot_date=manifest["snapshot_date"]
        )
        latest_matches &= set(recomputed["certificate_number"].astype(str)) == selected_by_lad.get(lad, set())

    return build_foundation_checks(
        inventory=inventory,
        crosswalk=crosswalk,
        selected=selected,
        master=master,
        membership=membership,
        attrition=attrition,
        geography_qa=geography_qa,
        expected_raw_certificate_rows=int(manifest["expected_raw_certificate_rows"]),
        snapshot_date=manifest["snapshot_date"],
        staged_certificate_numbers_unique=staged_unique,
        no_older_certificate_fallback=latest_matches,
        qa_summaries_have_no_direct_identifiers=qa_csv_headers_have_no_direct_identifiers(
            run_dir / "qa"
        ),
        enforce_reference_geography=bool(manifest["enforce_reference_geography"]),
    )
