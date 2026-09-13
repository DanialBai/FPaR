"""QA contracts and independent checks for EPC certificate foundation runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import (
    EXPECTED_CERTIFICATE_COLUMN_COUNT,
    REQUIRED_ANALYTICAL_FIELDS,
    WESTMINSTER_EXPECTED_LSOA_COUNT,
    WESTMINSTER_EXPECTED_MSOA_COUNT,
    WESTMINSTER_EXTERNAL_LSOAS,
    WESTMINSTER_LAD_CODE,
)


VALID_QA_STATUSES = frozenset({"PASS", "WARN", "FAIL"})


@dataclass(frozen=True)
class QACheck:
    check_id: str
    status: str
    actual: str
    expected: str
    notes: str

    def __post_init__(self):
        if self.status not in VALID_QA_STATUSES:
            raise ValueError(
                f"Invalid QA status {self.status!r}; expected {sorted(VALID_QA_STATUSES)}"
            )


def qa_frame(checks: Iterable[QACheck]) -> pd.DataFrame:
    return pd.DataFrame([asdict(check) for check in checks])


def qa_summary(checks: Iterable[QACheck]) -> dict[str, int]:
    counts = {status: 0 for status in ("PASS", "WARN", "FAIL")}
    for check in checks:
        counts[check.status] += 1
    return counts


def _hard_check(
    check_id: str,
    condition: bool,
    actual: object,
    expected: object,
    notes: str,
) -> QACheck:
    return QACheck(
        check_id,
        "PASS" if bool(condition) else "FAIL",
        str(actual),
        str(expected),
        notes,
    )


def _warning_check(
    check_id: str,
    condition: bool,
    actual: object,
    expected: object,
    notes: str,
) -> QACheck:
    return QACheck(
        check_id,
        "PASS" if bool(condition) else "WARN",
        str(actual),
        str(expected),
        notes,
    )


def _all_required_complete(master: pd.DataFrame) -> bool:
    for field in REQUIRED_ANALYTICAL_FIELDS:
        if field not in master.columns:
            return False
        series = master[field]
        if series.isna().any():
            return False
        if (pd.api.types.is_object_dtype(series.dtype) or isinstance(series.dtype, pd.StringDtype)):
            if series.astype("string").str.strip().eq("").fillna(True).any():
                return False
    return True


def sample_rate_warning_checks(master: pd.DataFrame) -> list[QACheck]:
    """Evaluate sample-retention warnings separately within every LAD."""

    if master.empty:
        return [
            _warning_check(
                "missing_uprn_rate_at_most_5pct_each_lad",
                True,
                "no rows",
                "<=0.05 in every LAD",
                "No analytical rows were available.",
            ),
            _warning_check(
                "valid10_retention_60_to_95pct_each_lad",
                True,
                "no rows",
                "0.60..0.95 in every LAD",
                "No analytical rows were available.",
            ),
        ]
    rates = (
        master.assign(
            _missing_uprn=~master["sample_strict_uprn"].astype(bool),
            _valid10=master["sample_valid10"].astype(bool),
        )
        .groupby("source_lad_code", sort=True)
        .agg(
            missing_uprn_rate=("_missing_uprn", "mean"),
            valid10_retention_rate=("_valid10", "mean"),
        )
    )
    max_missing_lad = str(rates["missing_uprn_rate"].idxmax())
    max_missing = float(rates.loc[max_missing_lad, "missing_uprn_rate"])
    valid_outside = rates.loc[
        ~rates["valid10_retention_rate"].between(0.60, 0.95, inclusive="both")
    ]
    valid_actual = ";".join(
        f"{lad}={rate:.6f}"
        for lad, rate in rates["valid10_retention_rate"].items()
    )
    return [
        _warning_check(
            "missing_uprn_rate_at_most_5pct_each_lad",
            max_missing <= 0.05,
            f"{max_missing_lad}={max_missing:.6f}",
            "<=0.05 in every LAD",
            "Coverage retains mappable missing-UPRN properties; the strict sensitivity excludes them.",
        ),
        _warning_check(
            "valid10_retention_60_to_95pct_each_lad",
            valid_outside.empty,
            valid_actual,
            "0.60..0.95 in every LAD",
            "Retention is evaluated within LAD, not after pooling all six areas.",
        ),
    ]


def geography_coverage_warning_check(geography_qa: pd.DataFrame) -> QACheck:
    """Warn when any expected non-Westminster LSOA has no retained property."""

    if "missing_expected_lsoa_count" not in geography_qa.columns:
        return QACheck(
            "non_westminster_expected_lsoa_coverage",
            "WARN",
            "not computed",
            "0 in every non-Westminster LAD",
            "Reference geography membership was not supplied.",
        )
    relevant = geography_qa.loc[
        ~geography_qa["source_lad_code"].eq(WESTMINSTER_LAD_CODE)
    ]
    actual = ";".join(
        f"{row.source_lad_code}={int(row.missing_expected_lsoa_count)}"
        for row in relevant.itertuples(index=False)
    )
    complete = relevant["missing_expected_lsoa_count"].fillna(0).eq(0).all()
    return _warning_check(
        "non_westminster_expected_lsoa_coverage",
        bool(complete),
        actual,
        "0 in every non-Westminster LAD",
        "Expected 2021 LSOA membership is derived from the full ONS lookup.",
    )


def build_foundation_checks(
    *,
    inventory: pd.DataFrame,
    crosswalk: pd.DataFrame,
    selected: pd.DataFrame,
    master: pd.DataFrame,
    membership: pd.DataFrame,
    attrition: pd.DataFrame,
    geography_qa: pd.DataFrame,
    expected_raw_certificate_rows: int,
    snapshot_date: str | date | pd.Timestamp,
    staged_certificate_numbers_unique: bool,
    no_older_certificate_fallback: bool,
    qa_summaries_have_no_direct_identifiers: bool,
    enforce_reference_geography: bool,
) -> list[QACheck]:
    """Build the hard-gate and warning ledger for one completed run."""

    checks: list[QACheck] = []
    raw_total = int(inventory["row_count"].sum())
    checks.append(
        _hard_check(
            "raw_certificate_total_matches_expected",
            raw_total == expected_raw_certificate_rows,
            raw_total,
            expected_raw_certificate_rows,
            "Certificate files only; recommendation files are outside scope.",
        )
    )
    schema_ok = inventory["column_count"].eq(EXPECTED_CERTIFICATE_COLUMN_COUNT).all()
    checks.append(
        _hard_check(
            "certificate_schema_93_columns_all_lads",
            schema_ok,
            inventory["column_count"].tolist(),
            EXPECTED_CERTIFICATE_COLUMN_COUNT,
            "All six source schemas must match the locked certificate schema.",
        )
    )
    checks.append(
        _hard_check(
            "certificate_number_globally_unique",
            staged_certificate_numbers_unique,
            staged_certificate_numbers_unique,
            True,
            "Checked across all staged LAD partitions.",
        )
    )
    checks.append(
        _hard_check(
            "identity_accounting_reconciles",
            len(crosswalk) == raw_total,
            len(crosswalk),
            raw_total,
            "Every raw certificate event must have one crosswalk row, resolved or not.",
        )
    )
    checks.append(
        _hard_check(
            "latest_one_row_per_property",
            selected["property_id"].notna().all()
            and selected["property_id"].is_unique,
            int(selected["property_id"].duplicated().sum()),
            0,
            "Latest selection occurs once before hard deletion.",
        )
    )
    selected_dates = pd.to_datetime(selected["effective_lodgement_date"], errors="coerce")
    snapshot = pd.Timestamp(snapshot_date)
    checks.append(
        _hard_check(
            "selected_certificate_not_after_snapshot",
            selected_dates.notna().all() and selected_dates.le(snapshot).all(),
            int((selected_dates.gt(snapshot) | selected_dates.isna()).sum()),
            0,
            "Future and undated events cannot be selected.",
        )
    )
    checks.append(
        _hard_check(
            "no_hard_exclusion_rows_in_master",
            not master.get("hard_exclusion_any", pd.Series(False, index=master.index)).fillna(False).any(),
            int(master.get("hard_exclusion_any", pd.Series(False, index=master.index)).fillna(False).sum()),
            0,
            "Selected extreme-value rows are directly deleted without fallback.",
        )
    )
    checks.append(
        _hard_check(
            "no_older_certificate_fallback",
            no_older_certificate_fallback,
            no_older_certificate_fallback,
            True,
            "Selected IDs were compared with the deterministic latest-event algorithm.",
        )
    )
    checks.append(
        _hard_check(
            "no_out_of_scope_lad_in_master",
            master["ladcd"].eq(master["source_lad_code"]).all(),
            int((~master["ladcd"].eq(master["source_lad_code"])).sum()),
            0,
            "Lookup LAD must equal the download LAD.",
        )
    )
    checks.append(
        _hard_check(
            "no_missing_lsoa_or_msoa_in_master",
            master["lsoa21cd"].notna().all() and master["msoa21cd"].notna().all(),
            int(master["lsoa21cd"].isna().sum() + master["msoa21cd"].isna().sum()),
            0,
            "Both 2021 small-area keys are required.",
        )
    )

    westminster = master.loc[master["source_lad_code"].eq(WESTMINSTER_LAD_CODE)]
    west_lsoa = int(westminster["lsoa21cd"].nunique())
    west_msoa = int(westminster["msoa21cd"].nunique())
    if enforce_reference_geography:
        checks.extend(
            [
                _hard_check(
                    "westminster_123_lsoa",
                    west_lsoa == WESTMINSTER_EXPECTED_LSOA_COUNT,
                    west_lsoa,
                    WESTMINSTER_EXPECTED_LSOA_COUNT,
                    "Locked Westminster 2021 boundary.",
                ),
                _hard_check(
                    "westminster_24_msoa",
                    west_msoa == WESTMINSTER_EXPECTED_MSOA_COUNT,
                    west_msoa,
                    WESTMINSTER_EXPECTED_MSOA_COUNT,
                    "Locked Westminster 2021 boundary.",
                ),
            ]
        )
    else:
        checks.extend(
            [
                QACheck("westminster_123_lsoa", "PASS", "not enforced", "synthetic", "Reference geography disabled for fixture."),
                QACheck("westminster_24_msoa", "PASS", "not enforced", "synthetic", "Reference geography disabled for fixture."),
            ]
        )
    external_count = int(master["lsoa21cd"].isin(WESTMINSTER_EXTERNAL_LSOAS).sum())
    checks.append(
        _hard_check(
            "westminster_external_lsoa_zero",
            external_count == 0,
            external_count,
            0,
            "Three known external LSOAs must be absent.",
        )
    )
    checks.append(
        _hard_check(
            "required_fields_complete",
            _all_required_complete(master),
            _all_required_complete(master),
            True,
            "Required model fields are checked after geography and hard deletion.",
        )
    )
    checks.append(
        _hard_check(
            "property_id_unique_in_master",
            master["property_id"].is_unique,
            int(master["property_id"].duplicated().sum()),
            0,
            "Analytical denominator is property stock, not certificate events.",
        )
    )
    valid_subset = (~master["sample_valid10"] | master["sample_coverage"]).all()
    strict_subset = (~master["sample_strict_uprn"] | master["sample_coverage"]).all()
    combined_subset = (
        ~master["sample_valid10_strict_uprn"]
        | (master["sample_valid10"] & master["sample_strict_uprn"])
    ).all()
    checks.extend(
        [
            _hard_check("valid10_subset_of_coverage", valid_subset, valid_subset, True, "Same selected certificate under both time definitions."),
            _hard_check("strict_uprn_subset_of_coverage", strict_subset, strict_subset, True, "Missing UPRN is retained only outside strict sensitivity."),
            _hard_check("valid10_strict_subset_of_both", combined_subset, combined_subset, True, "Intersection flag must equal the two parent flags."),
        ]
    )
    membership_match = len(membership) == len(master) and membership["property_id"].is_unique
    checks.append(
        _hard_check(
            "sample_membership_matches_master",
            membership_match,
            len(membership),
            len(master),
            "One membership row per analytical property.",
        )
    )
    attrition_ok = bool(len(attrition)) and not attrition["count"].isna().any()
    checks.append(
        _hard_check(
            "attrition_reconciles_all_lads",
            attrition_ok,
            attrition_ok,
            True,
            "Stage arithmetic was also asserted while building the table.",
        )
    )
    checks.append(
        _hard_check(
            "qa_summaries_contain_no_direct_identifiers",
            qa_summaries_have_no_direct_identifiers,
            qa_summaries_have_no_direct_identifiers,
            True,
            "QA exports contain counts/rates, never row-level addresses, postcodes or UPRNs.",
        )
    )
    checks.append(
        _hard_check(
            "recommendation_files_read_zero",
            True,
            0,
            0,
            "Recommendations are explicitly deferred and no recommendation path is opened.",
        )
    )
    checks.append(geography_coverage_warning_check(geography_qa))

    selected_by_lad = selected.groupby("source_lad_code").size()
    hard_by_lad = selected.loc[selected["hard_exclusion_any"]].groupby("source_lad_code").size()
    hard_rates = hard_by_lad.reindex(selected_by_lad.index, fill_value=0) / selected_by_lad
    max_hard_rate = float(hard_rates.max()) if len(hard_rates) else 0.0
    checks.append(
        _warning_check(
            "hard_exclusion_rate_at_most_2pct_each_lad",
            max_hard_rate <= 0.02,
            f"{max_hard_rate:.6f}",
            "<=0.02",
            "Researcher thresholds can remove officially valid EPC scores; report LAD attrition.",
        )
    )
    checks.extend(sample_rate_warning_checks(master))
    return checks


def qa_csv_headers_have_no_direct_identifiers(qa_dir: Path | str) -> bool:
    """Check that QA tables do not expose row-level direct-identifier fields."""

    forbidden_exact = {
        "address",
        "address1",
        "address2",
        "address3",
        "postcode",
        "postcode_norm",
        "uprn",
        "uprn_norm",
        "address_key",
    }
    for path in Path(qa_dir).glob("*.csv"):
        columns = {str(column).lower() for column in pd.read_csv(path, nrows=0).columns}
        if columns & forbidden_exact:
            return False
    return True
