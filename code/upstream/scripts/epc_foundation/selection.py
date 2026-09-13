"""Latest-certificate selection, validity, and locked hard exclusions."""

from __future__ import annotations

from datetime import date

import pandas as pd

from .config import (
    COMPONENT_COST_FIELDS,
    CURRENT_COST_FIELDS,
    EFFICIENCY_SCORE_FIELDS,
    ENERGY_CONSUMPTION_FIELDS,
    MAX_COMPONENT_OR_TOTAL_COST_GBP,
    MAX_FLOOR_AREA_M2,
    MAX_RETAINED_EFFICIENCY_SCORE,
    POTENTIAL_COST_FIELDS,
)


HARD_EXCLUSION_FLAG_FIELDS = (
    "exclude_negative_component_cost",
    "exclude_component_cost_gt_10000",
    "exclude_current_total_cost_gt_10000",
    "exclude_potential_total_cost_gt_10000",
    "exclude_efficiency_score_gt_100",
    "exclude_negative_energy_consumption",
    "exclude_floor_area_outside_0_1000",
)


def _timestamp(value: str | date | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)
    return timestamp.normalize()


def select_latest_certificate(
    frame: pd.DataFrame,
    *,
    snapshot_date: str | date | pd.Timestamp,
    return_event_log: bool = False,
):
    """Select one latest known certificate per resolved property.

    Events after the snapshot, without a usable date, or without a resolved
    property identity are logged before selection. No data-quality hard
    exclusion is evaluated here, which prevents fallback to older certificates.
    """

    required = {"property_id", "certificate_number", "effective_lodgement_date"}
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"Selection input is missing columns: {sorted(missing)}")

    work = frame.copy()
    work["effective_lodgement_date"] = pd.to_datetime(
        work["effective_lodgement_date"], errors="coerce"
    ).dt.normalize()
    snapshot = _timestamp(snapshot_date)

    missing_identity = work["property_id"].isna()
    missing_date = work["effective_lodgement_date"].isna()
    after_snapshot = work["effective_lodgement_date"].gt(snapshot).fillna(False)
    ineligible = missing_identity | missing_date | after_snapshot

    event_log = work.loc[ineligible].copy()
    event_log["selection_event_exclusion_reason"] = ""
    event_log.loc[missing_identity.loc[ineligible], "selection_event_exclusion_reason"] = (
        "unresolved_identity"
    )
    event_log.loc[
        (~missing_identity & missing_date).loc[ineligible],
        "selection_event_exclusion_reason",
    ] = "missing_certificate_date"
    event_log.loc[
        (~missing_identity & ~missing_date & after_snapshot).loc[ineligible],
        "selection_event_exclusion_reason",
    ] = "after_snapshot"

    eligible = work.loc[~ineligible].copy()
    if "lodgement_datetime" in eligible.columns:
        eligible["_lodgement_datetime_sort"] = pd.to_datetime(
            eligible["lodgement_datetime"], errors="coerce", utc=True
        ).dt.tz_localize(None)
    else:
        eligible["_lodgement_datetime_sort"] = pd.NaT
    eligible["_certificate_number_sort"] = eligible["certificate_number"].astype(
        "string"
    )
    eligible = eligible.sort_values(
        [
            "property_id",
            "effective_lodgement_date",
            "_lodgement_datetime_sort",
            "_certificate_number_sort",
        ],
        kind="stable",
        na_position="first",
    )
    selected = eligible.drop_duplicates("property_id", keep="last").drop(
        columns=["_lodgement_datetime_sort", "_certificate_number_sort"]
    )
    selected = selected.sort_values("property_id", kind="stable").reset_index(drop=True)
    event_log = event_log.reset_index(drop=True)
    if return_event_log:
        return selected, event_log
    return selected


def _numeric_column(frame: pd.DataFrame, field: str) -> pd.Series:
    if field not in frame.columns:
        return pd.Series(float("nan"), index=frame.index, dtype="float64")
    return pd.to_numeric(frame[field], errors="coerce")


def build_hard_exclusion_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach the researcher-locked direct-deletion flags to selected rows."""

    result = frame.copy()
    cost_frame = pd.DataFrame(
        {field: _numeric_column(result, field) for field in COMPONENT_COST_FIELDS},
        index=result.index,
    )
    current_total = cost_frame.loc[:, CURRENT_COST_FIELDS].sum(axis=1, min_count=3)
    potential_total = cost_frame.loc[:, POTENTIAL_COST_FIELDS].sum(
        axis=1, min_count=3
    )
    result["current_three_component_cost_total"] = current_total
    result["potential_three_component_cost_total"] = potential_total
    result["exclude_negative_component_cost"] = cost_frame.lt(0).any(axis=1)
    result["exclude_component_cost_gt_10000"] = cost_frame.gt(
        MAX_COMPONENT_OR_TOTAL_COST_GBP
    ).any(axis=1)
    result["exclude_current_total_cost_gt_10000"] = current_total.gt(
        MAX_COMPONENT_OR_TOTAL_COST_GBP
    )
    result["exclude_potential_total_cost_gt_10000"] = potential_total.gt(
        MAX_COMPONENT_OR_TOTAL_COST_GBP
    )

    efficiency = pd.DataFrame(
        {field: _numeric_column(result, field) for field in EFFICIENCY_SCORE_FIELDS},
        index=result.index,
    )
    result["exclude_efficiency_score_gt_100"] = efficiency.gt(
        MAX_RETAINED_EFFICIENCY_SCORE
    ).any(axis=1)

    consumption = pd.DataFrame(
        {field: _numeric_column(result, field) for field in ENERGY_CONSUMPTION_FIELDS},
        index=result.index,
    )
    result["exclude_negative_energy_consumption"] = consumption.lt(0).any(axis=1)

    floor_area = _numeric_column(result, "total_floor_area")
    result["exclude_floor_area_outside_0_1000"] = floor_area.le(0) | floor_area.gt(
        MAX_FLOOR_AREA_M2
    )

    result["hard_exclusion_any"] = result.loc[
        :, HARD_EXCLUSION_FLAG_FIELDS
    ].any(axis=1)
    result["hard_exclusion_reason_count"] = (
        result.loc[:, HARD_EXCLUSION_FLAG_FIELDS].sum(axis=1).astype("int64")
    )
    result["hard_exclusion_reasons"] = result.loc[
        :, HARD_EXCLUSION_FLAG_FIELDS
    ].apply(
        lambda row: ";".join(field for field, value in row.items() if bool(value)),
        axis=1,
    )
    return result


def derive_sample_time_flags(
    frame: pd.DataFrame,
    *,
    snapshot_date: str | date | pd.Timestamp,
) -> pd.DataFrame:
    """Attach coverage-timing and strict ten-year-validity flags."""

    result = frame.copy()
    dates = pd.to_datetime(result["effective_lodgement_date"], errors="coerce").dt.normalize()
    snapshot = _timestamp(snapshot_date)
    result["certificate_known_at_snapshot"] = dates.notna() & dates.le(snapshot)
    expiry = dates + pd.DateOffset(years=10)
    result["certificate_valid_at_snapshot"] = (
        result["certificate_known_at_snapshot"] & expiry.gt(snapshot)
    )
    result["certificate_expiry_date"] = expiry
    return result
