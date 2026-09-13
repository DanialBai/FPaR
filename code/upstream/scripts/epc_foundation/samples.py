"""Analytical eligibility, dual time samples, and attrition accounting."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import REQUIRED_ANALYTICAL_FIELDS, SAMPLE_FLAG_FIELDS


SAMPLE_NAME_TO_FLAG = {
    "coverage": "sample_coverage",
    "valid10": "sample_valid10",
    "strict_uprn": "sample_strict_uprn",
    "valid10_strict_uprn": "sample_valid10_strict_uprn",
}


def _missing_mask(series: pd.Series) -> pd.Series:
    missing = series.isna()
    if pd.api.types.is_object_dtype(series.dtype) or isinstance(
        series.dtype, pd.StringDtype
    ):
        missing |= series.astype("string").str.strip().eq("").fillna(True)
    return missing


def _empty_with_extra(frame: pd.DataFrame, extra: str) -> pd.DataFrame:
    result = frame.iloc[0:0].copy()
    result[extra] = pd.Series(dtype="string")
    return result


def build_analytical_master(
    candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply locked deletion gates and create one row per eligible property."""

    for field in ("property_id", "hard_exclusion_any", "geography_status"):
        if field not in candidates.columns:
            raise KeyError(f"Analytical candidate frame is missing {field}")

    work = candidates.copy()
    hard_mask = work["hard_exclusion_any"].fillna(False).astype(bool)
    hard_exclusions = work.loc[hard_mask].copy().reset_index(drop=True)
    hard_clean = work.loc[~hard_mask].copy()

    geography_mask = ~hard_clean["geography_status"].eq("matched_in_scope")
    geography_exclusions = hard_clean.loc[geography_mask].copy().reset_index(drop=True)
    geocoded = hard_clean.loc[~geography_mask].copy()

    missing_fields = []
    for field in REQUIRED_ANALYTICAL_FIELDS:
        if field not in geocoded.columns:
            missing_fields.append(pd.Series(True, index=geocoded.index, name=field))
        else:
            missing_fields.append(_missing_mask(geocoded[field]).rename(field))
    missing_matrix = pd.concat(missing_fields, axis=1)
    eligibility_mask = missing_matrix.any(axis=1)
    eligibility_exclusions = geocoded.loc[eligibility_mask].copy()
    if len(eligibility_exclusions):
        eligibility_exclusions["eligibility_reasons"] = missing_matrix.loc[
            eligibility_mask
        ].apply(
            lambda row: "|".join(
                f"missing_{field}" for field, missing in row.items() if bool(missing)
            ),
            axis=1,
        )
    else:
        eligibility_exclusions = _empty_with_extra(
            geocoded, "eligibility_reasons"
        )
    eligibility_exclusions = eligibility_exclusions.reset_index(drop=True)

    master = geocoded.loc[~eligibility_mask].copy()
    if master["property_id"].duplicated().any():
        duplicates = int(master["property_id"].duplicated(keep=False).sum())
        raise ValueError(f"Analytical master contains {duplicates} duplicate property rows")

    master["sample_coverage"] = True
    master["sample_valid10"] = master["certificate_valid_at_snapshot"].fillna(
        False
    ).astype(bool)
    master["sample_strict_uprn"] = ~_missing_mask(master["uprn_norm"])
    master["sample_valid10_strict_uprn"] = (
        master["sample_valid10"] & master["sample_strict_uprn"]
    )
    for field in ("property_type", "main_fuel", "tenure", "built_form"):
        if field not in master.columns:
            master[field] = pd.NA
        group = master[field].astype("string").str.strip()
        master[f"{field}_group"] = group.mask(group.isna() | group.eq(""), "unknown")

    master = master.sort_values(
        ["source_lad_code", "property_id"], kind="stable"
    ).reset_index(drop=True)
    return (
        master,
        hard_exclusions,
        geography_exclusions,
        eligibility_exclusions,
    )


def build_sample_membership(master: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "property_id",
        "certificate_number",
        "source_lad_code",
        *SAMPLE_FLAG_FIELDS,
    ]
    return master.loc[:, columns].copy()


def load_epc_sample(
    run_dir: Path | str,
    sample_name: str,
    *,
    columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load one named sample from the canonical certificate master."""

    if sample_name not in SAMPLE_NAME_TO_FLAG:
        raise ValueError(
            f"Unknown sample {sample_name!r}; expected one of "
            f"{sorted(SAMPLE_NAME_TO_FLAG)}"
        )
    flag = SAMPLE_NAME_TO_FLAG[sample_name]
    path = Path(run_dir) / "analytical" / "epc_property_master.parquet"
    requested = None if columns is None else list(dict.fromkeys(columns))
    read_columns = None
    if requested is not None:
        read_columns = list(dict.fromkeys([*requested, flag]))
    frame = pd.read_parquet(path, columns=read_columns)
    frame = frame.loc[frame[flag].fillna(False).astype(bool)]
    if requested is not None:
        frame = frame.loc[:, requested]
    return frame.reset_index(drop=True)


ATTRITION_STAGES = (
    "raw_certificate_events",
    "resolved_property_entities",
    "latest_selected_properties",
    "hard_exclusion_removed",
    "hard_clean_properties",
    "geography_removed",
    "in_scope_geocoded_properties",
    "required_field_removed",
    "coverage_sample",
    "valid10_sample",
    "strict_uprn_sample",
    "valid10_strict_uprn_sample",
)


def build_attrition_table(
    raw_inventory: pd.DataFrame,
    crosswalk: pd.DataFrame,
    selected_with_hard_flags: pd.DataFrame,
    geography_frame: pd.DataFrame,
    eligibility_exclusions: pd.DataFrame,
    master: pd.DataFrame,
) -> pd.DataFrame:
    """Build and validate the event-to-property attrition ledger by LAD."""

    inventory_lad_field = (
        "lad_code" if "lad_code" in raw_inventory.columns else "source_lad_code"
    )
    lads = list(dict.fromkeys(raw_inventory[inventory_lad_field].astype(str).tolist()))
    rows = []
    for lad in lads:
        inv = raw_inventory.loc[raw_inventory[inventory_lad_field].astype(str).eq(lad)]
        xwalk = crosswalk.loc[crosswalk["source_lad_code"].astype(str).eq(lad)]
        selected = selected_with_hard_flags.loc[
            selected_with_hard_flags["source_lad_code"].astype(str).eq(lad)
        ]
        geography = geography_frame.loc[
            geography_frame["source_lad_code"].astype(str).eq(lad)
        ]
        eligibility = eligibility_exclusions.loc[
            eligibility_exclusions["source_lad_code"].astype(str).eq(lad)
        ]
        final = master.loc[master["source_lad_code"].astype(str).eq(lad)]

        hard_removed = int(selected["hard_exclusion_any"].fillna(False).sum())
        hard_clean = len(selected) - hard_removed
        geography_removed = int(
            (~geography["geography_status"].eq("matched_in_scope")).sum()
        )
        in_scope = int(geography["geography_status"].eq("matched_in_scope").sum())
        counts = {
            "raw_certificate_events": int(inv["row_count"].sum()),
            "resolved_property_entities": int(xwalk["property_id"].nunique()),
            "latest_selected_properties": len(selected),
            "hard_exclusion_removed": hard_removed,
            "hard_clean_properties": hard_clean,
            "geography_removed": geography_removed,
            "in_scope_geocoded_properties": in_scope,
            "required_field_removed": len(eligibility),
            "coverage_sample": len(final),
            "valid10_sample": int(final["sample_valid10"].sum()),
            "strict_uprn_sample": int(final["sample_strict_uprn"].sum()),
            "valid10_strict_uprn_sample": int(
                final["sample_valid10_strict_uprn"].sum()
            ),
        }
        if counts["latest_selected_properties"] != hard_removed + hard_clean:
            raise ValueError(f"Hard-exclusion accounting does not reconcile for {lad}")
        if len(geography) != hard_clean:
            raise ValueError(f"Geography input does not equal hard-clean stock for {lad}")
        if hard_clean != geography_removed + in_scope:
            raise ValueError(f"Geography accounting does not reconcile for {lad}")
        if in_scope != len(eligibility) + len(final):
            raise ValueError(f"Eligibility accounting does not reconcile for {lad}")

        denominator_by_stage = {
            "raw_certificate_events": None,
            "resolved_property_entities": counts["raw_certificate_events"],
            "latest_selected_properties": counts["resolved_property_entities"],
            "hard_exclusion_removed": counts["latest_selected_properties"],
            "hard_clean_properties": counts["latest_selected_properties"],
            "geography_removed": counts["hard_clean_properties"],
            "in_scope_geocoded_properties": counts["hard_clean_properties"],
            "required_field_removed": counts["in_scope_geocoded_properties"],
            "coverage_sample": counts["in_scope_geocoded_properties"],
            "valid10_sample": counts["coverage_sample"],
            "strict_uprn_sample": counts["coverage_sample"],
            "valid10_strict_uprn_sample": counts["coverage_sample"],
        }
        for order, stage in enumerate(ATTRITION_STAGES, start=1):
            denominator = denominator_by_stage[stage]
            rows.append(
                {
                    "source_lad_code": lad,
                    "stage_order": order,
                    "stage": stage,
                    "count": counts[stage],
                    "denominator_count": denominator,
                    "rate_from_denominator": (
                        counts[stage] / denominator if denominator else pd.NA
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_data_dictionary(frame: pd.DataFrame) -> pd.DataFrame:
    """Generate a compact machine-readable schema inventory."""

    return pd.DataFrame(
        {
            "field": frame.columns,
            "dtype": [str(dtype) for dtype in frame.dtypes],
            "direct_identifier": [
                field in {"address", "address1", "address2", "address3", "uprn"}
                for field in frame.columns
            ],
        }
    )
