"""Conservative EPC property identity resolution."""

from __future__ import annotations

import pandas as pd

from .normalise import property_id_from_address_key


CROSSWALK_COLUMNS = (
    "certificate_number",
    "source_lad_code",
    "source_row_number",
    "property_id",
    "identity_method",
    "address_key_present",
    "uprn_present",
    "uprn_distinct_address_count",
    "uprn_multi_address_flag",
    "address_distinct_uprn_count",
    "address_multi_uprn_flag",
    "identity_resolved_flag",
)


def _nonempty(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype("string").str.strip().ne("").fillna(False)


def resolve_property_identity(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resolve certificates to unit-preserving address identities.

    A UPRN can backfill a missing address only when that LAD+UPRN points to one
    and only one address-derived property. It never combines two distinct
    non-missing address keys.
    """

    required = {
        "certificate_number",
        "source_lad_code",
        "source_row_number",
        "address_key",
        "uprn_norm",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"Identity input is missing columns: {sorted(missing)}")

    work = frame.copy()
    work["_input_order"] = range(len(work))
    work["address_key_present"] = _nonempty(work["address_key"])
    work["uprn_present"] = _nonempty(work["uprn_norm"])
    work["property_id"] = pd.Series(pd.NA, index=work.index, dtype="string")

    address_mask = work["address_key_present"]
    work.loc[address_mask, "property_id"] = work.loc[address_mask].apply(
        lambda row: property_id_from_address_key(
            str(row["source_lad_code"]), str(row["address_key"])
        ),
        axis=1,
    )

    both_mask = work["address_key_present"] & work["uprn_present"]
    address_uprn = work.loc[
        both_mask,
        ["source_lad_code", "uprn_norm", "address_key", "property_id"],
    ]
    uprn_stats = (
        address_uprn.groupby(
            ["source_lad_code", "uprn_norm"], dropna=False, observed=True
        )
        .agg(
            uprn_distinct_address_count=("address_key", "nunique"),
            uprn_distinct_property_count=("property_id", "nunique"),
            uprn_single_property_id=("property_id", "first"),
        )
        .reset_index()
    )
    work = work.merge(
        uprn_stats,
        on=["source_lad_code", "uprn_norm"],
        how="left",
        sort=False,
        validate="many_to_one",
    )

    address_stats = (
        address_uprn.groupby(
            ["source_lad_code", "address_key"], dropna=False, observed=True
        )["uprn_norm"]
        .nunique()
        .rename("address_distinct_uprn_count")
        .reset_index()
    )
    work = work.merge(
        address_stats,
        on=["source_lad_code", "address_key"],
        how="left",
        sort=False,
        validate="many_to_one",
    )

    backfill_mask = (
        ~work["address_key_present"]
        & work["uprn_present"]
        & work["uprn_distinct_property_count"].eq(1)
    )
    work.loc[backfill_mask, "property_id"] = work.loc[
        backfill_mask, "uprn_single_property_id"
    ].astype("string")

    work["identity_method"] = "unresolved"
    work.loc[work["address_key_present"], "identity_method"] = "address_key"
    work.loc[backfill_mask, "identity_method"] = "uprn_unique_backfill"
    work["identity_resolved_flag"] = work["property_id"].notna()
    work["uprn_distinct_address_count"] = (
        work["uprn_distinct_address_count"].fillna(0).astype("int64")
    )
    work["address_distinct_uprn_count"] = (
        work["address_distinct_uprn_count"].fillna(0).astype("int64")
    )
    work["uprn_multi_address_flag"] = work["uprn_distinct_address_count"].gt(1)
    work["address_multi_uprn_flag"] = work["address_distinct_uprn_count"].gt(1)
    work = work.sort_values("_input_order", kind="stable")

    crosswalk = work.loc[:, CROSSWALK_COLUMNS].reset_index(drop=True)
    unresolved = work.loc[~work["identity_resolved_flag"], frame.columns].copy()
    unresolved["unresolved_reason"] = "missing_address_or_nonunique_uprn"
    unresolved = unresolved.reset_index(drop=True)

    diagnostic_rows = []
    for lad_code, group in work.groupby("source_lad_code", sort=False):
        total = len(group)
        resolved = int(group["identity_resolved_flag"].sum())
        diagnostic_rows.append(
            {
                "source_lad_code": lad_code,
                "certificate_rows": total,
                "resolved_rows": resolved,
                "unresolved_rows": total - resolved,
                "address_key_rows": int(group["address_key_present"].sum()),
                "uprn_unique_backfill_rows": int(
                    group["identity_method"].eq("uprn_unique_backfill").sum()
                ),
                "missing_uprn_rows": int((~group["uprn_present"]).sum()),
                "multi_address_uprn_rows": int(
                    group["uprn_multi_address_flag"].sum()
                ),
                "resolved_rate": resolved / total if total else 0.0,
            }
        )
    diagnostics = pd.DataFrame(diagnostic_rows)
    return crosswalk, unresolved, diagnostics
