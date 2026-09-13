"""Postcode geography attachment and study-area boundary diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import WESTMINSTER_EXTERNAL_LSOAS


LOOKUP_COLUMNS = (
    "pcds",
    "pcd7",
    "pcd8",
    "dointr",
    "doterm",
    "lsoa21cd",
    "msoa21cd",
    "ladcd",
    "ladnm",
)


def _normalise_postcode_series(series: pd.Series) -> pd.Series:
    result = (
        series.astype("string")
        .str.upper()
        .str.replace(r"[^A-Z0-9]", "", regex=True)
    )
    return result.mask(result.eq(""))


def _canonicalise_lookup(
    lookup: pd.DataFrame,
    candidate_postcodes: set[str] | None = None,
) -> pd.DataFrame:
    required = set(LOOKUP_COLUMNS)
    missing = required.difference(lookup.columns)
    if missing:
        raise KeyError(f"Postcode lookup is missing columns: {sorted(missing)}")

    long_frames = []
    for source_rank, field in enumerate(("pcds", "pcd7", "pcd8")):
        part = lookup.loc[:, LOOKUP_COLUMNS].copy()
        part["postcode_key"] = _normalise_postcode_series(part[field])
        part = part.loc[part["postcode_key"].notna()]
        if candidate_postcodes is not None:
            part = part.loc[part["postcode_key"].isin(candidate_postcodes)]
        part["postcode_match_source"] = field
        part["_source_rank"] = source_rank
        long_frames.append(part)

    if not long_frames:
        return pd.DataFrame(
            columns=[
                "postcode_key",
                "postcode_match_source",
                "postcode_active_flag",
                "lsoa21cd",
                "msoa21cd",
                "ladcd",
                "ladnm",
            ]
        )
    long = pd.concat(long_frames, ignore_index=True)
    doterm_text = long["doterm"].astype("string").str.strip()
    long["postcode_active_flag"] = long["doterm"].isna() | doterm_text.isin(
        ["", "0", "<NA>"]
    )
    long["_dointr_sort"] = pd.to_numeric(long["dointr"], errors="coerce").fillna(-1)
    long["_doterm_sort"] = pd.to_numeric(long["doterm"], errors="coerce").fillna(-1)
    for field in ("lsoa21cd", "msoa21cd", "ladcd", "ladnm"):
        long[field] = long[field].astype("string")
    long = long.sort_values(
        [
            "postcode_key",
            "_source_rank",
            "postcode_active_flag",
            "_dointr_sort",
            "_doterm_sort",
            "ladcd",
            "lsoa21cd",
            "msoa21cd",
        ],
        ascending=[True, True, False, False, False, True, True, True],
        kind="stable",
        na_position="last",
    )
    canonical = long.drop_duplicates("postcode_key", keep="first")
    return canonical.loc[
        :,
        [
            "postcode_key",
            "postcode_match_source",
            "postcode_active_flag",
            "lsoa21cd",
            "msoa21cd",
            "ladcd",
            "ladnm",
        ],
    ].reset_index(drop=True)


def load_relevant_postcode_lookup(
    path: Path | str,
    candidate_postcodes: Iterable[str],
    *,
    chunk_size: int = 500_000,
) -> pd.DataFrame:
    """Load and canonicalise only lookup rows relevant to certificate postcodes."""

    candidates = {
        str(value).strip().upper()
        for value in candidate_postcodes
        if value is not None and not pd.isna(value) and str(value).strip()
    }
    retained = []
    for chunk in pd.read_csv(
        path,
        usecols=LOOKUP_COLUMNS,
        chunksize=chunk_size,
        dtype="string",
        low_memory=False,
    ):
        match = pd.Series(False, index=chunk.index)
        for field in ("pcds", "pcd7", "pcd8"):
            match |= _normalise_postcode_series(chunk[field]).isin(candidates)
        if match.any():
            retained.append(chunk.loc[match].copy())
    if not retained:
        return _canonicalise_lookup(
            pd.DataFrame(columns=LOOKUP_COLUMNS), candidate_postcodes=candidates
        )
    return _canonicalise_lookup(
        pd.concat(retained, ignore_index=True), candidate_postcodes=candidates
    )


def load_reference_area_geographies(
    path: Path | str,
    lad_codes: Iterable[str],
    *,
    chunk_size: int = 500_000,
) -> pd.DataFrame:
    """Load the complete expected LSOA/MSOA membership for the study LADs."""

    wanted = {str(code) for code in lad_codes}
    retained = []
    for chunk in pd.read_csv(
        path,
        usecols=["ladcd", "lsoa21cd", "msoa21cd"],
        chunksize=chunk_size,
        dtype="string",
        low_memory=False,
    ):
        relevant = chunk.loc[chunk["ladcd"].isin(wanted)].dropna(
            subset=["lsoa21cd", "msoa21cd"]
        )
        if len(relevant):
            retained.append(relevant)
    if not retained:
        return pd.DataFrame(columns=["ladcd", "lsoa21cd", "msoa21cd"])
    return (
        pd.concat(retained, ignore_index=True)
        .drop_duplicates(["ladcd", "lsoa21cd", "msoa21cd"])
        .sort_values(["ladcd", "lsoa21cd", "msoa21cd"], kind="stable")
        .reset_index(drop=True)
    )


def attach_geography(
    certificates: pd.DataFrame,
    lookup: pd.DataFrame,
) -> pd.DataFrame:
    """Attach a deterministic postcode match and classify the LAD boundary."""

    if "postcode_norm" not in certificates.columns:
        raise KeyError("Certificate frame is missing postcode_norm")
    if "source_lad_code" not in certificates.columns:
        raise KeyError("Certificate frame is missing source_lad_code")
    canonical = (
        lookup
        if "postcode_key" in lookup.columns
        else _canonicalise_lookup(
            lookup,
            candidate_postcodes=set(
                certificates["postcode_norm"].dropna().astype(str).tolist()
            ),
        )
    )
    result = certificates.copy()
    result["_input_order"] = range(len(result))
    result = result.merge(
        canonical,
        left_on="postcode_norm",
        right_on="postcode_key",
        how="left",
        sort=False,
        validate="many_to_one",
    )
    matched = result["postcode_key"].notna()
    in_scope_lad = matched & result["ladcd"].eq(result["source_lad_code"])
    small_area_complete = result["lsoa21cd"].notna() & result["msoa21cd"].notna()
    result["geography_status"] = "unmatched_postcode"
    result.loc[matched & ~in_scope_lad, "geography_status"] = "matched_out_of_scope"
    result.loc[
        in_scope_lad & ~small_area_complete, "geography_status"
    ] = "matched_missing_small_area"
    result.loc[in_scope_lad & small_area_complete, "geography_status"] = (
        "matched_in_scope"
    )
    result = result.sort_values("_input_order", kind="stable").drop(
        columns=["_input_order", "postcode_key"]
    )
    return result.reset_index(drop=True)


def build_geography_qa(
    frame: pd.DataFrame,
    *,
    reference_geography: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return privacy-safe boundary and coverage counts by source LAD."""

    rows = []
    for lad_code, group in frame.groupby("source_lad_code", sort=False):
        in_scope = group["geography_status"].eq("matched_in_scope")
        retained_lsoa = set(group.loc[in_scope, "lsoa21cd"].dropna().astype(str))
        retained_msoa = set(group.loc[in_scope, "msoa21cd"].dropna().astype(str))
        if reference_geography is None:
            expected_lsoa = retained_lsoa
            expected_msoa = retained_msoa
        else:
            reference = reference_geography.loc[
                reference_geography["ladcd"].astype(str).eq(str(lad_code))
            ]
            expected_lsoa = set(reference["lsoa21cd"].dropna().astype(str))
            expected_msoa = set(reference["msoa21cd"].dropna().astype(str))
        rows.append(
            {
                "source_lad_code": lad_code,
                "selected_clean_rows": len(group),
                "matched_in_scope_rows": int(in_scope.sum()),
                "matched_out_of_scope_rows": int(
                    group["geography_status"].eq("matched_out_of_scope").sum()
                ),
                "matched_missing_small_area_rows": int(
                    group["geography_status"]
                    .eq("matched_missing_small_area")
                    .sum()
                ),
                "unmatched_postcode_rows": int(
                    group["geography_status"].eq("unmatched_postcode").sum()
                ),
                "distinct_lsoa_in_scope": len(retained_lsoa),
                "distinct_msoa_in_scope": len(retained_msoa),
                "expected_lsoa_count": len(expected_lsoa),
                "expected_msoa_count": len(expected_msoa),
                "missing_expected_lsoa_count": len(expected_lsoa - retained_lsoa),
                "missing_expected_msoa_count": len(expected_msoa - retained_msoa),
                "legacy_external_lsoa_rows": int(
                    group["lsoa21cd"].isin(WESTMINSTER_EXTERNAL_LSOAS).sum()
                ),
            }
        )
    return pd.DataFrame(rows)
