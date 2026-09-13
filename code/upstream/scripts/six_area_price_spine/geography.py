"""Deterministic postcode-to-Ofgem-region geography and aggregate QA."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
from typing import Iterable
from zipfile import BadZipFile, ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import (
    BOUNDARY_AMBIGUITY_METRES,
    CANONICAL_EXPECTATIONS,
    COMMON_REFERENCE_REGIONS,
    GSP_OFGEM_REGION_CROSSWALK,
)


TARGET_CRS = "EPSG:27700"
OFFICIAL_GSP_BNG_MEMBER = (
    "Proj_27700/GSP_regions_27700_20251204.geojson"
)
OFFICIAL_GSP_FEATURE_COUNT = 353
OFFICIAL_GSP_OFFNET_LABEL = "Off_NETS(unassigned)"
FOUNDATION_COLUMNS = (
    "property_id",
    "postcode_norm",
    "lsoa21cd",
    "msoa21cd",
    "ladcd",
    "main_fuel",
)
ONSPD_COLUMNS = (
    "pcds",
    "dointr",
    "doterm",
    "oseast1m",
    "osnrth1m",
    "lat",
    "long",
    "oa21",
    "lsoa21",
    "msoa21",
    "lad",
)


def _normalise_postcode(value: object) -> str:
    if pd.isna(value):
        raise ValueError("postcode must not be null")
    postcode = re.sub(r"\s+", "", str(value)).upper()
    if not postcode or postcode == "NAN":
        raise ValueError("postcode must not be empty")
    return postcode


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def _require_non_null(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    if frame.loc[:, list(columns)].isna().any().any():
        raise ValueError(f"{label} contains null required values")


def _as_bng(
    frame: gpd.GeoDataFrame,
    label: str,
    *,
    allow_null_geometry: bool = False,
) -> gpd.GeoDataFrame:
    if not isinstance(frame, gpd.GeoDataFrame):
        raise ValueError(f"{label} must be a GeoDataFrame")
    if frame.crs is None:
        raise ValueError(f"{label} CRS is missing")
    result = frame.to_crs(TARGET_CRS).copy()
    if not allow_null_geometry and result.geometry.isna().any():
        raise ValueError(f"{label} contains null geometry")
    present = result.geometry.dropna()
    if present.is_empty.any():
        raise ValueError(f"{label} contains empty geometry")
    if (~present.is_valid).any():
        raise ValueError(f"{label} contains invalid geometry")
    return result


def _require_boolean(frame: pd.DataFrame, column: str) -> None:
    if column not in frame:
        raise ValueError(f"missing boolean column: {column}")
    if frame[column].isna().any():
        raise ValueError(f"null values in boolean column: {column}")
    if not frame[column].map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError(f"non-boolean values in column: {column}")


def load_foundation_postcodes(path: Path) -> pd.DataFrame:
    """Load the minimal property/postcode contract without changing geography."""
    try:
        foundation = pd.read_parquet(path, columns=list(FOUNDATION_COLUMNS))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise ValueError("foundation postcode columns do not match the contract") from exc
    if foundation.empty:
        raise ValueError("foundation postcode table is empty")
    if foundation[
        ["property_id", "postcode_norm", "lsoa21cd", "msoa21cd", "ladcd"]
    ].isna().any().any():
        raise ValueError("foundation postcode/property geography contains null values")
    if foundation["property_id"].duplicated().any():
        raise ValueError("foundation property_id values must be unique")
    foundation = foundation.copy()
    foundation["postcode_norm"] = foundation["postcode_norm"].map(
        _normalise_postcode
    )
    foundation = foundation.rename(
        columns={
            "lsoa21cd": "foundation_lsoa21cd",
            "msoa21cd": "foundation_msoa21cd",
            "ladcd": "foundation_ladcd",
        }
    )
    return foundation


def load_filtered_onspd(path: Path) -> gpd.GeoDataFrame:
    """Load the locally filtered ONSPD table as unique BNG postcode points."""
    try:
        onspd = pd.read_parquet(path, columns=list(ONSPD_COLUMNS))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise ValueError("filtered ONSPD columns do not match the contract") from exc
    if onspd.empty:
        raise ValueError("filtered ONSPD table is empty")
    _require_non_null(onspd, ONSPD_COLUMNS, "filtered ONSPD")
    onspd = onspd.copy()
    onspd["postcode_norm"] = onspd["pcds"].map(_normalise_postcode)
    numeric_columns = ("oseast1m", "osnrth1m", "lat", "long")
    for column in numeric_columns:
        onspd[column] = pd.to_numeric(onspd[column], errors="coerce")
    numeric = onspd.loc[:, list(numeric_columns)].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("filtered ONSPD contains invalid coordinates")

    compared_columns = [
        "oseast1m",
        "osnrth1m",
        "lat",
        "long",
        "dointr",
        "doterm",
        "oa21",
        "lsoa21",
        "msoa21",
        "lad",
    ]
    for _, group in onspd.groupby("postcode_norm", sort=False):
        if len(group.loc[:, compared_columns].drop_duplicates()) != 1:
            raise ValueError("conflicting duplicate filtered ONSPD postcode rows")
    onspd = onspd.drop_duplicates("postcode_norm", keep="first").reset_index(drop=True)
    onspd["ons_postcode_status"] = np.where(
        onspd["doterm"].astype(str).str.strip().eq(""), "active", "terminated"
    )
    onspd = onspd.rename(
        columns={
            "oseast1m": "easting",
            "osnrth1m": "northing",
            "lat": "latitude",
            "long": "longitude",
            "lsoa21": "onspd_lsoa21cd",
            "msoa21": "onspd_msoa21cd",
            "lad": "onspd_ladcd",
        }
    )
    return gpd.GeoDataFrame(
        onspd,
        geometry=gpd.points_from_xy(onspd["easting"], onspd["northing"]),
        crs=TARGET_CRS,
    )


def _validated_crosswalk(crosswalk: pd.DataFrame) -> pd.DataFrame:
    if tuple(crosswalk.columns) != ("gsp_group", "ofgem_region"):
        raise ValueError("reviewed GSP crosswalk columns do not match the contract")
    result = crosswalk.copy()
    _require_non_null(result, result.columns, "reviewed GSP crosswalk")
    result["gsp_group"] = result["gsp_group"].astype(str).str.strip().str.upper()
    result["ofgem_region"] = result["ofgem_region"].astype(str).str.strip()
    if len(result) != 14:
        raise ValueError("reviewed GSP crosswalk must contain exactly 14 rows")
    if result["gsp_group"].duplicated().any() or result["ofgem_region"].duplicated().any():
        raise ValueError("reviewed GSP crosswalk must be one-to-one")
    expected = dict(GSP_OFGEM_REGION_CROSSWALK)
    if dict(zip(result["gsp_group"], result["ofgem_region"])) != expected:
        raise ValueError("reviewed GSP crosswalk has missing, extra, or changed mappings")
    return result


def _validated_region_frame(
    regions: gpd.GeoDataFrame, label: str
) -> gpd.GeoDataFrame:
    if regions.empty:
        raise ValueError(f"{label} region file is empty")
    regions = _as_bng(regions, label)
    if not regions.geom_type.isin({"Polygon", "MultiPolygon"}).all():
        raise ValueError(f"{label} must contain only polygon geometry")
    return regions


def _read_region_file(path: Path, label: str) -> gpd.GeoDataFrame:
    try:
        regions = gpd.read_file(path)
    except Exception as exc:
        raise ValueError(f"unable to read {label} region file") from exc
    return _validated_region_frame(regions, label)


def _read_official_gsp_archive(path: Path) -> gpd.GeoDataFrame:
    try:
        with ZipFile(path, "r") as archive:
            matches = [
                member
                for member in archive.infolist()
                if member.filename == OFFICIAL_GSP_BNG_MEMBER
                and not member.is_dir()
            ]
            if len(matches) != 1:
                raise ValueError(
                    "GSP archive must contain exactly one exact BNG archive member"
                )
            payload = archive.read(matches[0])
    except ValueError:
        raise
    except (BadZipFile, FileNotFoundError, OSError, RuntimeError) as exc:
        raise ValueError("unable to read official GSP archive") from exc
    try:
        regions = gpd.read_file(BytesIO(payload))
    except Exception as exc:
        raise ValueError("unable to read official GSP BNG archive member") from exc
    if regions.crs is None or regions.crs.to_epsg() != 27700:
        raise ValueError("official GSP BNG CRS must be EPSG:27700")
    return _validated_region_frame(regions, "GSP")


def _one_source_field(
    frame: pd.DataFrame, candidates: tuple[str, ...], label: str
) -> str:
    present = [column for column in candidates if column in frame.columns]
    if len(present) != 1:
        raise ValueError(f"{label} must expose exactly one recognized native field")
    return present[0]


def load_dno_regions(path: Path, crosswalk: pd.DataFrame) -> gpd.GeoDataFrame:
    """Load DNO polygons and canonicalize labels through the reviewed crosswalk."""
    reviewed = _validated_crosswalk(crosswalk)
    regions = _read_region_file(path, "DNO")
    official_fields = ("ID", "Name", "DNO", "Area", "DNO_Full")
    canonical_fields = (
        "ofgem_region",
        "DNO_Region",
        "DNORegion",
        "dno_region",
    )
    official_present = [
        column for column in official_fields if column in regions.columns
    ]
    canonical_present = [
        column for column in canonical_fields if column in regions.columns
    ]
    if official_present and canonical_present:
        raise ValueError("mixed official and canonical DNO schemas")
    if official_present:
        if len(official_present) != len(official_fields):
            raise ValueError("partial official DNO schema")
        native_fields = set(regions.columns) - {regions.geometry.name}
        if native_fields != set(official_fields):
            raise ValueError("official DNO schema contains unsupported fields")
        groups = regions["Name"].astype("string")
        if groups.duplicated().any():
            raise ValueError("duplicate official DNO Name group")
        expected_groups = set(reviewed["gsp_group"])
        if (
            groups.isna().any()
            or groups.eq("").any()
            or not set(groups).issubset(expected_groups)
        ):
            raise ValueError("unknown official DNO Name group")
        if set(groups) != expected_groups:
            raise ValueError("missing official DNO Name group")
        mapping = reviewed.set_index("gsp_group")["ofgem_region"]
        regions["ofgem_region"] = groups.map(mapping)
    else:
        field = _one_source_field(
            regions,
            canonical_fields,
            "DNO regions",
        )
        canonical_labels = {
            value.casefold(): value for value in reviewed["ofgem_region"].tolist()
        }
        raw = regions[field].astype("string").str.strip()
        if raw.isna().any() or raw.eq("").any():
            raise ValueError("DNO region label is null or empty")
        regions["ofgem_region"] = raw.str.casefold().map(canonical_labels)
        if regions["ofgem_region"].isna().any():
            raise ValueError("DNO region label is absent from the reviewed crosswalk")
    if set(regions["ofgem_region"]) != set(reviewed["ofgem_region"]):
        raise ValueError("DNO regions do not cover the reviewed 14-region crosswalk")
    dissolved = regions.loc[:, ["ofgem_region", "geometry"]].dissolve(
        by="ofgem_region", as_index=False
    )
    dissolved = _as_bng(dissolved, "dissolved DNO")
    if len(dissolved) != 14:
        raise ValueError("DNO regions must dissolve to exactly 14 polygons")
    return dissolved.sort_values("ofgem_region", kind="stable").reset_index(drop=True)


def load_gsp_regions(path: Path, crosswalk: pd.DataFrame) -> gpd.GeoDataFrame:
    """Validate native GSP groups, map them, and dissolve to 14 geometries."""
    reviewed = _validated_crosswalk(crosswalk)
    if path.suffix.casefold() == ".zip":
        regions = _read_official_gsp_archive(path)
        native_fields = set(regions.columns) - {regions.geometry.name}
        if native_fields != {"GSPs", "GSPGroup"}:
            raise ValueError(
                "official GSP schema must contain exactly GSPs and GSPGroup"
            )
        if len(regions) != OFFICIAL_GSP_FEATURE_COUNT:
            raise ValueError("official GSP archive must contain exactly 353 features")
        names = regions["GSPs"].astype("string")
        raw_groups = regions["GSPGroup"].astype("string")
        if names.isna().any() or names.str.strip().eq("").any():
            raise ValueError("official GSP name is null or empty")
        offnet_label = names.eq(OFFICIAL_GSP_OFFNET_LABEL)
        exact_offnet = offnet_label & raw_groups.isna()
        if int(exact_offnet.sum()) != 2:
            raise ValueError(
                "official GSP archive must contain exactly two official GSP "
                "off-net rows with null groups"
            )
        if (raw_groups.isna() & ~exact_offnet).any():
            raise ValueError("official GSP group is null outside exact off-net rows")
        regions = regions.loc[~exact_offnet].copy()
        groups = regions["GSPGroup"].astype("string")
        if not groups.eq(groups.str.strip().str.upper()).all():
            raise ValueError("native GSP groups are not exact reviewed codes")
    else:
        regions = _read_region_file(path, "GSP")
        field = _one_source_field(
            regions,
            ("GSP_Group", "GSPGroup", "gsp_group"),
            "GSP regions",
        )
        groups = regions[field].astype("string").str.strip().str.upper()
    if groups.isna().any() or groups.eq("").any():
        raise ValueError("native GSP group is null or empty")
    if set(groups) != set(reviewed["gsp_group"]):
        raise ValueError("native GSP groups do not match the reviewed crosswalk")
    regions["gsp_group"] = groups
    regions = regions.merge(reviewed, on="gsp_group", how="left", validate="many_to_one")
    dissolved = regions.loc[
        :, ["gsp_group", "ofgem_region", "geometry"]
    ].dissolve(by=["gsp_group", "ofgem_region"], as_index=False)
    dissolved = _as_bng(dissolved, "dissolved GSP")
    if len(dissolved) != 14:
        raise ValueError("GSP regions must dissolve to exactly 14 group geometries")
    return dissolved.sort_values("gsp_group", kind="stable").reset_index(drop=True)


def _candidate_indices(regions: gpd.GeoDataFrame, point) -> list[int]:
    if point is None:
        return []
    indices = regions.sindex.query(point, predicate="intersects")
    return sorted(int(index) for index in indices)


def _unique_postcode_points(postcodes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    points = _as_bng(postcodes, "postcode points", allow_null_geometry=True)
    source_column = (
        "postcode_norm" if "postcode_norm" in points.columns else "pcds"
    )
    if source_column not in points:
        raise ValueError("postcode points are missing a postcode key")
    points["postcode_norm"] = points[source_column].map(_normalise_postcode)
    if "price_region_required_flag" not in points:
        points["price_region_required_flag"] = True
    _require_boolean(points, "price_region_required_flag")
    for _, group in points.groupby("postcode_norm", sort=False):
        geometry_keys = {
            None if geometry is None else geometry.wkb
            for geometry in group.geometry.tolist()
        }
        if len(geometry_keys) != 1:
            raise ValueError("conflicting coordinates for normalized postcode")
        if group["price_region_required_flag"].nunique(dropna=False) != 1:
            raise ValueError("conflicting carrier requirement for normalized postcode")
    points = points.drop_duplicates("postcode_norm", keep="first").reset_index(drop=True)
    present = points.geometry.dropna()
    if not present.geom_type.eq("Point").all():
        raise ValueError("postcode geometry must contain only points")
    return points


def assign_postcode_regions(
    postcodes,
    dno,
    gsp,
    ambiguity_metres: float = BOUNDARY_AMBIGUITY_METRES,
) -> gpd.GeoDataFrame:
    """Assign unique postcode points to canonical DNO regions with a GSP check.

    ``price_region_required_flag`` makes carrier semantics explicit.  If it is
    absent, all rows are treated as canonical gas/electricity rows and any
    unmatched coordinate or DNO region fails closed.
    """
    if not np.isfinite(ambiguity_metres) or ambiguity_metres < 0:
        raise ValueError("ambiguity_metres must be finite and non-negative")
    points = _unique_postcode_points(postcodes)
    dno_regions = _as_bng(dno, "DNO")
    gsp_regions = _as_bng(gsp, "GSP")
    _require_columns(dno_regions, ("ofgem_region",), "DNO")
    _require_columns(gsp_regions, ("gsp_group", "ofgem_region"), "GSP")
    if not dno_regions.geom_type.isin({"Polygon", "MultiPolygon"}).all():
        raise ValueError("DNO contains non-polygon geometry")
    if not gsp_regions.geom_type.isin({"Polygon", "MultiPolygon"}).all():
        raise ValueError("GSP contains non-polygon geometry")
    if dno_regions["ofgem_region"].isna().any() or gsp_regions[
        ["gsp_group", "ofgem_region"]
    ].isna().any().any():
        raise ValueError("region labels must not be null")
    canonical_regions = set(GSP_OFGEM_REGION_CROSSWALK.values())
    if (
        len(dno_regions) != 14
        or dno_regions["ofgem_region"].duplicated().any()
        or set(dno_regions["ofgem_region"]) != canonical_regions
    ):
        raise ValueError(
            "direct DNO input must contain exactly 14 canonical, dissolved regions"
        )
    expected_gsp_mapping = dict(GSP_OFGEM_REGION_CROSSWALK)
    if (
        len(gsp_regions) != 14
        or gsp_regions["gsp_group"].duplicated().any()
        or gsp_regions["ofgem_region"].duplicated().any()
    ):
        raise ValueError(
            "direct GSP input must contain exactly 14 canonical, dissolved groups"
        )
    observed_gsp_mapping = dict(
        zip(gsp_regions["gsp_group"], gsp_regions["ofgem_region"])
    )
    if observed_gsp_mapping != expected_gsp_mapping:
        raise ValueError(
            "direct GSP input must equal the canonical reviewed one-to-one crosswalk"
        )

    records: list[dict[str, object]] = []
    for _, source_row in points.iterrows():
        row = source_row.to_dict()
        point = source_row.geometry
        required = bool(source_row["price_region_required_flag"])
        dno_matches = _candidate_indices(dno_regions, point)
        gsp_matches = _candidate_indices(gsp_regions, point)
        if len(gsp_matches) > 1:
            raise ValueError(
                f"unresolved GSP multi-match for {source_row['postcode_norm']}"
            )

        if not dno_matches:
            if required:
                raise ValueError(
                    f"unmatched coordinate or DNO region for {source_row['postcode_norm']}"
                )
            row.update(
                {
                    "gsp_group": pd.NA,
                    "ofgem_region": pd.NA,
                    "dno_gsp_region": pd.NA,
                    "assignment_method": "unmatched_optional_carrier",
                    "distance_to_region_boundary_m": np.nan,
                    "boundary_ambiguity_flag": False,
                    "dno_gsp_disagreement_flag": False,
                    "unmatched_region_flag": True,
                    "region_assignment_warning_flag": True,
                }
            )
            records.append(row)
            continue

        gsp_match = (
            gsp_regions.iloc[gsp_matches[0]] if len(gsp_matches) == 1 else None
        )
        if len(dno_matches) > 1:
            candidate_regions = set(
                dno_regions.iloc[dno_matches]["ofgem_region"].tolist()
            )
            if (
                gsp_match is None
                or gsp_match["ofgem_region"] not in candidate_regions
            ):
                raise ValueError(
                    f"unresolved DNO boundary multi-match for {source_row['postcode_norm']}"
                )
            matching_dno = [
                index
                for index in dno_matches
                if dno_regions.iloc[index]["ofgem_region"]
                == gsp_match["ofgem_region"]
            ]
            if len(matching_dno) != 1:
                raise ValueError(
                    f"unresolved DNO boundary multi-match for {source_row['postcode_norm']}"
                )
            dno_match = dno_regions.iloc[matching_dno[0]]
            assignment_method = "postcode_point_dno_boundary_gsp_resolution"
        else:
            dno_match = dno_regions.iloc[dno_matches[0]]
            assignment_method = "postcode_point_dno"

        distance = float(point.distance(dno_match.geometry.boundary))
        ambiguous = distance <= float(ambiguity_metres)
        if gsp_match is None:
            if required:
                raise ValueError(
                    f"unmatched or ambiguous GSP cross-check for {source_row['postcode_norm']}"
                )
            gsp_group = pd.NA
            gsp_region = pd.NA
            disagreement = False
            warning = True
        else:
            gsp_group = gsp_match["gsp_group"]
            gsp_region = gsp_match["ofgem_region"]
            disagreement = bool(gsp_region != dno_match["ofgem_region"])
            if disagreement and not ambiguous:
                raise ValueError(
                    f"DNO/GSP disagreement beyond {ambiguity_metres:g} metres "
                    f"for {source_row['postcode_norm']}"
                )
            warning = disagreement
        row.update(
            {
                "gsp_group": gsp_group,
                "ofgem_region": dno_match["ofgem_region"],
                "dno_gsp_region": gsp_region,
                "assignment_method": assignment_method,
                "distance_to_region_boundary_m": distance,
                "boundary_ambiguity_flag": ambiguous,
                "dno_gsp_disagreement_flag": disagreement,
                "unmatched_region_flag": False,
                "region_assignment_warning_flag": warning,
            }
        )
        records.append(row)
    return gpd.GeoDataFrame(records, geometry="geometry", crs=TARGET_CRS)


def _validated_statistical_boundaries(
    boundaries: gpd.GeoDataFrame,
    *,
    code_candidates: tuple[str, ...],
    expected_count: int,
    label: str,
) -> tuple[gpd.GeoDataFrame, str]:
    if not isinstance(boundaries, gpd.GeoDataFrame):
        raise ValueError(f"{label} boundaries must be a GeoDataFrame")
    if boundaries.crs is None:
        raise ValueError(f"{label} boundary CRS is missing")
    if boundaries.crs.to_epsg() != 27700:
        raise ValueError(f"{label} boundaries must use EPSG:27700")
    result = _as_bng(boundaries, f"{label} boundaries")
    field = _one_source_field(result, code_candidates, f"{label} boundaries")
    codes = result[field].astype("string").str.strip()
    if codes.isna().any() or codes.eq("").any() or codes.duplicated().any():
        raise ValueError(f"{label} boundary codes must be complete and unique")
    if len(result) != expected_count or codes.nunique() != expected_count:
        count_label = "1,781" if expected_count == 1_781 else "six"
        raise ValueError(f"{label} boundaries must contain exactly {count_label} codes")
    result = result.copy()
    result[field] = codes
    return result, field


def _overlay_codes(
    points: gpd.GeoDataFrame, boundaries: gpd.GeoDataFrame, code_field: str
) -> tuple[list[object], list[int]]:
    codes: list[object] = []
    counts: list[int] = []
    for point in points.geometry:
        matches = _candidate_indices(boundaries, point)
        matched_codes = sorted(set(boundaries.iloc[matches][code_field].tolist()))
        counts.append(len(matched_codes))
        codes.append(matched_codes[0] if len(matched_codes) == 1 else pd.NA)
    return codes, counts


def validate_statistical_boundaries(
    postcodes,
    lsoa_boundaries,
    lad_boundaries,
) -> pd.DataFrame:
    """Audit ONSPD, overlay, and foundation codes without changing the latter."""
    raw_points = _as_bng(
        postcodes, "postcode statistical audit", allow_null_geometry=True
    )
    postcode_column = (
        "postcode_norm" if "postcode_norm" in raw_points.columns else "pcds"
    )
    if postcode_column not in raw_points:
        raise ValueError("postcode statistical audit is missing a postcode key")
    raw_points["postcode_norm"] = raw_points[postcode_column].map(
        _normalise_postcode
    )
    geography_columns = (
        "onspd_lsoa21cd",
        "onspd_ladcd",
        "foundation_lsoa21cd",
        "foundation_ladcd",
    )
    _require_columns(
        raw_points,
        geography_columns,
        "postcode statistical audit",
    )
    _require_non_null(
        raw_points,
        geography_columns,
        "postcode statistical audit",
    )
    postcode_geography_counts = raw_points.groupby("postcode_norm")[
        list(geography_columns)
    ].nunique(dropna=False)
    if postcode_geography_counts.gt(1).any().any():
        raise ValueError(
            "postcode has conflicting ONSPD/foundation statistical geography codes"
        )
    points = _unique_postcode_points(raw_points)
    lsoa, lsoa_field = _validated_statistical_boundaries(
        lsoa_boundaries,
        code_candidates=("LSOA21CD", "lsoa21cd"),
        expected_count=CANONICAL_EXPECTATIONS.lsoa_count,
        label="LSOA",
    )
    lad, lad_field = _validated_statistical_boundaries(
        lad_boundaries,
        code_candidates=("LAD24CD", "ladcd"),
        expected_count=CANONICAL_EXPECTATIONS.lad_count,
        label="LAD",
    )
    overlay_lsoa, overlay_lsoa_counts = _overlay_codes(points, lsoa, lsoa_field)
    overlay_lad, overlay_lad_counts = _overlay_codes(points, lad, lad_field)
    audit = pd.DataFrame(
        {
            "postcode_norm": points["postcode_norm"].tolist(),
            "onspd_lsoa21cd": points["onspd_lsoa21cd"].tolist(),
            "overlay_lsoa21cd": overlay_lsoa,
            "foundation_lsoa21cd": points["foundation_lsoa21cd"].tolist(),
            "lsoa_overlay_match_count": overlay_lsoa_counts,
            "onspd_ladcd": points["onspd_ladcd"].tolist(),
            "overlay_ladcd": overlay_lad,
            "foundation_ladcd": points["foundation_ladcd"].tolist(),
            "lad_overlay_match_count": overlay_lad_counts,
        }
    )
    comparisons = (
        ("onspd_lsoa_overlay", "onspd_lsoa21cd", "overlay_lsoa21cd"),
        ("foundation_lsoa_onspd", "foundation_lsoa21cd", "onspd_lsoa21cd"),
        ("foundation_lsoa_overlay", "foundation_lsoa21cd", "overlay_lsoa21cd"),
        ("onspd_lad_overlay", "onspd_ladcd", "overlay_ladcd"),
        ("foundation_lad_onspd", "foundation_ladcd", "onspd_ladcd"),
        ("foundation_lad_overlay", "foundation_ladcd", "overlay_ladcd"),
    )
    for label, left, right in comparisons:
        audit[f"{label}_mismatch_flag"] = (
            audit[left].astype("string") != audit[right].astype("string")
        ).fillna(True)
    return audit


def _aggregate_region_qa(
    bridge: pd.DataFrame, geography_columns: list[str]
) -> pd.DataFrame:
    group_columns = geography_columns + ["ofgem_region"]
    grouped = (
        bridge.groupby(group_columns, dropna=False, sort=True)
        .agg(
            property_count=("property_id", "size"),
            supported_property_count=("regulated_price_supported_flag", "sum"),
            postcode_count=("postcode_norm", "nunique"),
            boundary_ambiguous_property_count=(
                "boundary_ambiguity_flag",
                "sum",
            ),
            dno_gsp_disagreement_property_count=(
                "dno_gsp_disagreement_flag",
                "sum",
            ),
        )
        .reset_index()
    )
    denominators = bridge.groupby(geography_columns, dropna=False)[
        "property_id"
    ].transform("size")
    denominator_table = (
        bridge.assign(_denominator=denominators)
        .loc[:, geography_columns + ["_denominator"]]
        .drop_duplicates(geography_columns)
    )
    grouped = grouped.merge(
        denominator_table, on=geography_columns, how="left", validate="many_to_one"
    )
    grouped["property_share"] = (
        grouped["property_count"] / grouped.pop("_denominator")
    )
    grouped["unexpected_region_flag"] = grouped.apply(
        lambda row: (
            pd.isna(row["ofgem_region"])
            or row["ofgem_region"] != COMMON_REFERENCE_REGIONS.get(row["ladcd"])
        ),
        axis=1,
    )
    integer_columns = (
        "property_count",
        "supported_property_count",
        "postcode_count",
        "boundary_ambiguous_property_count",
        "dno_gsp_disagreement_property_count",
    )
    grouped.loc[:, list(integer_columns)] = grouped.loc[
        :, list(integer_columns)
    ].astype("int64")
    return grouped.loc[
        :,
        group_columns
        + [
            "property_count",
            "supported_property_count",
            "postcode_count",
            "property_share",
            "boundary_ambiguous_property_count",
            "dno_gsp_disagreement_property_count",
            "unexpected_region_flag",
        ],
    ]


def build_region_qa(
    property_bridge: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one-row-per-geography-region QA tables with full denominators."""
    required = (
        "property_id",
        "postcode_norm",
        "ladcd",
        "lsoa21cd",
        "ofgem_region",
        "regulated_price_supported_flag",
        "boundary_ambiguity_flag",
        "dno_gsp_disagreement_flag",
    )
    _require_columns(property_bridge, required, "property bridge")
    if property_bridge.empty:
        raise ValueError("property bridge is empty")
    _require_non_null(
        property_bridge,
        ("property_id", "postcode_norm", "ladcd", "lsoa21cd"),
        "property bridge",
    )
    if property_bridge["property_id"].duplicated().any():
        raise ValueError("duplicate property_id in property bridge")
    bridge = property_bridge.copy()
    bridge["postcode_norm"] = bridge["postcode_norm"].map(_normalise_postcode)
    for column in (
        "regulated_price_supported_flag",
        "boundary_ambiguity_flag",
        "dno_gsp_disagreement_flag",
    ):
        _require_boolean(bridge, column)
    postcode_geographies = bridge.groupby("postcode_norm")[
        ["ladcd", "lsoa21cd"]
    ].nunique(dropna=False)
    if postcode_geographies.gt(1).any().any():
        raise ValueError(
            "one normalized postcode maps to conflicting foundation geography"
        )
    postcode_regions = bridge.groupby("postcode_norm")["ofgem_region"].nunique(
        dropna=True
    )
    if postcode_regions.gt(1).any():
        raise ValueError("one normalized postcode maps to conflicting regions")
    lsoa_qa = _aggregate_region_qa(bridge, ["ladcd", "lsoa21cd"])
    lad_qa = _aggregate_region_qa(bridge, ["ladcd"])
    return lsoa_qa, lad_qa
