"""Reviewed EPC fuel applicability and privacy-safe property bridge."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd

from .config import GSP_OFGEM_REGION_CROSSWALK, OFGEM_REGIONS


CROSSWALK_COLUMNS = (
    "raw_main_fuel",
    "canonical_price_carrier",
    "regulated_price_supported_flag",
    "price_branch",
    "mapping_rationale",
    "review_status",
)
CANONICAL_CARRIERS = frozenset(
    {
        "mains_gas",
        "electricity",
        "heating_oil",
        "lpg",
        "solid_fuel_or_biomass",
        "heat_network_or_community",
        "no_system",
        "unknown",
    }
)
BRANCH_BY_CARRIER = {
    "mains_gas": "ofgem_regulated_region",
    "electricity": "ofgem_regulated_region",
    "heating_oil": "heating_oil_national",
    "lpg": "unsupported",
    "solid_fuel_or_biomass": "unsupported",
    "heat_network_or_community": "unsupported",
    "no_system": "unsupported",
    "unknown": "unsupported",
}
SUPPORTED_CARRIERS = frozenset({"mains_gas", "electricity", "heating_oil"})
REGION_REQUIRED_CARRIERS = frozenset({"mains_gas", "electricity"})
SAMPLE_COLUMNS = (
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
)
CARRIER_ASSIGNMENT_COLUMNS = (
    "property_id",
    "main_fuel",
    "canonical_price_carrier",
    "regulated_price_supported_flag",
    "price_branch",
    "mapping_rationale",
    "review_status",
    "price_region_required_flag",
)
POSTCODE_REGION_COLUMNS = (
    "postcode_norm",
    "ofgem_region",
    "gsp_group",
    "assignment_method",
    "boundary_ambiguity_flag",
    "dno_gsp_disagreement_flag",
)
BRIDGE_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    *SAMPLE_COLUMNS,
    "main_fuel",
    "canonical_price_carrier",
    "regulated_price_supported_flag",
    "ofgem_region",
    "gsp_group",
    "assignment_method",
    "boundary_ambiguity_flag",
    "dno_gsp_disagreement_flag",
    "price_region_required_flag",
)
FOUNDATION_BRIDGE_COLUMNS = (
    "property_id",
    "source_lad_code",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "msoa21cd",
    "postcode_norm",
    "main_fuel",
    *SAMPLE_COLUMNS,
)
_POSTCODE_PROPERTY_LEAKAGE_NAMES = frozenset(
    {
        "propertyid",
        "mainfuel",
        "energytariff",
        "paymentmethod",
        "multirate",
        "samplecoverage",
        "samplevalid10",
        "samplestrictuprn",
        "samplevalid10strictuprn",
        "uprn",
        "certificatenumber",
        "address",
        "address1",
        "address2",
        "address3",
    }
)
_CARRIER_DIGEST_ATTR = "carrier_assignment_digest"
DEFAULT_CARRIER_CROSSWALK_PATH = (
    Path(__file__).resolve().parents[2]
    / "materials"
    / "fuel_price_work"
    / "data"
    / "processed"
    / "epc_main_fuel_price_carrier_crosswalk.csv"
)
REQUIRED_ASSIGNMENT_METHODS = frozenset(
    {
        "postcode_point_dno",
        "postcode_point_dno_boundary_gsp_resolution",
    }
)


def _require_columns(
    frame: pd.DataFrame, columns: Iterable[str], label: str
) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def _require_non_null(
    frame: pd.DataFrame, columns: Iterable[str], label: str
) -> None:
    selected = frame.loc[:, list(columns)]
    if selected.isna().any().any():
        raise ValueError(f"{label} contains null required values")
    for column in selected.columns:
        if pd.api.types.is_string_dtype(selected[column]) and selected[
            column
        ].astype(str).str.strip().eq("").any():
            raise ValueError(f"{label} contains empty required values")


def _require_boolean(frame: pd.DataFrame, column: str, label: str) -> None:
    if column not in frame:
        raise ValueError(f"{label} is missing boolean column: {column}")
    if frame[column].isna().any():
        raise ValueError(f"{label} contains null boolean values: {column}")
    if not frame[column].map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).all():
        raise ValueError(f"{label} contains non-boolean values: {column}")


def _parse_boolean(series: pd.Series, label: str) -> pd.Series:
    normalized = series.astype("string").str.strip().str.casefold()
    if not normalized.isin({"true", "false"}).all():
        raise ValueError(f"{label} must contain only explicit true/false values")
    return normalized.eq("true").astype(bool)


def _normalise_column_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _normalise_postcode(value: object) -> str:
    if pd.isna(value):
        raise ValueError("postcode join key must not be null")
    normalized = re.sub(r"\s+", "", str(value)).upper()
    if not normalized or normalized == "NAN":
        raise ValueError("postcode join key must not be empty")
    return normalized


def _validate_crosswalk_frame(crosswalk: pd.DataFrame) -> pd.DataFrame:
    if tuple(crosswalk.columns) != CROSSWALK_COLUMNS:
        raise ValueError("carrier crosswalk schema/order does not match the contract")
    if crosswalk.empty:
        raise ValueError("carrier crosswalk is empty")
    result = crosswalk.copy()
    _require_non_null(result, CROSSWALK_COLUMNS, "carrier crosswalk")
    if result["raw_main_fuel"].duplicated().any():
        raise ValueError("carrier crosswalk contains duplicate raw_main_fuel values")
    if not set(result["canonical_price_carrier"]).issubset(CANONICAL_CARRIERS):
        raise ValueError("carrier crosswalk contains a non-canonical class")
    _require_boolean(
        result, "regulated_price_supported_flag", "carrier crosswalk"
    )
    if not result["review_status"].eq("reviewed").all():
        raise ValueError("carrier crosswalk contains an unreviewed row")
    if result["mapping_rationale"].astype(str).str.contains(
        r"\bother\b", case=False, regex=True
    ).any():
        raise ValueError("carrier crosswalk uses a non-auditable generic rationale")

    expected_branch = result["canonical_price_carrier"].map(BRANCH_BY_CARRIER)
    if not result["price_branch"].eq(expected_branch).all():
        raise ValueError("carrier crosswalk branch is inconsistent with its class")
    expected_support = result["canonical_price_carrier"].isin(SUPPORTED_CARRIERS)
    if not result["regulated_price_supported_flag"].eq(expected_support).all():
        raise ValueError("carrier crosswalk support flag is inconsistent with its class")
    return result


def load_carrier_crosswalk(path: Path) -> pd.DataFrame:
    """Load the reviewed exact-value crosswalk without normalization or fallback."""
    try:
        crosswalk = pd.read_csv(path, dtype="string", keep_default_na=True)
    except (FileNotFoundError, OSError, pd.errors.ParserError) as exc:
        raise ValueError("unable to read carrier crosswalk") from exc
    if tuple(crosswalk.columns) != CROSSWALK_COLUMNS:
        raise ValueError("carrier crosswalk schema/order does not match the contract")
    if crosswalk["regulated_price_supported_flag"].isna().any():
        raise ValueError("carrier crosswalk contains null support flags")
    crosswalk = crosswalk.copy()
    crosswalk["regulated_price_supported_flag"] = _parse_boolean(
        crosswalk["regulated_price_supported_flag"],
        "regulated_price_supported_flag",
    )
    return _validate_crosswalk_frame(crosswalk)


def validate_crosswalk_against_foundation(
    foundation: pd.DataFrame, crosswalk: pd.DataFrame
) -> None:
    """Require exact equality between raw foundation and reviewed fuel sets."""
    _require_columns(foundation, ("main_fuel",), "foundation")
    if foundation.empty:
        raise ValueError("foundation is empty")
    _require_non_null(foundation, ("main_fuel",), "foundation")
    reviewed = _validate_crosswalk_frame(crosswalk)
    foundation_values = set(foundation["main_fuel"].tolist())
    reviewed_values = set(reviewed["raw_main_fuel"].tolist())
    if foundation_values != reviewed_values:
        missing = sorted(foundation_values - reviewed_values)
        extra = sorted(reviewed_values - foundation_values)
        raise ValueError(
            "foundation/crosswalk raw fuel sets are not exact; "
            f"unseen_or_missing={missing}; stale_or_extra={extra}"
        )


def _assignment_digest(frame: pd.DataFrame) -> str:
    ordered = frame.loc[:, list(CARRIER_ASSIGNMENT_COLUMNS)].sort_values(
        "property_id", kind="stable"
    )
    hashed = pd.util.hash_pandas_object(ordered, index=False).to_numpy(
        dtype="uint64"
    )
    return sha256(hashed.tobytes()).hexdigest()


def _validate_carrier_assignments(carriers: pd.DataFrame) -> None:
    if tuple(carriers.columns) != CARRIER_ASSIGNMENT_COLUMNS:
        raise ValueError("carrier assignment schema/order does not match the contract")
    if carriers.empty:
        raise ValueError("carrier assignments are empty")
    _require_non_null(
        carriers,
        (
            "property_id",
            "main_fuel",
            "canonical_price_carrier",
            "price_branch",
            "mapping_rationale",
            "review_status",
        ),
        "carrier assignments",
    )
    if carriers["property_id"].duplicated().any():
        raise ValueError("carrier assignments contain duplicate property_id")
    for column in (
        "regulated_price_supported_flag",
        "price_region_required_flag",
    ):
        _require_boolean(carriers, column, "carrier assignments")
    if not set(carriers["canonical_price_carrier"]).issubset(
        CANONICAL_CARRIERS
    ):
        raise ValueError("carrier assignments contain a non-canonical class")
    expected_support = carriers["canonical_price_carrier"].isin(
        SUPPORTED_CARRIERS
    )
    expected_region = carriers["canonical_price_carrier"].isin(
        REGION_REQUIRED_CARRIERS
    )
    expected_branch = carriers["canonical_price_carrier"].map(
        BRANCH_BY_CARRIER
    )
    if not carriers["regulated_price_supported_flag"].eq(
        expected_support
    ).all():
        raise ValueError("carrier assignment support semantics are inconsistent")
    if not carriers["price_region_required_flag"].eq(expected_region).all():
        raise ValueError("carrier assignment region semantics are inconsistent")
    if not carriers["price_branch"].eq(expected_branch).all():
        raise ValueError("carrier assignment branch semantics are inconsistent")
    if not carriers["review_status"].eq("reviewed").all():
        raise ValueError("carrier assignments contain an unreviewed row")


def attach_carriers(
    foundation: pd.DataFrame, crosswalk: pd.DataFrame
) -> pd.DataFrame:
    """Attach only reviewed exact mappings to one row per foundation property."""
    _require_columns(foundation, ("property_id", "main_fuel"), "foundation")
    if foundation.empty:
        raise ValueError("foundation is empty")
    _require_non_null(
        foundation, ("property_id", "main_fuel"), "foundation"
    )
    if foundation["property_id"].duplicated().any():
        raise ValueError("foundation contains duplicate property_id")
    validate_crosswalk_against_foundation(foundation, crosswalk)
    reviewed = _validate_crosswalk_frame(crosswalk)
    assignments = foundation.loc[:, ["property_id", "main_fuel"]].merge(
        reviewed,
        left_on="main_fuel",
        right_on="raw_main_fuel",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if len(assignments) != len(foundation):
        raise ValueError("carrier attachment changed the property denominator")
    assignments = assignments.drop(columns="raw_main_fuel")
    assignments["price_region_required_flag"] = assignments[
        "canonical_price_carrier"
    ].isin(REGION_REQUIRED_CARRIERS)
    assignments = assignments.loc[:, list(CARRIER_ASSIGNMENT_COLUMNS)]
    _validate_carrier_assignments(assignments)
    assignments.attrs[_CARRIER_DIGEST_ATTR] = _assignment_digest(assignments)
    return assignments


def _validate_foundation_bridge_input(foundation: pd.DataFrame) -> None:
    _require_columns(foundation, FOUNDATION_BRIDGE_COLUMNS, "foundation")
    if foundation.empty:
        raise ValueError("foundation is empty")
    _require_non_null(
        foundation, FOUNDATION_BRIDGE_COLUMNS, "foundation"
    )
    if foundation["property_id"].duplicated().any():
        raise ValueError("foundation contains duplicate property_id")
    for column in SAMPLE_COLUMNS:
        _require_boolean(foundation, column, "foundation")
    normalized = foundation["postcode_norm"].map(_normalise_postcode)
    if not foundation["postcode_norm"].astype(str).eq(normalized).all():
        raise ValueError("foundation postcode join keys are not normalized")


def _validate_postcode_regions(postcode_regions: pd.DataFrame) -> None:
    _require_columns(
        postcode_regions, POSTCODE_REGION_COLUMNS, "postcode region bridge"
    )
    if postcode_regions.empty:
        raise ValueError("postcode region bridge is empty")
    _require_non_null(
        postcode_regions, ("postcode_norm",), "postcode region bridge"
    )
    normalized_names = {
        _normalise_column_name(column) for column in postcode_regions.columns
    }
    leakage = sorted(normalized_names & _POSTCODE_PROPERTY_LEAKAGE_NAMES)
    if leakage:
        raise ValueError(
            f"postcode region bridge contains property leakage: {leakage}"
        )
    normalized = postcode_regions["postcode_norm"].map(_normalise_postcode)
    if not postcode_regions["postcode_norm"].astype(str).eq(normalized).all():
        raise ValueError("postcode region join keys are not normalized")
    if postcode_regions["postcode_norm"].duplicated().any():
        raise ValueError("postcode region bridge contains duplicate postcode keys")
    for column in (
        "boundary_ambiguity_flag",
        "dno_gsp_disagreement_flag",
    ):
        _require_boolean(postcode_regions, column, "postcode region bridge")


def _require_exact_property_fuel_alignment(
    foundation: pd.DataFrame, carriers: pd.DataFrame
) -> None:
    foundation_keys = foundation.loc[
        :, ["property_id", "main_fuel"]
    ].sort_values("property_id", kind="stable").reset_index(drop=True)
    carrier_keys = carriers.loc[:, ["property_id", "main_fuel"]].sort_values(
        "property_id", kind="stable"
    ).reset_index(drop=True)
    if not foundation_keys.equals(carrier_keys):
        raise ValueError(
            "foundation and carrier property/fuel responsibilities are not exact"
        )
    recorded_digest = carriers.attrs.get(_CARRIER_DIGEST_ATTR)
    if (
        recorded_digest is None
        or recorded_digest != _assignment_digest(carriers)
    ):
        raise ValueError("carrier assignments were mutated after reviewed attachment")


def _require_authoritative_carrier_assignments(
    foundation: pd.DataFrame,
    carriers: pd.DataFrame,
    reviewed_crosswalk: pd.DataFrame,
) -> None:
    expected = attach_carriers(foundation, reviewed_crosswalk)
    expected_rows = expected.loc[:, list(CARRIER_ASSIGNMENT_COLUMNS)].sort_values(
        "property_id", kind="stable"
    ).reset_index(drop=True)
    observed_rows = carriers.loc[:, list(CARRIER_ASSIGNMENT_COLUMNS)].sort_values(
        "property_id", kind="stable"
    ).reset_index(drop=True)
    if not observed_rows.equals(expected_rows):
        raise ValueError(
            "carrier assignments differ from the authoritative reviewed crosswalk"
        )


def _canonical_crosswalk_subset(
    foundation: pd.DataFrame,
    reviewed_crosswalk: pd.DataFrame | None,
) -> pd.DataFrame:
    canonical = load_carrier_crosswalk(DEFAULT_CARRIER_CROSSWALK_PATH)
    foundation_fuels = set(foundation["main_fuel"])
    canonical_subset = canonical.loc[
        canonical["raw_main_fuel"].isin(foundation_fuels)
    ].reset_index(drop=True)
    validate_crosswalk_against_foundation(foundation, canonical_subset)
    if reviewed_crosswalk is None:
        return canonical_subset

    override = _validate_crosswalk_frame(reviewed_crosswalk)
    validate_crosswalk_against_foundation(foundation, override)
    comparison_columns = list(CROSSWALK_COLUMNS)
    canonical_rows = canonical_subset.loc[:, comparison_columns].sort_values(
        "raw_main_fuel", kind="stable"
    ).reset_index(drop=True)
    override_rows = override.loc[:, comparison_columns].sort_values(
        "raw_main_fuel", kind="stable"
    ).reset_index(drop=True)
    if not override_rows.equals(canonical_rows):
        raise ValueError(
            "reviewed crosswalk override differs from the canonical reviewed CSV"
        )
    return canonical_subset


def _validate_required_region_assignments(bridge: pd.DataFrame) -> None:
    required = bridge["price_region_required_flag"]
    columns = (
        "ofgem_region",
        "gsp_group",
        "assignment_method",
        "boundary_ambiguity_flag",
        "dno_gsp_disagreement_flag",
    )
    required_rows = bridge.loc[required, list(columns)].copy()
    if required_rows.isna().any().any():
        raise ValueError("regulated regional carrier is missing a region assignment")
    for column in ("ofgem_region", "gsp_group", "assignment_method"):
        required_rows[column] = required_rows[column].astype(str).str.strip()
        if required_rows[column].eq("").any():
            raise ValueError(
                f"regulated regional carrier has a blank {column} value"
            )
    if not required_rows["ofgem_region"].isin(OFGEM_REGIONS).all():
        raise ValueError("regulated regional carrier has an unknown Ofgem region")
    if not required_rows["gsp_group"].isin(
        GSP_OFGEM_REGION_CROSSWALK.keys()
    ).all():
        raise ValueError("regulated regional carrier has an unknown GSP group")
    if not required_rows["assignment_method"].isin(
        REQUIRED_ASSIGNMENT_METHODS
    ).all():
        raise ValueError("regulated regional carrier has an unknown assignment method")
    for column in (
        "boundary_ambiguity_flag",
        "dno_gsp_disagreement_flag",
    ):
        if not required_rows[column].map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).all():
            raise ValueError("regulated regional carrier has invalid region flags")

    gsp_regions = required_rows["gsp_group"].map(GSP_OFGEM_REGION_CROSSWALK)
    observed_disagreement = ~gsp_regions.eq(required_rows["ofgem_region"])
    declared_disagreement = required_rows[
        "dno_gsp_disagreement_flag"
    ].astype(bool)
    if not declared_disagreement.eq(observed_disagreement).all():
        raise ValueError("DNO/GSP disagreement flag does not match reviewed regions")
    boundary_ambiguous = required_rows["boundary_ambiguity_flag"].astype(bool)
    if (observed_disagreement & ~boundary_ambiguous).any():
        raise ValueError("DNO/GSP disagreement is not boundary-ambiguous")


def build_property_price_region_bridge(
    foundation: pd.DataFrame,
    carriers: pd.DataFrame,
    postcode_regions: pd.DataFrame,
    *,
    reviewed_crosswalk: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the locked bridge from the canonical reviewed carrier mapping."""
    _validate_foundation_bridge_input(foundation)
    _validate_carrier_assignments(carriers)
    _validate_postcode_regions(postcode_regions)
    _require_exact_property_fuel_alignment(foundation, carriers)
    authoritative_crosswalk = _canonical_crosswalk_subset(
        foundation, reviewed_crosswalk
    )
    _require_authoritative_carrier_assignments(
        foundation, carriers, authoritative_crosswalk
    )

    foundation_postcodes = set(foundation["postcode_norm"])
    region_postcodes = set(postcode_regions["postcode_norm"])
    if foundation_postcodes != region_postcodes:
        missing = sorted(foundation_postcodes - region_postcodes)
        extra = sorted(region_postcodes - foundation_postcodes)
        raise ValueError(
            "foundation/postcode-region join keys are not exact; "
            f"missing={missing}; extra={extra}"
        )

    base = foundation.loc[:, list(FOUNDATION_BRIDGE_COLUMNS)].copy()
    carrier_fields = carriers.drop(columns="main_fuel")
    base = base.merge(
        carrier_fields,
        on="property_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    region_fields = postcode_regions.loc[:, list(POSTCODE_REGION_COLUMNS)]
    bridge = base.merge(
        region_fields,
        on="postcode_norm",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if len(bridge) != len(foundation):
        raise ValueError("property bridge changed the foundation denominator")
    if bridge["property_id"].duplicated().any():
        raise ValueError("property bridge contains duplicate property_id")

    _validate_required_region_assignments(bridge)

    required = bridge["price_region_required_flag"]
    optional = ~required
    bridge.loc[
        optional, ["ofgem_region", "gsp_group", "assignment_method"]
    ] = pd.NA
    bridge.loc[
        optional,
        ["boundary_ambiguity_flag", "dno_gsp_disagreement_flag"],
    ] = False
    bridge = bridge.loc[:, list(BRIDGE_COLUMNS)]
    for column in (
        *SAMPLE_COLUMNS,
        "regulated_price_supported_flag",
        "boundary_ambiguity_flag",
        "dno_gsp_disagreement_flag",
        "price_region_required_flag",
    ):
        bridge[column] = bridge[column].astype(bool)
    if len(bridge) != len(foundation):
        raise ValueError("property bridge denominator does not match foundation")
    for column in SAMPLE_COLUMNS:
        if int(bridge[column].sum()) != int(foundation[column].sum()):
            raise ValueError(f"property bridge changed sample denominator: {column}")
    return bridge
