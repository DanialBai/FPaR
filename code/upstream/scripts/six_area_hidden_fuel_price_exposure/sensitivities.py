"""Sparse one-factor-at-a-time WP5 sensitivity calculations."""

from __future__ import annotations

from collections.abc import Mapping
import json

import numpy as np
import pandas as pd

from .config import (
    HIGH_RISK_QUANTILE,
    NOT_HIGH_FP_QUANTILE,
    STRICT_LOW_FP_QUANTILE,
    SUPPORT_CLASSIFICATION_FLOOR,
    SENSITIVITY_REGISTRY,
)
from .constructs import (
    add_hidden_exposure_constructs,
    grouped_inverse_cdf_quantile,
    type7_quantile,
)
from .support import BOUNDED_SUPPORT, HIGH_SUPPORT, NOT_ASSESSABLE


def build_equal_lad_weights(frame: pd.DataFrame, assessable_column: str) -> pd.Series:
    if assessable_column not in frame or "ladcd" not in frame:
        raise ValueError("equal-LAD weights require ladcd and assessability")
    mask = frame[assessable_column].fillna(False).astype(bool)
    lads = sorted(frame.loc[mask, "ladcd"].astype(str).unique())
    if len(lads) != 6:
        raise ValueError("equal-LAD weighting requires exactly six represented LADs")
    counts = frame.loc[mask].groupby("ladcd", sort=True).size()
    weights = pd.Series(0.0, index=frame.index, dtype=float)
    for ladcd, count in counts.items():
        weights.loc[mask & frame["ladcd"].eq(ladcd)] = 1.0 / (6.0 * float(count))
    if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("equal-LAD weights do not sum to one")
    return weights


def jaccard_overlap(reference, comparison) -> float:
    left = pd.Series(reference, dtype="boolean")
    right = pd.Series(comparison, dtype="boolean")
    if len(left) != len(right):
        raise ValueError("Jaccard inputs must have equal length")
    comparable = left.notna() & right.notna()
    left_bool = left.loc[comparable].astype(bool)
    right_bool = right.loc[comparable].astype(bool)
    union = (left_bool | right_bool).sum()
    if union == 0:
        return 1.0
    return float((left_bool & right_bool).sum() / union)


def transition_counts(reference, comparison) -> dict[str, int]:
    left = pd.Series(reference, dtype="boolean")
    right = pd.Series(comparison, dtype="boolean")
    if len(left) != len(right):
        raise ValueError("transition inputs must have equal length")
    comparable = left.notna() & right.notna()
    lval = left.loc[comparable].astype(bool)
    rval = right.loc[comparable].astype(bool)
    return {
        "stays_out": int((~lval & ~rval).sum()),
        "enters": int((~lval & rval).sum()),
        "leaves": int((lval & ~rval).sum()),
        "stays_in": int((lval & rval).sum()),
        "not_comparable": int((~comparable).sum()),
    }


def _classify(
    frame: pd.DataFrame,
    *,
    risk_quantile: float = HIGH_RISK_QUANTILE,
    broad_fp_quantile: float = NOT_HIGH_FP_QUANTILE,
    strict_fp_quantile: float = STRICT_LOW_FP_QUANTILE,
    support_floor: float = SUPPORT_CLASSIFICATION_FLOOR,
) -> tuple[pd.Series, pd.Series]:
    broad = pd.Series(pd.array([pd.NA] * len(frame), dtype="boolean"), index=frame.index)
    strict = pd.Series(pd.array([pd.NA] * len(frame), dtype="boolean"), index=frame.index)
    assessable = frame["core_eligible_share_of_coverage"].ge(float(support_floor))
    for _, index in frame.loc[assessable].groupby("ladcd", sort=True).groups.items():
        risk = pd.to_numeric(
            frame.loc[index, "mean_property_FPaR_P90_core_eligible"], errors="coerce"
        )
        fp = pd.to_numeric(
            frame.loc[index, "official_fuel_poverty_rate_2024"], errors="coerce"
        )
        if risk.isna().any() or fp.isna().any():
            raise ValueError("sensitivity inputs must be finite")
        risk_cut = type7_quantile(risk, risk_quantile)
        broad_cut = type7_quantile(fp, broad_fp_quantile)
        strict_cut = type7_quantile(fp, strict_fp_quantile)
        high = risk.ge(risk_cut)
        broad.loc[index] = (high & fp.lt(broad_cut)).to_numpy()
        strict.loc[index] = (high & fp.le(strict_cut)).to_numpy()
    return broad.astype("boolean"), strict.astype("boolean")


def _summary_row(
    reference: pd.DataFrame,
    comparison_broad: pd.Series,
    comparison_strict: pd.Series,
    family: str,
    sensitivity_id: str,
    *,
    reference_frame: str = "central_lsoa",
    continuous_direction_summary: str = "not_recomputed_threshold_only",
    comparison_status: str = "class_comparison_available",
) -> dict[str, object]:
    reference_broad = reference["hidden_fuel_price_exposure_broad"].astype("boolean")
    reference_strict = reference["hidden_fuel_price_exposure_strict"].astype("boolean")
    return {
        "sensitivity_family": family,
        "sensitivity_id": sensitivity_id,
        "reference_frame": reference_frame,
        "reference_denominator": int(reference_broad.notna().sum()),
        "comparison_denominator": int(comparison_broad.notna().sum()),
        "broad_class_reference_count": int(reference_broad.fillna(False).sum()),
        "broad_class_comparison_count": int(comparison_broad.fillna(False).sum()),
        "strict_class_reference_count": int(reference_strict.fillna(False).sum()),
        "strict_class_comparison_count": int(comparison_strict.fillna(False).sum()),
        "broad_jaccard": jaccard_overlap(reference_broad, comparison_broad),
        "strict_jaccard": jaccard_overlap(reference_strict, comparison_strict),
        "broad_transition_counts": json.dumps(
            transition_counts(reference_broad, comparison_broad), sort_keys=True
        ),
        "strict_transition_counts": json.dumps(
            transition_counts(reference_strict, comparison_strict), sort_keys=True
        ),
        "continuous_direction_summary": continuous_direction_summary,
        "comparison_status": comparison_status,
        "qa_status": "PASS",
    }


def build_threshold_sensitivity_summary(
    lsoa: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = (
        ("risk_threshold", "risk_p70", 0.70, 0.75, 0.25),
        ("risk_threshold", "risk_p80", 0.80, 0.75, 0.25),
        ("official_threshold", "fp_not_high_p70", 0.75, 0.70, 0.25),
        ("official_threshold", "fp_not_high_p80", 0.75, 0.80, 0.25),
        ("official_threshold", "fp_strict_low_p20", 0.75, 0.75, 0.20),
        ("official_threshold", "fp_strict_low_p30", 0.75, 0.75, 0.30),
    )
    summaries: list[dict[str, object]] = []
    membership_rows: list[pd.DataFrame] = []
    for family, sensitivity_id, risk_q, broad_q, strict_q in variants:
        broad, strict = _classify(
            lsoa,
            risk_quantile=risk_q,
            broad_fp_quantile=broad_q,
            strict_fp_quantile=strict_q,
        )
        summaries.append(
            _summary_row(
                lsoa,
                broad,
                strict,
                "threshold",
                sensitivity_id,
                continuous_direction_summary=json.dumps(
                    {"threshold_subfamily": family}, sort_keys=True
                ),
            )
        )
        membership_rows.append(
            pd.DataFrame(
                {
                    "lsoa21cd": lsoa["lsoa21cd"].astype(str),
                    "ladcd": lsoa["ladcd"].astype(str),
                    "sensitivity_family": "threshold",
                    "sensitivity_id": sensitivity_id,
                    "hidden_fuel_price_exposure_broad": broad,
                    "hidden_fuel_price_exposure_strict": strict,
                }
            )
        )
    return (
        pd.DataFrame(summaries).sort_values(
            ["sensitivity_family", "sensitivity_id"], kind="mergesort"
        ).reset_index(drop=True),
        pd.concat(membership_rows, ignore_index=True).sort_values(
            ["sensitivity_family", "sensitivity_id", "ladcd", "lsoa21cd"],
            kind="mergesort",
        ).reset_index(drop=True),
    )


def build_support_sensitivity_summary(
    lsoa: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[dict[str, object]] = []
    memberships: list[pd.DataFrame] = []
    for sensitivity_id, floor in (("support_p80", 0.80), ("support_p90", 0.90)):
        broad, strict = _classify(lsoa, support_floor=floor)
        summaries.append(
            _summary_row(
                lsoa,
                broad,
                strict,
                "support",
                sensitivity_id,
                continuous_direction_summary=json.dumps(
                    {"support_floor": floor}, sort_keys=True
                ),
            )
        )
        memberships.append(
            pd.DataFrame(
                {
                    "lsoa21cd": lsoa["lsoa21cd"].astype(str),
                    "ladcd": lsoa["ladcd"].astype(str),
                    "sensitivity_family": "support",
                    "sensitivity_id": sensitivity_id,
                    "comparison_assessable": lsoa[
                        "core_eligible_share_of_coverage"
                    ].ge(floor),
                    "hidden_fuel_price_exposure_broad": broad,
                    "hidden_fuel_price_exposure_strict": strict,
                }
            )
        )
    return (
        pd.DataFrame(summaries).sort_values("sensitivity_id", kind="mergesort").reset_index(drop=True),
        pd.concat(memberships, ignore_index=True).sort_values(
            ["sensitivity_id", "ladcd", "lsoa21cd"], kind="mergesort"
        ).reset_index(drop=True),
    )


def build_equal_lad_pooled_sensitivity(
    lsoa: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assessable = lsoa["core_eligible_share_of_coverage"].ge(
        SUPPORT_CLASSIFICATION_FLOOR
    )
    weights = build_equal_lad_weights(lsoa.assign(_assessable=assessable), "_assessable")
    selected = lsoa.loc[assessable]
    selected_weights = weights.loc[assessable]
    risk = pd.to_numeric(
        selected["mean_property_FPaR_P90_core_eligible"], errors="coerce"
    )
    official = pd.to_numeric(
        selected["official_fuel_poverty_rate_2024"], errors="coerce"
    )
    if risk.isna().any() or official.isna().any():
        raise ValueError("equal-LAD sensitivity requires complete finite inputs")
    risk_cut = grouped_inverse_cdf_quantile(risk, selected_weights, HIGH_RISK_QUANTILE)
    broad_cut = grouped_inverse_cdf_quantile(
        official, selected_weights, NOT_HIGH_FP_QUANTILE
    )
    strict_cut = grouped_inverse_cdf_quantile(
        official, selected_weights, STRICT_LOW_FP_QUANTILE
    )
    broad = pd.Series(pd.array([pd.NA] * len(lsoa), dtype="boolean"), index=lsoa.index)
    strict = pd.Series(pd.array([pd.NA] * len(lsoa), dtype="boolean"), index=lsoa.index)
    high = risk.ge(risk_cut)
    broad.loc[assessable] = (high & official.lt(broad_cut)).to_numpy()
    strict.loc[assessable] = (high & official.le(strict_cut)).to_numpy()
    summary = pd.DataFrame(
        [
            _summary_row(
                lsoa,
                broad,
                strict,
                "pooling",
                "equal_lad_pool",
                continuous_direction_summary=json.dumps(
                    {
                        "risk_cut": risk_cut,
                        "not_high_cut": broad_cut,
                        "strict_low_cut": strict_cut,
                    },
                    sort_keys=True,
                ),
            )
        ]
    )
    membership = pd.DataFrame(
        {
            "lsoa21cd": lsoa["lsoa21cd"].astype(str),
            "ladcd": lsoa["ladcd"].astype(str),
            "equal_lad_weight": weights,
            "hidden_fuel_price_exposure_broad": broad,
            "hidden_fuel_price_exposure_strict": strict,
        }
    )
    return summary, membership


def _comparison_status(share: pd.Series) -> pd.Series:
    return pd.Series(
        np.select(
            [share < 0.50, share < 0.80],
            [NOT_ASSESSABLE, BOUNDED_SUPPORT],
            default=HIGH_SUPPORT,
        ),
        index=share.index,
        dtype="string",
    )


def build_variant_sensitivity_summary(
    reference: pd.DataFrame,
    *,
    family: str,
    sensitivity_id: str,
    comparison: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required_reference = {
        "lsoa21cd",
        "ladcd",
        "official_fuel_poverty_rate_2024",
        "hidden_fuel_price_exposure_broad",
        "hidden_fuel_price_exposure_strict",
        "robust_visibility_misalignment",
    }
    required_comparison = {
        "lsoa21cd",
        "ladcd",
        "mean_property_FPaR_P90_core_eligible",
        "core_eligible_share_of_coverage",
    }
    if not required_reference <= set(reference) or not required_comparison <= set(comparison):
        raise ValueError("paired sensitivity input lacks required columns")
    for name, frame in (("reference", reference), ("comparison", comparison)):
        if frame["lsoa21cd"].isna().any() or not frame["lsoa21cd"].is_unique:
            raise ValueError(f"{name} sensitivity LSOA IDs must be unique")
    if set(reference["lsoa21cd"].astype(str)) != set(comparison["lsoa21cd"].astype(str)):
        raise ValueError("paired sensitivity LSOA key sets differ")
    context_columns = [
        "lsoa21cd",
        "ladcd",
        "official_fuel_poverty_rate_2024",
    ]
    candidate = reference[context_columns].merge(
        comparison[list(required_comparison)],
        on=["lsoa21cd", "ladcd"],
        how="inner",
        validate="one_to_one",
    )
    share = pd.to_numeric(candidate["core_eligible_share_of_coverage"], errors="coerce")
    if share.isna().any() or not share.between(0, 1).all():
        raise ValueError("paired sensitivity support share must lie in [0, 1]")
    candidate["hidden_exposure_assessability_status"] = _comparison_status(share)
    candidate = add_hidden_exposure_constructs(candidate)
    paired = reference[[
        "lsoa21cd",
        "robust_visibility_misalignment",
    ]].merge(
        candidate[["lsoa21cd", "robust_visibility_misalignment"]],
        on="lsoa21cd",
        suffixes=("_reference", "_comparison"),
        validate="one_to_one",
    )
    comparable = paired.dropna()
    difference = (
        comparable["robust_visibility_misalignment_comparison"]
        - comparable["robust_visibility_misalignment_reference"]
    )
    direction = {
        "comparable_lsoa_count": int(len(difference)),
        "positive_count": int((difference > 0).sum()),
        "zero_count": int(np.isclose(difference, 0.0, rtol=0.0, atol=1e-12).sum()),
        "negative_count": int((difference < 0).sum()),
        "mean_change": float(difference.mean()) if len(difference) else None,
    }
    summary = pd.DataFrame(
        [
            _summary_row(
                reference,
                candidate["hidden_fuel_price_exposure_broad"],
                candidate["hidden_fuel_price_exposure_strict"],
                family,
                sensitivity_id,
                continuous_direction_summary=json.dumps(direction, sort_keys=True),
            )
        ]
    )
    membership = candidate[
        [
            "lsoa21cd",
            "ladcd",
            "core_eligible_share_of_coverage",
            "hidden_exposure_assessability_status",
            "robust_visibility_misalignment",
            "hidden_fuel_price_exposure_broad",
            "hidden_fuel_price_exposure_strict",
        ]
    ].copy()
    membership.insert(2, "sensitivity_id", sensitivity_id)
    membership.insert(2, "sensitivity_family", family)
    return summary, membership


def validate_sensitivity_registry(path=SENSITIVITY_REGISTRY) -> pd.DataFrame:
    registry = pd.read_csv(path, dtype="string", keep_default_na=False)
    required = (
        "sensitivity_id",
        "family",
        "reference_value",
        "comparison_value",
        "cross_product_allowed",
        "review_status",
    )
    if tuple(registry.columns) != required:
        raise ValueError("sensitivity registry schema differs from contract")
    if registry["sensitivity_id"].isna().any() or not registry["sensitivity_id"].is_unique:
        raise ValueError("sensitivity registry IDs must be complete and unique")
    if set(registry["review_status"]) != {"reviewed"}:
        raise ValueError("sensitivity registry is not fully reviewed")
    allowed = registry["cross_product_allowed"].str.casefold().eq("true")
    if set(registry.loc[allowed, "sensitivity_id"]) != {"valid10_strict_uprn"}:
        raise ValueError("only the accepted combined sample may be a cross-product")
    prohibited = registry["sensitivity_id"].str.contains(r"(?:price.*income|income.*payment)", case=False)
    if prohibited.any():
        raise ValueError("unregistered sensitivity cross-product detected")
    return registry


def assemble_registered_sensitivity_summary(rows: pd.DataFrame) -> pd.DataFrame:
    registry = validate_sensitivity_registry()
    required = {"sensitivity_id", "sensitivity_family", "qa_status"}
    if not required <= set(rows):
        raise ValueError("sensitivity summary rows lack registered identity fields")
    if rows["sensitivity_id"].isna().any() or not rows["sensitivity_id"].is_unique:
        raise ValueError("sensitivity summary IDs must be complete and unique")
    expected = set(registry["sensitivity_id"])
    observed = set(rows["sensitivity_id"].astype(str))
    if observed != expected:
        raise ValueError(
            f"sensitivity summary does not cover the registry; missing={sorted(expected-observed)}, extra={sorted(observed-expected)}"
        )
    family = registry.set_index("sensitivity_id")["family"].to_dict()
    mismatch = rows.loc[
        rows.apply(
            lambda row: str(row["sensitivity_family"]) != str(family[str(row["sensitivity_id"])]),
            axis=1,
        )
    ]
    if not mismatch.empty:
        raise ValueError("sensitivity summary family differs from registry")
    if not rows["qa_status"].astype(str).eq("PASS").all():
        raise ValueError("sensitivity summary contains a non-passing row")
    return rows.sort_values(
        ["sensitivity_family", "sensitivity_id"], kind="mergesort"
    ).reset_index(drop=True)


def build_unpaired_geography_sensitivity(
    reference_lsoa: pd.DataFrame,
    comparison_msoa: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "hidden_fuel_price_exposure_broad",
        "hidden_fuel_price_exposure_strict",
    }
    if not required <= set(reference_lsoa) or not required <= set(comparison_msoa):
        raise ValueError("unpaired geography sensitivity lacks class fields")
    return pd.DataFrame(
        [
            {
                "sensitivity_family": "geography",
                "sensitivity_id": "msoa",
                "reference_frame": "central_lsoa",
                "reference_denominator": int(
                    reference_lsoa["hidden_fuel_price_exposure_broad"].notna().sum()
                ),
                "comparison_denominator": int(
                    comparison_msoa["hidden_fuel_price_exposure_broad"].notna().sum()
                ),
                "broad_class_reference_count": int(
                    reference_lsoa["hidden_fuel_price_exposure_broad"]
                    .astype("boolean")
                    .fillna(False)
                    .sum()
                ),
                "broad_class_comparison_count": int(
                    comparison_msoa["hidden_fuel_price_exposure_broad"]
                    .astype("boolean")
                    .fillna(False)
                    .sum()
                ),
                "strict_class_reference_count": int(
                    reference_lsoa["hidden_fuel_price_exposure_strict"]
                    .astype("boolean")
                    .fillna(False)
                    .sum()
                ),
                "strict_class_comparison_count": int(
                    comparison_msoa["hidden_fuel_price_exposure_strict"]
                    .astype("boolean")
                    .fillna(False)
                    .sum()
                ),
                "broad_jaccard": np.nan,
                "strict_jaccard": np.nan,
                "broad_transition_counts": pd.NA,
                "strict_transition_counts": pd.NA,
                "continuous_direction_summary": json.dumps(
                    {
                        "reference_unit": "LSOA",
                        "comparison_unit": "MSOA",
                        "identity_pairing": "not_applicable",
                    },
                    sort_keys=True,
                ),
                "comparison_status": "unpaired_geography_units",
                "qa_status": "PASS",
            }
        ]
    )


def build_pathway_only_sensitivity_row(
    *,
    family: str,
    sensitivity_id: str,
    reference_denominator: int,
    comparison_denominator: int,
    direction_summary: Mapping[str, object],
) -> pd.DataFrame:
    """Register a non-class pathway without fabricating FPaR membership."""
    status = (
        "separate_noncore_pathway_no_class"
        if str(family) == "oil"
        else "pathway_only_no_class_comparison"
    )
    return pd.DataFrame(
        [
            {
                "sensitivity_family": str(family),
                "sensitivity_id": str(sensitivity_id),
                "reference_frame": "central_lsoa",
                "reference_denominator": int(reference_denominator),
                "comparison_denominator": int(comparison_denominator),
                "broad_class_reference_count": pd.NA,
                "broad_class_comparison_count": pd.NA,
                "strict_class_reference_count": pd.NA,
                "strict_class_comparison_count": pd.NA,
                "broad_jaccard": np.nan,
                "strict_jaccard": np.nan,
                "broad_transition_counts": pd.NA,
                "strict_transition_counts": pd.NA,
                "continuous_direction_summary": json.dumps(
                    dict(direction_summary), sort_keys=True
                ),
                "comparison_status": status,
                "qa_status": "PASS",
            }
        ]
    )
