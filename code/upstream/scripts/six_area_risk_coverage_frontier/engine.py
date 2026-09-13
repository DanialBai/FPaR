"""Pure aggregation and frontier mathematics."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


PROPERTY_COLUMNS = {
    "property_id",
    "ladcd",
    "ladnm",
    "lsoa21cd",
    "scenario_id",
    "scenario_threshold_prob_gt_10",
}


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def assign_equal_count_quintiles(values: pd.Series, property_ids: pd.Series) -> pd.Categorical:
    """Assign deterministic, near-equal-count quintiles using value then ID order."""
    numeric = pd.to_numeric(values, errors="raise")
    ids = property_ids.astype("string")
    if numeric.isna().any() or ids.isna().any() or len(numeric) == 0:
        raise ValueError("quintile inputs must be non-empty and complete")
    order = pd.DataFrame({"value": numeric.to_numpy(), "property_id": ids.to_numpy()})
    order = order.sort_values(["value", "property_id"], kind="mergesort").index.to_numpy()
    codes = np.empty(len(order), dtype=np.int8)
    codes[order] = np.floor(np.arange(len(order), dtype=float) * 5.0 / len(order)).astype(np.int8)
    return pd.Categorical.from_codes(
        codes,
        categories=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"],
        ordered=True,
    )


def epc_band(values: pd.Series) -> pd.Categorical:
    normal = values.astype("string").str.upper()
    labels = np.select(
        [
            normal.isin(["A", "B"]),
            normal.eq("C"),
            normal.eq("D"),
            normal.isin(["E", "F", "G"]),
        ],
        ["A-B", "C", "D", "E-G"],
        default="Unknown",
    )
    return pd.Categorical(
        labels,
        categories=["A-B", "C", "D", "E-G", "Unknown"],
        ordered=True,
    )


def aggregate_lsoa_risk(properties: pd.DataFrame) -> pd.DataFrame:
    """Aggregate additive high-burden risk mass and its LSOA mean intensity."""
    _require_columns(properties, PROPERTY_COLUMNS, "property scenario panel")
    if properties[list(PROPERTY_COLUMNS)].isna().any().any():
        raise ValueError("property scenario panel contains missing required values")
    probability = pd.to_numeric(properties["scenario_threshold_prob_gt_10"], errors="raise")
    if (~np.isfinite(probability)).any() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("threshold probabilities must be finite and lie in [0, 1]")
    frame = properties.copy()
    frame["scenario_threshold_prob_gt_10"] = probability
    keys = ["scenario_id", "ladcd", "ladnm", "lsoa21cd"]
    result = (
        frame.groupby(keys, as_index=False, sort=True)
        .agg(
            core_property_count=("property_id", "size"),
            risk_mass=("scenario_threshold_prob_gt_10", "sum"),
            mean_threshold_probability=("scenario_threshold_prob_gt_10", "mean"),
        )
        .sort_values(keys, kind="mergesort")
        .reset_index(drop=True)
    )
    result["core_property_count"] = result["core_property_count"].astype("int64")
    return result


def rank_lsoa_risk(lsoa: pd.DataFrame, *, strata: list[str]) -> pd.DataFrame:
    """Rank LSOAs by risk intensity, with LSOA code as a deterministic tie-break."""
    required = [*strata, "lsoa21cd", "core_property_count", "risk_mass", "mean_threshold_probability"]
    _require_columns(lsoa, required, "LSOA risk table")
    if lsoa.duplicated([*strata, "lsoa21cd"]).any():
        raise ValueError("LSOA risk keys are duplicated")
    ranked = lsoa.sort_values(
        [*strata, "mean_threshold_probability", "lsoa21cd"],
        ascending=[True] * len(strata) + [False, True],
        kind="mergesort",
    ).copy()
    grouped = ranked.groupby(strata, sort=False, observed=True)
    ranked["risk_intensity_rank"] = grouped.cumcount() + 1
    ranked["stratum_lsoa_count"] = grouped["lsoa21cd"].transform("size").astype("int64")
    ranked["stratum_core_property_count"] = grouped["core_property_count"].transform("sum").astype("int64")
    ranked["stratum_risk_mass"] = grouped["risk_mass"].transform("sum")
    if (ranked["stratum_risk_mass"] <= 0).any():
        raise ValueError("every ranking stratum must contain positive risk mass")
    ranked["cumulative_risk_mass"] = grouped["risk_mass"].cumsum()
    ranked["cumulative_risk_coverage"] = ranked["cumulative_risk_mass"] / ranked["stratum_risk_mass"]
    return ranked.reset_index(drop=True)


def build_frontier(
    ranked: pd.DataFrame,
    *,
    targets: Iterable[float],
    strata: list[str],
) -> pd.DataFrame:
    """Return the highest-intensity LSOA prefix required at each target."""
    target_values = np.asarray(list(targets), dtype=float)
    if len(target_values) == 0 or np.any(~np.isfinite(target_values)):
        raise ValueError("coverage targets must be finite and non-empty")
    if np.any((target_values < 0) | (target_values > 1)):
        raise ValueError("coverage targets must lie in [0, 1]")
    if np.any(np.diff(target_values) < 0):
        raise ValueError("coverage targets must be sorted")

    rows: list[dict[str, object]] = []
    grouper: str | list[str] = strata[0] if len(strata) == 1 else strata
    for key, part in ranked.groupby(grouper, sort=True, observed=True):
        keys = (key,) if len(strata) == 1 else tuple(key)
        identity = dict(zip(strata, keys))
        part = part.sort_values("risk_intensity_rank", kind="mergesort").reset_index(drop=True)
        total_lsoas = int(len(part))
        total_properties = int(part["core_property_count"].sum())
        total_risk_mass = float(part["risk_mass"].sum())
        cumulative = part["cumulative_risk_coverage"].to_numpy(float)
        for target in target_values:
            if target == 0:
                selected_count = 0
            elif target == 1:
                selected_count = total_lsoas
            else:
                selected_count = int(np.searchsorted(cumulative, target, side="left") + 1)
            if selected_count:
                selected = part.iloc[:selected_count]
                selected_properties = int(selected["core_property_count"].sum())
                selected_risk_mass = float(selected["risk_mass"].sum())
                boundary_probability = float(selected.iloc[-1]["mean_threshold_probability"])
            else:
                selected_properties = 0
                selected_risk_mass = 0.0
                boundary_probability = float("nan")
            rows.append(
                {
                    **identity,
                    "coverage_target": float(target),
                    "selected_lsoa_count": selected_count,
                    "total_lsoa_count": total_lsoas,
                    "selected_core_property_count": selected_properties,
                    "total_core_property_count": total_properties,
                    "selected_risk_mass": selected_risk_mass,
                    "total_risk_mass": total_risk_mass,
                    "achieved_risk_coverage": selected_risk_mass / total_risk_mass,
                    "boundary_mean_threshold_probability": boundary_probability,
                }
            )
    return pd.DataFrame(rows).sort_values([*strata, "coverage_target"], kind="mergesort").reset_index(drop=True)


def build_equal_lad_summary(frontier_lad: pd.DataFrame) -> pd.DataFrame:
    """Summarise the same local coverage target applied separately in each LAD."""
    required = [
        "scenario_id",
        "ladcd",
        "coverage_target",
        "selected_lsoa_count",
        "total_lsoa_count",
        "selected_core_property_count",
        "total_core_property_count",
        "selected_risk_mass",
        "total_risk_mass",
        "boundary_mean_threshold_probability",
    ]
    _require_columns(frontier_lad, required, "within-LAD frontier")
    rows: list[dict[str, object]] = []
    for (scenario, target), part in frontier_lad.groupby(
        ["scenario_id", "coverage_target"], sort=True, observed=True
    ):
        cutoffs = part["boundary_mean_threshold_probability"].dropna().to_numpy(float)
        selected_risk = float(part["selected_risk_mass"].sum())
        total_risk = float(part["total_risk_mass"].sum())
        rows.append(
            {
                "scenario_id": scenario,
                "coverage_target": float(target),
                "lad_count": int(part["ladcd"].nunique()),
                "selected_lsoa_count": int(part["selected_lsoa_count"].sum()),
                "total_lsoa_count": int(part["total_lsoa_count"].sum()),
                "selected_lsoa_share": float(part["selected_lsoa_count"].sum() / part["total_lsoa_count"].sum()),
                "selected_core_property_count": int(part["selected_core_property_count"].sum()),
                "total_core_property_count": int(part["total_core_property_count"].sum()),
                "selected_core_property_share": float(
                    part["selected_core_property_count"].sum() / part["total_core_property_count"].sum()
                ),
                "selected_risk_mass": selected_risk,
                "total_risk_mass": total_risk,
                "achieved_risk_coverage": selected_risk / total_risk,
                "boundary_probability_min": float(np.min(cutoffs)) if len(cutoffs) else float("nan"),
                "boundary_probability_median": float(np.median(cutoffs)) if len(cutoffs) else float("nan"),
                "boundary_probability_max": float(np.max(cutoffs)) if len(cutoffs) else float("nan"),
                "coverage_design": "same target applied within each LAD",
            }
        )
    return pd.DataFrame(rows).sort_values(["scenario_id", "coverage_target"], kind="mergesort").reset_index(drop=True)


def build_landmark_membership(
    ranked: pd.DataFrame,
    frontier_lad: pd.DataFrame,
    *,
    landmarks: Iterable[float],
) -> pd.DataFrame:
    """Publish selected/not-selected LSOA membership at manuscript landmarks."""
    landmark_values = {round(float(value), 10) for value in landmarks}
    lookup = frontier_lad[
        frontier_lad["coverage_target"].round(10).isin(landmark_values)
    ][["scenario_id", "ladcd", "coverage_target", "selected_lsoa_count"]]
    rows: list[pd.DataFrame] = []
    for target in sorted(landmark_values):
        count = lookup[lookup["coverage_target"].round(10).eq(target)].drop(columns="coverage_target")
        part = ranked.merge(count, on=["scenario_id", "ladcd"], how="left", validate="many_to_one")
        if part["selected_lsoa_count"].isna().any():
            raise ValueError(f"missing frontier lookup at target {target}")
        part["coverage_target"] = target
        part["selected"] = part["risk_intensity_rank"] <= part["selected_lsoa_count"]
        rows.append(part)
    output = pd.concat(rows, ignore_index=True)
    columns = [
        "scenario_id",
        "coverage_target",
        "ladcd",
        "ladnm",
        "lsoa21cd",
        "risk_intensity_rank",
        "mean_threshold_probability",
        "risk_mass",
        "core_property_count",
        "selected",
    ]
    return output[columns].sort_values(
        ["scenario_id", "coverage_target", "ladcd", "risk_intensity_rank"],
        kind="mergesort",
    ).reset_index(drop=True)
