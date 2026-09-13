"""Associative, non-causal mechanism models with grouped uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm


def build_composition_design_matrix(
    composition: pd.DataFrame,
    *,
    references: Mapping[str, str],
    population: str = "core",
) -> pd.DataFrame:
    """Pivot registered composition shares while omitting one fixed reference."""
    required = {"lsoa21cd", "population", "dimension", "group_value", "share"}
    missing = sorted(required - set(composition.columns))
    if missing:
        raise ValueError(f"composition design input is missing columns: {missing}")
    selected = composition.loc[
        composition["population"].astype(str).eq(str(population))
        & composition["dimension"].astype(str).isin(references)
    ].copy()
    if selected.empty:
        raise ValueError("registered composition design population is empty")
    observed_dimensions = set(selected["dimension"].astype(str))
    if observed_dimensions != set(references):
        raise ValueError("composition design lacks a registered dimension")
    for dimension, reference in references.items():
        values = set(
            selected.loc[
                selected["dimension"].astype(str).eq(str(dimension)), "group_value"
            ].astype(str)
        )
        if str(reference) not in values:
            raise ValueError(
                f"registered composition reference is absent: {dimension}={reference}"
            )
    selected["design_column"] = (
        selected["dimension"].astype(str)
        + "__"
        + selected["group_value"].astype(str)
    )
    if selected.duplicated(["lsoa21cd", "design_column"]).any():
        raise ValueError("composition design contains duplicate LSOA/category rows")
    matrix = selected.pivot(
        index="lsoa21cd", columns="design_column", values="share"
    ).fillna(0.0)
    reference_columns = {
        f"{dimension}__{reference}" for dimension, reference in references.items()
    }
    missing_references = sorted(reference_columns - set(matrix.columns))
    if missing_references:
        raise ValueError(f"composition reference columns are absent: {missing_references}")
    matrix = matrix.drop(columns=sorted(reference_columns))
    matrix = matrix.reindex(sorted(matrix.columns), axis=1).reset_index()
    if not np.isfinite(matrix.drop(columns=["lsoa21cd"]).to_numpy(dtype=float)).all():
        raise ValueError("composition design shares must be finite")
    return matrix


def robust_standardise(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or (~np.isfinite(numeric)).any():
        raise ValueError("robust-standardisation input must be finite")
    q25 = float(numeric.quantile(0.25, interpolation="linear"))
    q75 = float(numeric.quantile(0.75, interpolation="linear"))
    iqr = q75 - q25
    if iqr <= 0:
        raise ValueError("robust-standardisation IQR must be positive")
    return (numeric - float(numeric.median())) / iqr


def build_fixed_effect_design_matrix(
    frame: pd.DataFrame, fixed_effect: str | None
) -> pd.DataFrame:
    """Return deterministic reference-coded fixed effects without an intercept."""
    if fixed_effect is None:
        return pd.DataFrame(index=frame.index)
    if fixed_effect not in frame:
        raise ValueError("fixed-effect column is missing")
    values = frame[fixed_effect].astype("string")
    if values.isna().any() or values.nunique() < 2:
        raise ValueError("fixed effect requires at least two complete categories")
    dummies = pd.get_dummies(
        values,
        prefix=fixed_effect,
        drop_first=True,
        dtype=float,
    )
    return dummies.reindex(sorted(dummies.columns), axis=1)


@dataclass(frozen=True)
class FullRankSelection:
    kept: tuple[str, ...]
    dropped: tuple[str, ...]


def deterministic_full_rank_predictors(
    frame: pd.DataFrame,
    *,
    predictors: tuple[str, ...],
    fixed_effect: str | None = None,
    base_predictors: tuple[str, ...] = (),
) -> FullRankSelection:
    """Keep predictors in registered order only when they increase exact matrix rank."""
    ordered = (*base_predictors, *predictors)
    if len(set(ordered)) != len(ordered):
        raise ValueError("full-rank selection predictors must be unique")
    missing = sorted(set(ordered) - set(frame.columns))
    if missing:
        raise ValueError(f"full-rank selection is missing columns: {missing}")
    fixed = build_fixed_effect_design_matrix(frame, fixed_effect)
    base = frame.loc[:, list(base_predictors)].apply(pd.to_numeric, errors="coerce")
    matrix = pd.concat([base, fixed], axis=1).astype(float)
    matrix.insert(0, "const", 1.0)
    if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("full-rank selection base must be complete and finite")
    current = matrix.to_numpy(dtype=float)
    current_rank = int(np.linalg.matrix_rank(current))
    if current_rank != current.shape[1]:
        raise ValueError("full-rank selection base is rank deficient")
    kept: list[str] = []
    dropped: list[str] = []
    for predictor in predictors:
        values = pd.to_numeric(frame[predictor], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("full-rank selection predictor must be complete and finite")
        candidate = np.column_stack([current, values])
        rank = int(np.linalg.matrix_rank(candidate))
        if rank > current_rank:
            kept.append(predictor)
            current = candidate
            current_rank = rank
        else:
            dropped.append(predictor)
    return FullRankSelection(tuple(kept), tuple(dropped))


def deterministic_group_folds(
    frame: pd.DataFrame,
    group_col: str,
    strata_col: str,
    n_folds: int,
    *,
    seed: int,
) -> pd.Series:
    if int(n_folds) < 2:
        raise ValueError("at least two folds are required")
    pairs = frame[[group_col, strata_col]].drop_duplicates()
    if pairs[group_col].duplicated().any():
        raise ValueError("a grouped fold ID cannot cross strata")
    mapping: dict[object, int] = {}
    for stratum, group in pairs.groupby(strata_col, sort=True):
        ids = group[group_col].tolist()
        if len(ids) < int(n_folds):
            raise ValueError(f"stratum {stratum} has fewer groups than folds")
        ordered = sorted(
            ids,
            key=lambda value: sha256(
                f"{seed}|{stratum}|{value}".encode("utf-8")
            ).hexdigest(),
        )
        for position, value in enumerate(ordered):
            mapping[value] = position % int(n_folds)
    folds = frame[group_col].map(mapping)
    if folds.isna().any():
        raise ValueError("fold assignment is incomplete")
    return folds.astype("int64")


def _model_frame(
    frame: pd.DataFrame,
    outcome: str,
    predictors: tuple[str, ...],
    fixed_effect: str | None,
) -> tuple[pd.Series, pd.DataFrame]:
    required = {outcome, *predictors}
    if fixed_effect:
        required.add(fixed_effect)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"model input is missing columns: {missing}")
    y = pd.to_numeric(frame[outcome], errors="coerce")
    x = frame.loc[:, list(predictors)].apply(pd.to_numeric, errors="coerce")
    if fixed_effect:
        dummies = build_fixed_effect_design_matrix(frame, fixed_effect)
        x = pd.concat([x, dummies], axis=1)
    x = sm.add_constant(x.astype(float), has_constant="add")
    if y.isna().any() or x.isna().any().any():
        raise ValueError("model input contains missing or non-numeric values")
    if (~np.isfinite(y)).any() or (~np.isfinite(x.to_numpy())).any():
        raise ValueError("model input must be finite")
    if np.linalg.matrix_rank(x.to_numpy()) < x.shape[1]:
        raise ValueError("model matrix is rank deficient")
    return y.astype(float), x


def fit_clustered_linear_association(
    frame: pd.DataFrame,
    *,
    outcome: str,
    predictors: tuple[str, ...],
    cluster: str,
    fixed_effect: str | None = None,
) -> pd.DataFrame:
    if cluster not in frame:
        raise ValueError("cluster column is missing")
    if frame[cluster].nunique() < 2:
        raise ValueError("at least two clusters are required")
    y, x = _model_frame(frame, outcome, predictors, fixed_effect)
    fit = sm.OLS(y, x).fit(
        cov_type="cluster", cov_kwds={"groups": frame[cluster].astype(str)}
    )
    intervals = fit.conf_int(alpha=0.05)
    influence = fit.get_influence()
    leverage = influence.hat_matrix_diag
    cooks_distance = influence.cooks_distance[0]
    residual_skewness = float(pd.Series(fit.resid).skew())
    return pd.DataFrame(
        {
            "term": fit.params.index.astype(str),
            "coefficient": fit.params.to_numpy(dtype=float),
            "std_error": fit.bse.to_numpy(dtype=float),
            "ci_low": intervals.iloc[:, 0].to_numpy(dtype=float),
            "ci_high": intervals.iloc[:, 1].to_numpy(dtype=float),
            "p_value": fit.pvalues.to_numpy(dtype=float),
            "model_role": "composition_adjusted_association",
            "model_status": "fit_associative",
            "n_observations": int(fit.nobs),
            "n_clusters": int(frame[cluster].nunique()),
            "r_squared": float(fit.rsquared),
            "condition_number": float(np.linalg.cond(x.to_numpy(dtype=float))),
            "max_leverage": float(np.max(leverage)),
            "max_cooks_distance": float(np.max(cooks_distance)),
            "residual_skewness": residual_skewness,
        }
    )


def stratified_cluster_resample(
    frame: pd.DataFrame,
    *,
    cluster_col: str,
    strata_col: str,
    seed: int,
) -> pd.DataFrame:
    """Draw whole clusters with replacement independently inside each stratum."""
    required = {cluster_col, strata_col}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"cluster bootstrap input is missing columns: {missing}")
    pairs = frame[[cluster_col, strata_col]].drop_duplicates()
    if pairs[cluster_col].duplicated().any():
        raise ValueError("a bootstrap cluster cannot cross strata")
    rng = np.random.default_rng(int(seed))
    parts: list[pd.DataFrame] = []
    for stratum, group in pairs.groupby(strata_col, sort=True):
        clusters = sorted(group[cluster_col].tolist(), key=str)
        if len(clusters) < 2:
            raise ValueError(f"stratum {stratum} has fewer than two clusters")
        sampled = rng.choice(np.asarray(clusters, dtype=object), size=len(clusters), replace=True)
        for position, cluster in enumerate(sampled):
            selected = frame.loc[frame[cluster_col].eq(cluster)].copy()
            selected["_bootstrap_source_cluster"] = str(cluster)
            selected["_bootstrap_cluster_copy"] = f"{stratum}|{position:06d}"
            parts.append(selected)
    result = pd.concat(parts, ignore_index=True)
    expected = frame.groupby(strata_col, sort=True).size()
    observed = result.groupby(strata_col, sort=True).size()
    if not expected.equals(observed):
        raise ValueError("cluster bootstrap changed a stratum row count")
    return result


def _equal_strata_mean_difference(
    frame: pd.DataFrame,
    *,
    value_col: str,
    group_col: str,
    strata_col: str,
) -> float:
    values = pd.to_numeric(frame[value_col], errors="coerce")
    groups = frame[group_col].astype("boolean")
    if values.isna().any() or groups.isna().any() or (~np.isfinite(values)).any():
        raise ValueError("bootstrap contrast inputs must be complete and finite")
    contrasts: list[float] = []
    for stratum, index in frame.groupby(strata_col, sort=True).groups.items():
        selected_values = values.loc[index]
        selected_groups = groups.loc[index].astype(bool)
        if selected_groups.sum() == 0 or (~selected_groups).sum() == 0:
            raise ValueError(f"bootstrap contrast lacks both groups in stratum {stratum}")
        contrasts.append(
            float(selected_values.loc[selected_groups].mean())
            - float(selected_values.loc[~selected_groups].mean())
        )
    return float(np.mean(contrasts))


def cluster_bootstrap_contrast(
    frame: pd.DataFrame,
    *,
    value_col: str,
    group_col: str,
    cluster_col: str,
    strata_col: str,
    draws: int,
    seed: int,
) -> dict[str, object]:
    """Equal-stratum descriptive contrast with whole-cluster percentile bounds."""
    if int(draws) <= 0:
        raise ValueError("bootstrap draw count must be positive")
    estimate = _equal_strata_mean_difference(
        frame, value_col=value_col, group_col=group_col, strata_col=strata_col
    )
    values = pd.to_numeric(frame[value_col], errors="coerce")
    groups = frame[group_col].astype("boolean")
    if values.isna().any() or groups.isna().any() or (~np.isfinite(values)).any():
        raise ValueError("bootstrap contrast inputs must be complete and finite")
    work = frame[[cluster_col, strata_col]].copy()
    work["_value"] = values.to_numpy(dtype=float)
    work["_group"] = groups.astype(bool).to_numpy()
    if work[[cluster_col, strata_col]].drop_duplicates()[cluster_col].duplicated().any():
        raise ValueError("a bootstrap cluster cannot cross strata")
    summaries: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for _, stratum in work.groupby(strata_col, sort=True):
        rows = []
        for _, cluster_frame in stratum.groupby(cluster_col, sort=True):
            member = cluster_frame["_group"].to_numpy(dtype=bool)
            cluster_values = cluster_frame["_value"].to_numpy(dtype=float)
            rows.append(
                (
                    float(cluster_values[~member].sum()),
                    int((~member).sum()),
                    float(cluster_values[member].sum()),
                    int(member.sum()),
                )
            )
        array = np.asarray(rows, dtype=float)
        if len(array) < 2:
            raise ValueError("each bootstrap stratum requires at least two clusters")
        summaries.append((array[:, 0], array[:, 1], array[:, 2], array[:, 3]))
    rng = np.random.default_rng(int(seed))
    simulated: list[float] = []
    failed = 0
    for _ in range(int(draws)):
        stratum_differences: list[float] = []
        for sum_zero, count_zero, sum_one, count_one in summaries:
            sampled = rng.integers(0, len(sum_zero), size=len(sum_zero))
            denominator_zero = float(count_zero[sampled].sum())
            denominator_one = float(count_one[sampled].sum())
            if denominator_zero <= 0 or denominator_one <= 0:
                stratum_differences = []
                break
            stratum_differences.append(
                float(sum_one[sampled].sum() / denominator_one)
                - float(sum_zero[sampled].sum() / denominator_zero)
            )
        if stratum_differences:
            simulated.append(float(np.mean(stratum_differences)))
        else:
            failed += 1
    minimum_success = max(20, int(np.ceil(int(draws) * 0.80)))
    if len(simulated) < minimum_success:
        return {
            "estimate": estimate,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "bootstrap_draws": int(draws),
            "bootstrap_successful_draws": len(simulated),
            "bootstrap_failed_draws": failed,
            "model_status": "not_fit_insufficient_bootstrap_draws",
        }
    simulated_values = np.asarray(simulated, dtype=float)
    low, high = np.quantile(simulated_values, [0.025, 0.975], method="linear")
    return {
        "estimate": estimate,
        "ci_low": float(min(low, estimate)),
        "ci_high": float(max(high, estimate)),
        "bootstrap_draws": int(draws),
        "bootstrap_successful_draws": len(simulated),
        "bootstrap_failed_draws": failed,
        "model_status": "fit_descriptive_cluster_bootstrap",
    }


def _profile_group_statistics(
    frame: pd.DataFrame,
    *,
    value_col: str,
    group_col: str,
    strata_col: str,
    equal_strata: bool,
) -> dict[str, float | int]:
    values = pd.to_numeric(frame[value_col], errors="coerce")
    groups = frame[group_col].astype("boolean")
    if values.isna().any() or groups.isna().any() or (~np.isfinite(values)).any():
        raise ValueError("descriptive profile inputs must be complete and finite")

    def summaries(selected: pd.Series) -> tuple[float, float, float, float]:
        if selected.empty:
            return (np.nan, np.nan, np.nan, np.nan)
        q25, median, q75 = selected.quantile(
            [0.25, 0.50, 0.75], interpolation="linear"
        )
        return float(selected.mean()), float(q25), float(median), float(q75)

    if equal_strata:
        member_rows: list[tuple[float, float, float, float]] = []
        comparator_rows: list[tuple[float, float, float, float]] = []
        for _, index in frame.groupby(strata_col, sort=True).groups.items():
            selected_values = values.loc[index]
            selected_groups = groups.loc[index].astype(bool)
            member_rows.append(summaries(selected_values.loc[selected_groups]))
            comparator_rows.append(summaries(selected_values.loc[~selected_groups]))
        member_array = np.asarray(member_rows, dtype=float)
        comparator_array = np.asarray(comparator_rows, dtype=float)
        member = tuple(np.mean(member_array, axis=0))
        comparator = tuple(np.mean(comparator_array, axis=0))
        lad_count = len(member_rows)
    else:
        member = summaries(values.loc[groups.astype(bool)])
        comparator = summaries(values.loc[~groups.astype(bool)])
        lad_count = 1
    return {
        "member_count": int(groups.fillna(False).sum()),
        "comparator_count": int((~groups.fillna(False)).sum()),
        "member_mean": member[0],
        "member_q25": member[1],
        "member_median": member[2],
        "member_q75": member[3],
        "member_iqr": member[3] - member[1],
        "comparator_mean": comparator[0],
        "comparator_q25": comparator[1],
        "comparator_median": comparator[2],
        "comparator_q75": comparator[3],
        "comparator_iqr": comparator[3] - comparator[1],
        "profile_lad_count": int(lad_count),
    }


def build_class_comparator_profiles(
    frame: pd.DataFrame,
    *,
    profile_specs: Mapping[str, Mapping[str, str]],
    variable_blocks: Mapping[str, Sequence[str]],
    cluster_col: str,
    strata_col: str,
    strata_name_col: str | None,
    draws: int,
    seed: int,
) -> pd.DataFrame:
    """Build complete unadjusted LAD and equal-LAD mechanism profiles."""
    if int(draws) <= 0:
        raise ValueError("descriptive profile bootstrap draws must be positive")
    if not profile_specs or not variable_blocks:
        raise ValueError("descriptive profile specifications must not be empty")
    variables = [str(value) for values in variable_blocks.values() for value in values]
    if len(variables) != len(set(variables)):
        raise ValueError("descriptive profile variables must belong to one block only")
    required = {cluster_col, strata_col, *variables}
    if strata_name_col is not None:
        required.add(strata_name_col)
    for spec in profile_specs.values():
        required.update((str(spec["visibility_col"]), str(spec["member_col"])))
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"descriptive profile input is missing columns: {missing}")
    if frame.empty:
        raise ValueError("descriptive profile input must not be empty")
    geography = frame[[cluster_col, strata_col]].drop_duplicates()
    if geography[cluster_col].duplicated().any():
        raise ValueError("a descriptive-profile cluster cannot cross LADs")
    if strata_name_col is not None:
        names = frame[[strata_col, strata_name_col]].drop_duplicates()
        if names[strata_col].duplicated().any():
            raise ValueError("descriptive-profile LAD names are inconsistent")
        name_by_stratum = dict(zip(names[strata_col].astype(str), names[strata_name_col].astype(str)))
    else:
        name_by_stratum = {
            str(value): str(value)
            for value in sorted(frame[strata_col].astype(str).unique())
        }

    numeric_sources: dict[str, pd.Series] = {}
    scaled_sources: dict[str, pd.Series | None] = {}
    scale_metadata: dict[str, tuple[float, float]] = {}
    for variable in variables:
        numeric = pd.to_numeric(frame[variable], errors="coerce")
        if numeric.isna().any() or (~np.isfinite(numeric)).any():
            raise ValueError(f"descriptive profile variable must be finite: {variable}")
        q25, q75 = numeric.quantile([0.25, 0.75], interpolation="linear")
        median = float(numeric.median())
        iqr = float(q75 - q25)
        numeric_sources[variable] = numeric
        scale_metadata[variable] = (median, iqr)
        scaled_sources[variable] = None if iqr <= 0 else (numeric - median) / iqr

    rows: list[dict[str, object]] = []
    block_by_variable = {
        str(variable): str(block_id)
        for block_id, block_variables in variable_blocks.items()
        for variable in block_variables
    }
    ordered_strata = sorted(frame[strata_col].astype(str).unique())
    for scope, spec in profile_specs.items():
        visibility_col = str(spec["visibility_col"])
        member_col = str(spec["member_col"])
        visibility = frame[visibility_col].astype("boolean")
        member = frame[member_col].astype("boolean")
        if visibility.isna().any() or member.isna().any():
            raise ValueError(f"descriptive profile class inputs are incomplete: {scope}")
        visible_index = frame.index[visibility.astype(bool)]
        if visible_index.empty:
            raise ValueError(f"descriptive profile visibility scope is empty: {scope}")
        for variable in variables:
            work = frame.loc[visible_index, [cluster_col, strata_col]].copy()
            work["_profile_raw"] = numeric_sources[variable].loc[visible_index].to_numpy(dtype=float)
            work["_profile_member"] = member.loc[visible_index].to_numpy(dtype=bool)
            scaled = scaled_sources[variable]
            if scaled is not None:
                work["_profile_scaled"] = scaled.loc[visible_index].to_numpy(dtype=float)
            levels: list[tuple[str, str, str, pd.DataFrame, bool]] = [
                (
                    "equal_lad",
                    "__equal_lad__",
                    "Equal-LAD pooled",
                    work,
                    True,
                )
            ]
            for stratum in ordered_strata:
                selected = work.loc[work[strata_col].astype(str).eq(stratum)].copy()
                levels.append(
                    (
                        "lad",
                        stratum,
                        name_by_stratum[stratum],
                        selected,
                        False,
                    )
                )
            for level, profile_ladcd, profile_ladnm, selected, equal_strata in levels:
                statistics = _profile_group_statistics(
                    selected,
                    value_col="_profile_raw",
                    group_col="_profile_member",
                    strata_col=strata_col,
                    equal_strata=equal_strata,
                )
                if scaled is None:
                    contrast = {
                        "estimate": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "bootstrap_draws": 0,
                        "bootstrap_successful_draws": 0,
                        "bootstrap_failed_draws": 0,
                        "model_status": "not_fit_zero_iqr_profile_variable",
                    }
                elif statistics["member_count"] <= 0 or statistics["comparator_count"] <= 0:
                    contrast = {
                        "estimate": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "bootstrap_draws": 0,
                        "bootstrap_successful_draws": 0,
                        "bootstrap_failed_draws": 0,
                        "model_status": "not_fit_missing_profile_group",
                    }
                else:
                    try:
                        contrast = cluster_bootstrap_contrast(
                            selected,
                            value_col="_profile_scaled",
                            group_col="_profile_member",
                            cluster_col=cluster_col,
                            strata_col=strata_col,
                            draws=int(draws),
                            seed=int(seed),
                        )
                    except ValueError as exc:
                        contrast = {
                            "estimate": np.nan,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                            "bootstrap_draws": int(draws),
                            "bootstrap_successful_draws": 0,
                            "bootstrap_failed_draws": int(draws),
                            "model_status": f"not_fit_descriptive_profile:{type(exc).__name__}",
                        }
                scale_median, scale_iqr = scale_metadata[variable]
                rows.append(
                    {
                        "model_id": f"{scope}_class_comparator_profile",
                        "model_family": "descriptive_class_comparator_profile",
                        "outcome": variable,
                        "term": block_by_variable[variable],
                        "coefficient": contrast["estimate"],
                        "std_error": np.nan,
                        "ci_low": contrast["ci_low"],
                        "ci_high": contrast["ci_high"],
                        "p_value": np.nan,
                        "model_role": "unadjusted_class_comparator_profile",
                        "model_status": contrast["model_status"],
                        "n_observations": len(selected),
                        "n_clusters": selected[cluster_col].nunique(),
                        "bootstrap_draws": contrast["bootstrap_draws"],
                        "bootstrap_successful_draws": contrast[
                            "bootstrap_successful_draws"
                        ],
                        "bootstrap_failed_draws": contrast[
                            "bootstrap_failed_draws"
                        ],
                        "profile_scope": str(scope),
                        "profile_level": level,
                        "profile_ladcd": profile_ladcd,
                        "profile_ladnm": profile_ladnm,
                        "profile_variable": variable,
                        "profile_block_id": block_by_variable[variable],
                        "profile_visibility_column": visibility_col,
                        "profile_member_column": member_col,
                        "standardisation": "global_median_iqr",
                        "standardisation_median": scale_median,
                        "standardisation_iqr": scale_iqr,
                        "standardised_mean_difference": contrast["estimate"],
                        **statistics,
                    }
                )
    result = pd.DataFrame(rows)
    sort_columns = [
        "profile_scope",
        "profile_variable",
        "profile_level",
        "profile_ladcd",
    ]
    return result.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)


def fit_pathway_associations(
    frame: pd.DataFrame,
    *,
    specs: Mapping[str, Mapping[str, object]],
    cluster: str,
    fixed_effect: str,
) -> pd.DataFrame:
    """Fit pre-registered structural-pathway associations without causal labels."""
    rows: list[pd.DataFrame] = []
    for model_id, spec in specs.items():
        outcome = str(spec["outcome"])
        predictors = tuple(str(value) for value in spec["predictors"])
        fitted = fit_clustered_linear_association(
            frame,
            outcome=outcome,
            predictors=predictors,
            cluster=cluster,
            fixed_effect=fixed_effect,
        )
        fitted.insert(0, "outcome", outcome)
        fitted.insert(0, "model_family", "pathway_association")
        fitted.insert(0, "model_id", str(model_id))
        rows.append(fitted)
    if not rows:
        raise ValueError("at least one pathway association is required")
    return pd.concat(rows, ignore_index=True)


def _binary_nonfit_row(status: str, outcome: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "term": [pd.NA],
            "coefficient": [np.nan],
            "std_error": [np.nan],
            "ci_low": [np.nan],
            "ci_high": [np.nan],
            "p_value": [np.nan],
            "model_role": ["secondary_binary_association_diagnostic"],
            "model_status": [status],
            "outcome": [outcome],
        }
    )


def fit_binary_association_diagnostic(
    frame: pd.DataFrame,
    *,
    outcome: str,
    predictors: tuple[str, ...],
    cluster: str,
    fixed_effect: str | None = None,
    minimum_class_count: int = 30,
) -> pd.DataFrame:
    """Fit a secondary clustered logit, failing explicitly on sparse/separated data."""
    if cluster not in frame:
        raise ValueError("cluster column is missing")
    values = pd.to_numeric(frame[outcome], errors="coerce")
    if values.isna().any() or not set(values.unique()).issubset({0, 1}):
        raise ValueError("binary diagnostic outcome must contain complete 0/1 values")
    counts = values.value_counts().to_dict()
    if min(counts.get(0, 0), counts.get(1, 0)) < int(minimum_class_count):
        return _binary_nonfit_row("not_fit_insufficient_class_cells", outcome)
    for predictor in predictors:
        numeric = pd.to_numeric(frame[predictor], errors="coerce")
        if numeric.isna().any() or (~np.isfinite(numeric)).any():
            raise ValueError("binary diagnostic predictors must be complete and finite")
        zero = numeric.loc[values.eq(0)]
        one = numeric.loc[values.eq(1)]
        if zero.max() <= one.min() or one.max() <= zero.min():
            return _binary_nonfit_row("not_fit_complete_separation", outcome)
    try:
        y, x = _model_frame(frame, outcome, predictors, fixed_effect)
        fit = sm.Logit(y, x).fit(
            disp=False,
            cov_type="cluster",
            cov_kwds={"groups": frame[cluster].astype(str)},
        )
    except (ValueError, np.linalg.LinAlgError):
        return _binary_nonfit_row("not_fit_separation_or_singular", outcome)
    intervals = fit.conf_int(alpha=0.05)
    return pd.DataFrame(
        {
            "term": fit.params.index.astype(str),
            "coefficient": fit.params.to_numpy(dtype=float),
            "std_error": fit.bse.to_numpy(dtype=float),
            "ci_low": intervals.iloc[:, 0].to_numpy(dtype=float),
            "ci_high": intervals.iloc[:, 1].to_numpy(dtype=float),
            "p_value": fit.pvalues.to_numpy(dtype=float),
            "model_role": "secondary_binary_association_diagnostic",
            "model_status": "fit_associative_binary_diagnostic",
            "outcome": outcome,
        }
    )


def _cv_r2(
    frame: pd.DataFrame,
    outcome: str,
    predictors: tuple[str, ...],
    folds: pd.Series,
) -> float:
    y = pd.to_numeric(frame[outcome], errors="coerce").to_numpy(dtype=float)
    x = frame.loc[:, list(predictors)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("cross-validation input must be finite")
    x = np.column_stack([np.ones(len(x)), x])
    residual_ss = 0.0
    reference_ss = 0.0
    for fold in sorted(folds.unique()):
        test = folds.to_numpy() == fold
        train = ~test
        coefficients, *_ = np.linalg.lstsq(x[train], y[train], rcond=None)
        prediction = x[test] @ coefficients
        residual_ss += float(np.square(y[test] - prediction).sum())
        reference_ss += float(np.square(y[test] - y[train].mean()).sum())
    if reference_ss <= 0:
        raise ValueError("cross-validation reference variance must be positive")
    return 1.0 - residual_ss / reference_ss


@dataclass(frozen=True)
class BlockContributionResult:
    contributions: pd.DataFrame
    order_details: pd.DataFrame
    control_cv_r2: float
    full_cv_r2: float
    full_minus_control_cv_r2: float
    fixed_effect_columns: tuple[str, ...]


def order_invariant_block_contributions(
    frame: pd.DataFrame,
    *,
    outcome: str,
    controls: tuple[str, ...],
    blocks: Mapping[str, tuple[str, ...]],
    group_col: str,
    strata_col: str,
    fixed_effect: str | None = None,
    n_folds: int,
    seed: int,
) -> BlockContributionResult:
    if len(blocks) != 4:
        raise ValueError("the locked contribution analysis requires four blocks")
    folds = deterministic_group_folds(
        frame, group_col, strata_col, n_folds, seed=seed
    )
    model_frame = frame.copy()
    fixed = build_fixed_effect_design_matrix(model_frame, fixed_effect)
    for column in fixed.columns:
        model_frame[column] = fixed[column]
    cv_controls = controls + tuple(fixed.columns.astype(str))
    control_r2 = _cv_r2(model_frame, outcome, cv_controls, folds)
    all_predictors = cv_controls + tuple(
        column for block in blocks.values() for column in block
    )
    full_r2 = _cv_r2(model_frame, outcome, all_predictors, folds)
    details: list[dict[str, object]] = []
    for order_index, ordering in enumerate(permutations(tuple(blocks)), start=1):
        selected = list(cv_controls)
        previous = control_r2
        for step, block_id in enumerate(ordering, start=1):
            selected.extend(blocks[block_id])
            current = _cv_r2(model_frame, outcome, tuple(selected), folds)
            details.append(
                {
                    "ordering_id": order_index,
                    "ordering": "|".join(ordering),
                    "step": step,
                    "block_id": block_id,
                    "cv_r2_before": previous,
                    "cv_r2_after": current,
                    "cv_r2_increment": current - previous,
                }
            )
            previous = current
        if not np.isclose(previous, full_r2, rtol=0.0, atol=1e-12):
            raise ValueError("block ordering does not terminate at the full model")
    order_details = pd.DataFrame(details)
    contributions = (
        order_details.groupby("block_id", sort=True, as_index=False)["cv_r2_increment"]
        .mean()
        .rename(columns={"cv_r2_increment": "mean_cv_r2_increment"})
    )
    full_minus = full_r2 - control_r2
    if not np.isclose(
        contributions["mean_cv_r2_increment"].sum(),
        full_minus,
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("averaged block contributions do not telescope")
    return BlockContributionResult(
        contributions=contributions,
        order_details=order_details,
        control_cv_r2=control_r2,
        full_cv_r2=full_r2,
        full_minus_control_cv_r2=full_minus,
        fixed_effect_columns=tuple(fixed.columns.astype(str)),
    )
