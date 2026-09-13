"""Independent reconstruction of the WP4 analytical contract.

This module intentionally owns its income, probability, inverse-CDF,
eligibility, and aggregation implementations.  It may share immutable
constants with production, but it must never import production calculation
functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
from typing import Iterable, Iterator, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import betaln

from .config import (
    BURDEN_THRESHOLD,
    BURDEN_REFERENCE_TOLERANCE,
    CORE_METRIC_COLUMNS,
    CORE_SCENARIO_IDS,
    FORBIDDEN_PUBLIC_COLUMN_TOKENS,
    HIDDEN_EXPOSURE_STATUS,
    INCOME_ANCHORS,
    METRIC_INTERPRETATION,
    MIXTURE_SCENARIO_IDS,
    PAYMENT_METHODS,
    PRICE_GEOGRAPHIES,
    PROPERTY_OUTPUT_COLUMNS,
    RISK_METRIC_COST_BASIS,
    SAMPLE_FLAGS,
    STRUCTURAL_COST_BASIS,
    STRUCTURAL_REFERENCE_TOLERANCE,
    WP1_LSOA_COLUMNS,
    WP1_PROPERTY_COLUMNS,
    WP3_BASELINE_COLUMNS,
    WP3_FACT_COLUMNS,
)


@dataclass(frozen=True)
class IndependentCheck:
    check_id: str
    status: str
    actual: object
    expected: object
    message: str
    tolerance: object = ""


def _check(
    check_id: str,
    condition: bool,
    actual: object,
    expected: object,
    message: str,
    tolerance: object = "",
) -> IndependentCheck:
    return IndependentCheck(
        check_id=check_id,
        status="PASS" if bool(condition) else "FAIL",
        actual=actual,
        expected=expected,
        message=message,
        tolerance=tolerance,
    )


def independent_checks_frame(checks: Iterable[IndependentCheck]) -> pd.DataFrame:
    return pd.DataFrame(
        [check.__dict__ for check in checks],
        columns=("check_id", "status", "actual", "expected", "message", "tolerance"),
    )


def independent_summary(checks: Iterable[IndependentCheck]) -> pd.DataFrame:
    frame = independent_checks_frame(checks)
    return pd.DataFrame(
        {
            "status": ("PASS", "WARN", "FAIL"),
            "count": tuple(
                int(frame["status"].eq(status).sum())
                for status in ("PASS", "WARN", "FAIL")
            ),
        }
    )


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trusted_file(root: Path, path: Path) -> Path:
    candidate = Path(path)
    if not candidate.is_file() or candidate.is_symlink():
        raise ValueError(f"not a trusted regular file: {path}")
    resolved = candidate.resolve(strict=True)
    resolved.relative_to(root)
    return resolved


def _input_paths(inputs) -> dict[str, Path]:
    income = Path(inputs.income_run_dir)
    cost = Path(inputs.required_cost_run_dir)
    return {
        "wp1_run_manifest": income / "manifest" / "run_manifest.json",
        "wp1_property_bridge": income
        / "analytical"
        / "property_income_context_bridge.parquet",
        "wp1_lsoa_context": income / "analytical" / "lsoa_income_context.parquet",
        "wp3_run_manifest": cost / "qa" / "run_manifest.json",
        "wp3_baseline": cost
        / "analytical"
        / "property_required_cost_baseline.parquet",
        "wp3_service_weights": cost
        / "analytical"
        / "property_service_fuel_weights.parquet",
        "wp3_core_facts": cost
        / "analytical"
        / "property_core_scenario_costs.parquet",
        "wp3_oil_facts": cost
        / "analytical"
        / "property_oil_scenario_costs.parquet",
        "wp3_partial_facts": cost
        / "analytical"
        / "property_partial_supported_service_costs.parquet",
        "metric_registry": Path(inputs.metric_registry),
        "scenario_mixture_registry": Path(inputs.scenario_mixture_registry),
        "income_anchor_registry": Path(inputs.income_anchor_registry),
        "eligibility_reason_registry": Path(inputs.eligibility_reason_registry),
    }


def _source_hash_contract(run_dir: Path, inputs) -> tuple[bool, str]:
    root = Path(inputs.trusted_repo_root).resolve(strict=True)
    paths = _input_paths(inputs)
    manifest = pd.read_csv(run_dir / "qa" / "source_manifest.csv", dtype="string")
    manifest = manifest.set_index("source_id", drop=False)
    if set(manifest.index) != set(paths):
        return False, "source-manifest IDs differ from the independent allowlist"
    for source_id, untrusted in paths.items():
        path = _trusted_file(root, untrusted)
        observed = _sha256_file(path)
        row = manifest.loc[source_id]
        if str(row["relative_path"]) != path.relative_to(root).as_posix():
            return False, f"source path differs for {source_id}"
        if str(row["sha256"]) != observed or int(row["byte_size"]) != path.stat().st_size:
            return False, f"source byte receipt differs for {source_id}"
        if source_id in inputs.expected_hashes:
            if observed != str(inputs.expected_hashes[source_id]):
                return False, f"pinned source hash differs for {source_id}"
    return True, f"{len(paths)} independently hashed sources"


def _dagum_cdf(value, a, b, p):
    value_array, a_array, b_array, p_array = np.broadcast_arrays(
        np.asarray(value, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        np.asarray(p, dtype=float),
    )
    result = np.zeros(value_array.shape, dtype=float)
    positive = value_array > 0.0
    if np.any(positive):
        log_ratio = np.log(value_array[positive] / b_array[positive])
        result[positive] = np.exp(
            -p_array[positive]
            * np.logaddexp(0.0, -a_array[positive] * log_ratio)
        )
    return np.clip(result, 0.0, 1.0)


def _dagum_quantile(probability, a, b, p):
    probability_array, a_array, b_array, p_array = np.broadcast_arrays(
        np.asarray(probability, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        np.asarray(p, dtype=float),
    )
    return b_array * np.exp(
        -np.log(np.expm1(-np.log(probability_array) / p_array)) / a_array
    )


def _component_arrays(context: pd.DataFrame) -> tuple[np.ndarray, ...]:
    weights = np.column_stack(
        [
            pd.to_numeric(
                context[f"income_component_{slot}_weight"], errors="coerce"
            ).to_numpy(float)
            for slot in (1, 2)
        ]
    )
    a = np.column_stack(
        [
            pd.to_numeric(
                context[f"income_component_{slot}_a"], errors="coerce"
            ).to_numpy(float)
            for slot in (1, 2)
        ]
    )
    b = np.column_stack(
        [
            pd.to_numeric(
                context[f"income_component_{slot}_b_gbp"], errors="coerce"
            ).to_numpy(float)
            for slot in (1, 2)
        ]
    )
    p = np.column_stack(
        [
            pd.to_numeric(
                context[f"income_component_{slot}_p"], errors="coerce"
            ).to_numpy(float)
            for slot in (1, 2)
        ]
    )
    if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("independent mixture weights are invalid")
    if np.any(np.abs(weights.sum(axis=1) - 1.0) > 1.0e-12):
        raise ValueError("independent mixture weights do not sum to one")
    active = weights > 0.0
    if np.any(active & (~np.isfinite(a) | (a <= 2.0))):
        raise ValueError("independent active Dagum a must exceed two")
    if np.any(active & (~np.isfinite(b) | (b <= 0.0))):
        raise ValueError("independent active Dagum b must be positive")
    if np.any(active & (~np.isfinite(p) | (p <= 0.0))):
        raise ValueError("independent active Dagum p must be positive")
    return weights, a, b, p


def _income_cdf(value, context: pd.DataFrame) -> np.ndarray:
    weights, a, b, p = _component_arrays(context)
    active = weights > 0.0
    safe_a = np.where(active, a, 3.0)
    safe_b = np.where(active, b, 1.0)
    safe_p = np.where(active, p, 1.0)
    x = np.asarray(value, dtype=float)
    if x.ndim == 0:
        x = np.full(len(context), float(x), dtype=float)
    if x.shape[0] != len(context):
        raise ValueError("independent income CDF values are not row-aligned")
    parameter_expand = (slice(None),) + (None,) * (x.ndim - 1) + (slice(None),)
    component = _dagum_cdf(
        x[..., None],
        safe_a[parameter_expand],
        safe_b[parameter_expand],
        safe_p[parameter_expand],
    )
    result = np.sum(weights[parameter_expand] * component, axis=-1)
    return np.clip(result, 0.0, 1.0)


def _income_quantile(probability: float, context: pd.DataFrame) -> np.ndarray:
    probability = float(probability)
    if not np.isfinite(probability) or not 0.0 < probability < 1.0:
        raise ValueError("independent income quantile must lie inside (0,1)")
    weights, a, b, p = _component_arrays(context)
    active = weights > 0.0
    safe_a = np.where(active, a, 3.0)
    safe_b = np.where(active, b, 1.0)
    safe_p = np.where(active, p, 1.0)
    component = _dagum_quantile(probability, safe_a, safe_b, safe_p)
    result = np.sum(np.where(active, weights * component, 0.0), axis=1)
    multiple = active.sum(axis=1) > 1
    if not np.any(multiple):
        return result
    positions = np.flatnonzero(multiple)
    local = context.iloc[positions].reset_index(drop=True)
    lower = np.zeros(len(positions), dtype=float)
    upper = np.max(np.where(active[multiple], component[multiple], 0.0), axis=1)
    for _ in range(160):
        midpoint = lower + (upper - lower) / 2.0
        high = _income_cdf(midpoint, local) >= probability
        upper[high] = midpoint[high]
        lower[~high] = midpoint[~high]
    result[positions] = upper
    return result


def _burden_cdf(
    points: np.ndarray, costs: np.ndarray, context: pd.DataFrame
) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    positive = points > 0.0
    contribution = np.zeros_like(costs, dtype=float)
    contribution[(~positive)[:, None] & (costs == 0.0)] = 1.0
    if np.any(positive):
        safe = np.where(positive, points, 1.0)[:, None]
        income_cdf = _income_cdf(costs / safe, context)
        contribution = np.where(positive[:, None], 1.0 - income_cdf, contribution)
        contribution = np.where(
            positive[:, None] & (costs == 0.0), 1.0, contribution
        )
    return np.clip(contribution.mean(axis=1), 0.0, 1.0)


def _gap_cdf(
    points: np.ndarray, costs: np.ndarray, context: pd.DataFrame
) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    contribution = np.zeros_like(costs, dtype=float)
    nonnegative = points >= 0.0
    reached = nonnegative[:, None] & (points[:, None] >= costs)
    contribution[reached] = 1.0
    active = nonnegative[:, None] & ~reached
    if np.any(active):
        threshold_income = np.maximum(
            (costs - points[:, None]) / BURDEN_THRESHOLD, 0.0
        )
        income_cdf = _income_cdf(threshold_income, context)
        contribution[active] = (1.0 - income_cdf)[active]
    return np.clip(contribution.mean(axis=1), 0.0, 1.0)


def _signed_cdf(
    points: np.ndarray, deltas: np.ndarray, context: pd.DataFrame
) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    contribution = np.zeros_like(deltas, dtype=float)
    positive = points > 0.0
    zero = points == 0.0
    negative = points < 0.0
    contribution[positive[:, None] & (deltas <= 0.0)] = 1.0
    positive_delta = positive[:, None] & (deltas > 0.0)
    if np.any(positive_delta):
        safe = np.where(positive, points, 1.0)[:, None]
        income_cdf = _income_cdf(np.maximum(deltas, 0.0) / safe, context)
        contribution[positive_delta] = (1.0 - income_cdf)[positive_delta]
    contribution[zero[:, None] & (deltas <= 0.0)] = 1.0
    negative_delta = negative[:, None] & (deltas < 0.0)
    if np.any(negative_delta):
        safe = np.where(negative, points, -1.0)[:, None]
        threshold = np.where(deltas < 0.0, deltas, 0.0) / safe
        income_cdf = _income_cdf(threshold, context)
        contribution[negative_delta] = income_cdf[negative_delta]
    return np.clip(contribution.mean(axis=1), 0.0, 1.0)


def _bisect(
    cdf,
    q: float,
    lower: np.ndarray,
    upper: np.ndarray,
    active: np.ndarray,
) -> np.ndarray:
    lower = np.asarray(lower, dtype=float).copy()
    upper = np.asarray(upper, dtype=float).copy()
    for _ in range(100):
        midpoint = lower + (upper - lower) / 2.0
        high = cdf(midpoint) >= q
        upper[active & high] = midpoint[active & high]
        lower[active & ~high] = midpoint[active & ~high]
    return upper


def _burden_quantile(
    costs: np.ndarray, context: pd.DataFrame, q: float
) -> np.ndarray:
    zero = _burden_cdf(np.zeros(len(costs)), costs, context) >= q
    upper = costs.max(axis=1) / _income_quantile(1.0 - q, context)
    active = ~zero
    result = np.zeros(len(costs), dtype=float)
    if np.any(active):
        upper = np.maximum(upper, np.finfo(float).tiny)
        cdf = lambda value: _burden_cdf(value, costs, context)
        for _ in range(201):
            missing = active & (cdf(upper) < q)
            if not np.any(missing):
                break
            upper[missing] *= 2.0
        else:
            raise ValueError("independent burden quantile failed to bracket")
        result[active] = _bisect(
            cdf,
            q,
            np.zeros(len(costs)),
            upper,
            active,
        )[active]
    return result


def _gap_quantile(
    costs: np.ndarray, context: pd.DataFrame, q: float
) -> np.ndarray:
    zero = _gap_cdf(np.zeros(len(costs)), costs, context) >= q
    active = ~zero
    result = np.zeros(len(costs), dtype=float)
    if np.any(active):
        result[active] = _bisect(
            lambda value: _gap_cdf(value, costs, context),
            q,
            np.zeros(len(costs)),
            costs.max(axis=1),
            active,
        )[active]
    return result


def _signed_quantile(
    deltas: np.ndarray, context: pd.DataFrame, q: float
) -> np.ndarray:
    negative_mass = (deltas < 0).mean(axis=1)
    nonpositive_mass = (deltas <= 0).mean(axis=1)
    zero = (negative_mass <= q) & (q <= nonpositive_mass)
    negative = q < negative_mass
    positive = q > nonpositive_mass
    maximum = np.abs(deltas).max(axis=1)
    scale = maximum / _income_quantile(0.50, context)
    lower = np.where(negative, -scale, 0.0)
    upper = np.where(positive, scale, 0.0)
    result = np.zeros(len(deltas), dtype=float)
    active = negative | positive
    if np.any(active):
        cdf = lambda value: _signed_cdf(value, deltas, context)
        for _ in range(201):
            missing_lower = negative & (cdf(lower) >= q)
            missing_upper = positive & (cdf(upper) < q)
            if not np.any(missing_lower) and not np.any(missing_upper):
                break
            lower[missing_lower] *= 2.0
            upper[missing_upper] *= 2.0
        else:
            raise ValueError("independent signed quantile failed to bracket")
        result[active] = _bisect(cdf, q, lower, upper, active)[active]
    result[zero] = 0.0
    return result


def _core_metrics(
    costs: np.ndarray, baseline: np.ndarray, context: pd.DataFrame
) -> pd.DataFrame:
    probability = _income_cdf(costs / BURDEN_THRESHOLD, context)
    probability[costs == 0] = 0.0
    baseline_probability = _income_cdf(baseline / BURDEN_THRESHOLD, context)
    baseline_probability[baseline == 0] = 0.0
    return pd.DataFrame(
        {
            "FPaR_P90": _burden_quantile(costs, context, 0.90),
            "FPaR_P95": _burden_quantile(costs, context, 0.95),
            "threshold_crossing_risk_gt_10": probability.mean(axis=1),
            "new_threshold_crossing_prob_gt_10": np.maximum(
                probability - baseline_probability[:, None], 0.0
            ).mean(axis=1),
            "AGaR_P90": _gap_quantile(costs, context, 0.90),
            "AGaR_P95": _gap_quantile(costs, context, 0.95),
            "BurdenUpliftAtRisk_P90": _signed_quantile(
                costs - baseline[:, None], context, 0.90
            ),
        }
    )


def _source_income_runtime(income: pd.DataFrame, anchor: str) -> pd.DataFrame:
    prefix = f"income_dist_{anchor}_"
    source_columns = [column for column in income.columns if column.startswith(prefix)]
    selected = income.loc[:, ["lsoa21cd", *source_columns]].copy()
    rename: dict[str, str] = {}
    for column in source_columns:
        suffix = column[len(prefix) :]
        target = "income_mean" if suffix == "mean_income" else f"income_{suffix}"
        rename[column] = target
    runtime = selected.rename(columns=rename)
    family = runtime["income_distribution_family"].astype(str)
    representation = runtime["income_distribution_representation"].astype(str)
    component_count = pd.to_numeric(
        runtime["income_component_count"], errors="coerce"
    ).to_numpy(float)
    if set(family) != {"dagum"}:
        raise ValueError("independent income family differs from Dagum")
    if not set(representation) <= {
        "single_finite_variance_dagum",
        "finite_variance_dagum_mixture",
    }:
        raise ValueError("independent income representation is invalid")
    weights, a, b, p = _component_arrays(runtime)
    observed_count = (weights > 0.0).sum(axis=1)
    represented_count = np.where(
        representation.eq("single_finite_variance_dagum"), 1, 2
    )
    if (
        np.any(~np.isfinite(component_count))
        or not np.array_equal(component_count.astype(int), observed_count)
        or not np.array_equal(component_count.astype(int), represented_count)
    ):
        raise ValueError("independent income component count is inconsistent")
    active = weights > 0.0
    safe_a = np.where(active, a, 3.0)
    safe_b = np.where(active, b, 1.0)
    safe_p = np.where(active, p, 1.0)
    component_mean = safe_b * np.exp(
        betaln(safe_p + 1.0 / safe_a, 1.0 - 1.0 / safe_a)
        - betaln(safe_p, 1.0)
    )
    reconstructed_mean = np.sum(
        np.where(active, weights * component_mean, 0.0), axis=1
    )
    observed_mean = pd.to_numeric(runtime["income_mean"], errors="coerce").to_numpy(float)
    if (
        np.any(~np.isfinite(observed_mean))
        or np.any(observed_mean <= 0.0)
        or not np.allclose(reconstructed_mean, observed_mean, rtol=1e-9, atol=1e-7)
    ):
        raise ValueError("independent Dagum moments do not reproduce stored means")
    observed_quantiles = []
    for percentile in (10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90):
        observed = pd.to_numeric(
            runtime[f"income_q{percentile}"], errors="coerce"
        ).to_numpy(float)
        expected = _income_quantile(percentile / 100.0, runtime)
        if (
            np.any(~np.isfinite(observed))
            or np.any(observed <= 0.0)
            or not np.allclose(observed, expected, rtol=1e-9, atol=1e-7)
        ):
            raise ValueError(
                f"independent Dagum quantile differs at q{percentile}"
            )
        observed_quantiles.append(observed)
    if np.any(np.diff(np.vstack(observed_quantiles), axis=0) <= 0.0):
        raise ValueError("independent income quantiles are not strictly ordered")
    runtime["income_anchor"] = anchor
    return runtime


def _contexts(baseline: pd.DataFrame, income: pd.DataFrame) -> dict[str, pd.DataFrame]:
    contexts: dict[str, pd.DataFrame] = {}
    for anchor in INCOME_ANCHORS:
        selected = _source_income_runtime(income, anchor)
        context = baseline.merge(
            selected, on="lsoa21cd", how="left", validate="many_to_one"
        )
        context["risk_metric_cost_basis"] = RISK_METRIC_COST_BASIS
        context["metric_interpretation"] = METRIC_INTERPRETATION
        context["downstream_hidden_exposure_status"] = HIDDEN_EXPOSURE_STATUS
        contexts[anchor] = context.sort_values(
            "property_id", kind="mergesort"
        ).set_index("property_id", drop=False)
    return contexts


def _eligibility_expected(
    baseline: pd.DataFrame, income: pd.DataFrame, partial_ids: set[str]
) -> pd.DataFrame:
    _source_income_runtime(income, "msoa_mean")
    all_lsoa = set(income["lsoa21cd"].astype(str))
    valid_lsoa = set(all_lsoa)
    property_id = baseline["property_id"].astype(str)
    income_present = baseline["lsoa21cd"].astype(str).isin(all_lsoa)
    income_valid = baseline["lsoa21cd"].astype(str).isin(valid_lsoa)
    baseline_ok = baseline["baseline_eligible"].fillna(False).astype(bool)
    baseline_income = baseline_ok & income_valid
    core = baseline_income & baseline["core_scenario_eligible"].fillna(False)
    oil = baseline_income & baseline["oil_scenario_eligible"].fillna(False)
    partial_available = property_id.isin(partial_ids)
    partial_flag = baseline["partial_exposure_only"].fillna(False)
    partial = baseline_income & partial_flag & partial_available
    unsupported = baseline_income & partial_flag & ~partial_available
    status = np.select(
        [core, oil, partial, unsupported],
        [
            "core_risk_estimable",
            "oil_risk_estimable",
            "partial_diagnostic_available_not_in_risk",
            "unsupported_or_unpriced_not_estimable",
        ],
        default="baseline_or_income_ineligible",
    )
    reason = np.select(
        [
            core,
            oil,
            partial,
            unsupported,
            ~baseline_ok,
            ~income_present,
            income_present & ~income_valid,
        ],
        [
            "core_complete",
            "oil_complete",
            "partial_fact_present",
            "unsupported_or_unpriced",
            "baseline_ineligible",
            "income_missing",
            "income_invalid",
        ],
        default="baseline_ineligible",
    )
    return pd.DataFrame(
        {
            "property_id": property_id,
            "partial_fact_available": partial_available,
            "baseline_income_eligible": baseline_income,
            "risk_estimability_status": status,
            "risk_estimability_reason_codes": reason,
            "downstream_hidden_exposure_status": HIDDEN_EXPOSURE_STATUS,
        }
    ).sort_values("property_id", kind="mergesort").reset_index(drop=True)


def _baseline_expected(context: pd.DataFrame) -> pd.DataFrame:
    cost = context["structural_required_cost_index_s0"].to_numpy(float)
    probability = _income_cdf(cost / BURDEN_THRESHOLD, context)
    probability[cost == 0] = 0.0
    return pd.DataFrame(
        {
            "property_id": context["property_id"].astype(str).to_numpy(),
            "income_anchor": context["income_anchor"].to_numpy(),
            "baseline_burden_at_mean_income": cost
            / context["income_mean"].to_numpy(float),
            "baseline_burden_P50": cost / context["income_q50"].to_numpy(float),
            "baseline_burden_P90": cost / context["income_q10"].to_numpy(float),
            "baseline_threshold_prob_gt_10": probability,
        }
    )


def _iter_complete_groups(
    path: Path,
    *,
    rows_per_property: int,
    columns: list[str] | None = None,
    logical_properties: int = 10_000,
) -> Iterator[pd.DataFrame]:
    parquet = pq.ParquetFile(path)
    carry = pd.DataFrame()
    last_emitted: str | None = None
    batch_rows = max(rows_per_property, rows_per_property * logical_properties)
    for record in parquet.iter_batches(
        batch_size=batch_rows, columns=columns, use_threads=False
    ):
        frame = record.to_pandas()
        if not carry.empty:
            frame = pd.concat([carry, frame], ignore_index=True)
            carry = pd.DataFrame()
        if frame.empty:
            continue
        ids = frame["property_id"].astype(str)
        if not ids.is_monotonic_increasing:
            raise ValueError(f"property facts are not ordered: {path.name}")
        last_id = str(ids.iloc[-1])
        complete = frame.loc[ids.ne(last_id)].copy()
        carry = frame.loc[ids.eq(last_id)].copy()
        if not complete.empty:
            if last_emitted is not None and str(complete["property_id"].iloc[0]) <= last_emitted:
                raise ValueError(f"property facts repeat across batches: {path.name}")
            counts = complete.groupby("property_id", sort=False).size()
            if not counts.eq(rows_per_property).all():
                raise ValueError(f"incomplete property group: {path.name}")
            yield complete.reset_index(drop=True)
            last_emitted = str(complete["property_id"].iloc[-1])
    if not carry.empty:
        counts = carry.groupby("property_id", sort=False).size()
        if not counts.eq(rows_per_property).all():
            raise ValueError(f"incomplete terminal property group: {path.name}")
        if last_emitted is not None and str(carry["property_id"].iloc[0]) <= last_emitted:
            raise ValueError(f"terminal property group repeats: {path.name}")
        yield carry.reset_index(drop=True)


def _take_output(iterator: Iterator[pd.DataFrame], ids: list[str], name: str) -> pd.DataFrame:
    try:
        frame = next(iterator)
    except StopIteration as exc:
        raise ValueError(f"{name} ended before its matching fact batch") from exc
    observed_ids = frame["property_id"].astype(str).drop_duplicates().tolist()
    if observed_ids != ids:
        raise ValueError(f"{name} property batch differs from upstream facts")
    return frame


def _assert_iterator_exhausted(iterator: Iterator[pd.DataFrame], name: str) -> None:
    try:
        next(iterator)
    except StopIteration:
        return
    raise ValueError(f"{name} contains rows beyond upstream facts")


def _frames_close(
    expected: pd.DataFrame,
    observed: pd.DataFrame,
    *,
    keys: list[str],
    numeric: list[str],
    strings: list[str] | None = None,
    atol: float = 1e-7,
    column_atols: Mapping[str, float] | None = None,
) -> tuple[bool, float]:
    strings = strings or []
    column_atols = dict(column_atols or {})
    unknown_tolerances = sorted(set(column_atols) - set(numeric))
    if unknown_tolerances:
        raise ValueError(
            f"column tolerances reference non-numeric fields: {unknown_tolerances}"
        )
    columns = [*keys, *strings, *numeric]
    left = expected.loc[:, columns].sort_values(keys, kind="mergesort").reset_index(drop=True)
    right = observed.loc[:, columns].sort_values(keys, kind="mergesort").reset_index(drop=True)
    if len(left) != len(right):
        return False, float("inf")
    for column in [*keys, *strings]:
        if not left[column].astype("string").fillna("<NA>").equals(
            right[column].astype("string").fillna("<NA>")
        ):
            return False, float("inf")
    if not numeric:
        return True, 0.0
    a = left.loc[:, numeric].to_numpy(float)
    b = right.loc[:, numeric].to_numpy(float)
    both_nan = np.isnan(a) & np.isnan(b)
    finite = np.isfinite(a) & np.isfinite(b)
    valid = both_nan | finite
    if not valid.all():
        return False, float("inf")
    difference = np.zeros_like(a)
    difference[finite] = np.abs(a[finite] - b[finite])
    scale = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
    absolute = np.asarray(
        [column_atols.get(column, atol) for column in numeric], dtype=float
    )[None, :]
    relative = np.asarray(
        [0.0 if column in column_atols else 1e-8 for column in numeric], dtype=float
    )[None, :]
    okay = both_nan | (finite & (difference <= absolute + relative * scale))
    return bool(okay.all()), float(difference.max(initial=0.0))


def _locked_metric_atols(columns: Iterable[str]) -> dict[str, float]:
    tolerances: dict[str, float] = {}
    for column in columns:
        normalised = str(column).casefold()
        if "fpar" in normalised or (
            "burden" in normalised and "upliftatrisk" not in normalised
        ):
            tolerances[str(column)] = BURDEN_REFERENCE_TOLERANCE
        elif "agar" in normalised or "upliftatrisk" in normalised:
            tolerances[str(column)] = STRUCTURAL_REFERENCE_TOLERANCE
    return tolerances


_MIXED_FORMULA_TOLERANCE = (
    "FPaR/burden <= 1e-9 absolute; AGaR/uplift <= 1e-6 absolute; "
    "other formulas <= 1e-7 + 1e-8 relative"
)
_REFERENCE_CASE_TOLERANCE = (
    "FPaR/burden <= 1e-9 absolute; AGaR/uplift <= 1e-6 absolute"
)


def _local_path(
    facts: pd.DataFrame,
    context: pd.DataFrame,
    *,
    geography: str,
    payment: str,
) -> pd.DataFrame:
    ids = sorted(facts["property_id"].astype(str).unique())
    selected = facts.loc[
        facts["price_geography"].eq(geography)
        & facts["payment_method"].eq(payment)
        & facts["scenario_id"].isin(MIXTURE_SCENARIO_IDS)
    ]
    pivot = selected.pivot(
        index="property_id",
        columns="scenario_id",
        values="scenario_structural_required_cost_index",
    ).reindex(index=ids, columns=MIXTURE_SCENARIO_IDS)
    local_context = context.loc[ids].reset_index(drop=True)
    metrics = _core_metrics(
        pivot.to_numpy(float),
        local_context["structural_required_cost_index_s0"].to_numpy(float),
        local_context,
    )
    output = local_context.loc[
        :,
        [
            "property_id",
            "ladcd",
            "lsoa21cd",
            "inferred_method_class",
            "sap_version_transition_uncertain",
            "sap_zero_cost_flag",
            "income_anchor",
        ],
    ].reset_index(drop=True)
    output["price_geography"] = geography
    output["payment_method"] = payment
    for column in CORE_METRIC_COLUMNS:
        output[column] = metrics[column].to_numpy(float)
    return output


def _local_scenario(facts: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    selected = facts.loc[
        facts["price_geography"].eq("actual_region")
        & facts["payment_method"].eq("Direct Debit")
    ].copy()
    order = {value: index for index, value in enumerate(CORE_SCENARIO_IDS)}
    selected["__order"] = selected["scenario_id"].map(order)
    selected = selected.sort_values(["property_id", "__order"], kind="mergesort")
    income_fields = [
        "income_mean",
        "income_q10",
        "income_q50",
        *(
            f"income_component_{slot}_{field}"
            for slot in (1, 2)
            for field in ("weight", "a", "b_gbp", "p")
        ),
    ]
    selected = selected.join(
        context.loc[:, income_fields],
        on="property_id",
        validate="many_to_one",
    )
    cost = selected["scenario_structural_required_cost_index"].to_numpy(float)
    baseline = selected["structural_required_cost_index_s0"].to_numpy(float)
    mean = selected["income_mean"].to_numpy(float)
    probability = _income_cdf(cost / BURDEN_THRESHOLD, selected)
    baseline_probability = _income_cdf(baseline / BURDEN_THRESHOLD, selected)
    probability[cost == 0] = 0.0
    baseline_probability[baseline == 0] = 0.0
    selected["scenario_burden_at_mean_income"] = cost / mean
    selected["scenario_burden_P50"] = cost / selected["income_q50"].to_numpy(float)
    selected["scenario_burden_P90"] = cost / selected["income_q10"].to_numpy(float)
    selected["scenario_threshold_prob_gt_10"] = probability
    selected["scenario_new_threshold_crossing_prob_gt_10"] = np.maximum(
        probability - baseline_probability, 0.0
    )
    selected["scenario_AGaR_P90"] = np.maximum(
        0.0, cost - BURDEN_THRESHOLD * selected["income_q10"].to_numpy(float)
    )
    mapping = {
        "unit_electricity_burden_contribution": "delta_unit_electricity",
        "unit_gas_burden_contribution": "delta_unit_gas",
        "unit_oil_burden_contribution": "delta_unit_oil",
        "standing_electricity_burden_contribution": "delta_standing_electricity",
        "standing_gas_burden_contribution": "delta_standing_gas",
        "standing_total_burden_contribution": "delta_standing_total",
        "zero_floor_burden_contribution": "zero_floor_adjustment",
        "total_uplift_burden_contribution": "scenario_absolute_change",
    }
    for output, source in mapping.items():
        selected[output] = selected[source].to_numpy(float) / mean
    return selected


def _local_core_products(
    facts: pd.DataFrame, contexts: Mapping[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    count = facts.groupby("property_id", sort=False).size()
    keys = ["property_id", "price_geography", "payment_method", "scenario_id"]
    if not count.eq(48).all() or facts.duplicated(keys).any():
        raise ValueError("independent core fact-combination reconstruction failed")
    core = pd.concat(
        [
            _local_path(
                facts,
                contexts["msoa_mean"],
                geography=geography,
                payment="Direct Debit",
            )
            for geography in PRICE_GEOGRAPHIES
        ],
        ignore_index=True,
    )
    income = pd.concat(
        [
            _local_path(
                facts,
                contexts[anchor],
                geography="actual_region",
                payment="Direct Debit",
            )
            for anchor in ("msoa_upper", "msoa_lower")
        ],
        ignore_index=True,
    )
    payment = pd.concat(
        [
            _local_path(
                facts,
                contexts["msoa_mean"],
                geography="actual_region",
                payment=method,
            )
            for method in ("Standard Credit", "Prepayment")
        ],
        ignore_index=True,
    )
    scenario = _local_scenario(facts, contexts["msoa_mean"])
    actual = core.loc[core["price_geography"].eq("actual_region")].set_index("property_id")
    common = core.loc[
        core["price_geography"].eq("six_lad_common_reference")
    ].set_index("property_id")
    comparison = pd.DataFrame(
        {
            "property_id": actual.index,
            "actual_minus_common_FPaR_P90": actual["FPaR_P90"] - common["FPaR_P90"],
            "actual_minus_common_BurdenUpliftAtRisk_P90": actual[
                "BurdenUpliftAtRisk_P90"
            ]
            - common["BurdenUpliftAtRisk_P90"],
            "actual_minus_common_AGaR_P90": actual["AGaR_P90"] - common["AGaR_P90"],
            "actual_minus_common_threshold_crossing_risk_gt_10": actual[
                "threshold_crossing_risk_gt_10"
            ]
            - common["threshold_crossing_risk_gt_10"],
            "actual_minus_common_new_threshold_crossing_prob_gt_10": actual[
                "new_threshold_crossing_prob_gt_10"
            ]
            - common["new_threshold_crossing_prob_gt_10"],
        }
    ).reset_index(drop=True)
    return {
        "core": core,
        "income": income,
        "payment": payment,
        "scenario": scenario,
        "comparison": comparison,
    }


def _local_oil(oil_facts: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    pivot = oil_facts.pivot(
        index="property_id",
        columns="scenario_id",
        values="scenario_structural_required_cost_index",
    ).reindex(columns=["S0-oil", "S5"])
    ids = pivot.index.astype(str).tolist()
    local = context.loc[ids].reset_index(drop=True)
    baseline = pivot["S0-oil"].to_numpy(float)
    stress = pivot["S5"].to_numpy(float)
    mean = local["income_mean"].to_numpy(float)
    q10 = local["income_q10"].to_numpy(float)
    q50 = local["income_q50"].to_numpy(float)
    baseline_prob = _income_cdf(baseline / BURDEN_THRESHOLD, local)
    stress_prob = _income_cdf(stress / BURDEN_THRESHOLD, local)
    baseline_prob[baseline == 0] = 0.0
    stress_prob[stress == 0] = 0.0
    delta = stress - baseline
    uplift = _signed_quantile(delta[:, None], local, 0.90)
    return pd.DataFrame(
        {
            "property_id": ids,
            "oil_baseline_burden_at_mean_income": baseline / mean,
            "oil_baseline_burden_P50": baseline / q50,
            "oil_baseline_burden_P90": baseline / q10,
            "oil_baseline_threshold_prob_gt_10": baseline_prob,
            "oil_S5_burden_at_mean_income": stress / mean,
            "oil_S5_burden_P50": stress / q50,
            "oil_S5_burden_P90": stress / q10,
            "oil_S5_threshold_prob_gt_10": stress_prob,
            "oil_S5_new_threshold_crossing_prob_gt_10": np.maximum(
                stress_prob - baseline_prob, 0.0
            ),
            "oil_S5_AGaR_P90": np.maximum(0.0, stress - BURDEN_THRESHOLD * q10),
            "oil_S5_BurdenUpliftAtRisk_P90": uplift,
        }
    )


def _status_counts(frame: pd.DataFrame, group: str) -> pd.DataFrame:
    counts = frame.groupby([group, "risk_estimability_status"], observed=True).size().unstack(fill_value=0)
    mapping = {
        "core_risk_estimable": "core_risk_eligible_count",
        "oil_risk_estimable": "oil_risk_eligible_count",
        "partial_diagnostic_available_not_in_risk": "partial_diagnostic_available_count",
        "unsupported_or_unpriced_not_estimable": "unsupported_or_unpriced_not_estimable_count",
        "baseline_or_income_ineligible": "baseline_or_income_ineligible_count",
    }
    for status, output in mapping.items():
        counts[output] = counts[status] if status in counts else 0
    return counts.loc[:, list(mapping.values())].reset_index()


def _rebuild_lsoa_core(
    eligibility: pd.DataFrame, baseline: pd.DataFrame, central: pd.DataFrame
) -> pd.DataFrame:
    authority = eligibility.loc[:, ["lsoa21cd", "ladcd", "ladnm"]].drop_duplicates()
    coverage = eligibility.groupby("lsoa21cd").size().rename("coverage_property_count").reset_index()
    statuses = _status_counts(eligibility, "lsoa21cd")
    base = baseline.groupby("lsoa21cd")["baseline_burden_P90"].agg(
        coverage_mean_property_baseline_burden_P90="mean",
        baseline_burden_eligible_count="count",
    ).reset_index()
    grouped = central.groupby("lsoa21cd")
    metrics = grouped.agg(
        core_mean_property_baseline_burden_P90=("baseline_burden_P90", "mean"),
        mean_property_FPaR_P90_core_eligible=("FPaR_P90", "mean"),
        median_property_FPaR_P90_core_eligible=("FPaR_P90", "median"),
        mean_property_BurdenUpliftAtRisk_P90_core_eligible=("BurdenUpliftAtRisk_P90", "mean"),
        mean_property_threshold_crossing_risk_gt_10_core_eligible=("threshold_crossing_risk_gt_10", "mean"),
        mean_property_new_threshold_crossing_prob_gt_10_core_eligible=("new_threshold_crossing_prob_gt_10", "mean"),
        mean_property_AGaR_P90_core_eligible=("AGaR_P90", "mean"),
        core_metric_property_count=("property_id", "count"),
    ).reset_index()
    p90 = grouped["FPaR_P90"].quantile(0.90, interpolation="linear").rename(
        "P90_across_property_FPaR_P90_core_eligible"
    ).reset_index()
    output = authority.merge(coverage, on="lsoa21cd").merge(statuses, on="lsoa21cd")
    output = output.merge(base, on="lsoa21cd", how="left").merge(metrics, on="lsoa21cd", how="left").merge(p90, on="lsoa21cd", how="left")
    for column in [value for value in output if value.endswith("_count")]:
        output[column] = output[column].fillna(0).astype("int64")
    output["core_eligible_share_of_coverage"] = output["core_risk_eligible_count"] / output["coverage_property_count"]
    output["oil_eligible_share_of_coverage"] = output["oil_risk_eligible_count"] / output["coverage_property_count"]
    output["not_estimable_share_of_coverage"] = (
        output["partial_diagnostic_available_count"]
        + output["unsupported_or_unpriced_not_estimable_count"]
        + output["baseline_or_income_ineligible_count"]
    ) / output["coverage_property_count"]
    output["structural_cost_basis"] = STRUCTURAL_COST_BASIS
    output["risk_metric_cost_basis"] = RISK_METRIC_COST_BASIS
    output["metric_interpretation"] = METRIC_INTERPRETATION
    output["method_scope"] = "all_inferred_methods"
    return output.sort_values("lsoa21cd", kind="mergesort").reset_index(drop=True)


def _rebuild_lad(eligibility: pd.DataFrame) -> pd.DataFrame:
    authority = eligibility.loc[:, ["ladcd", "ladnm"]].drop_duplicates()
    coverage = eligibility.groupby("ladcd").size().rename("coverage_property_count").reset_index()
    output = authority.merge(coverage, on="ladcd").merge(
        _status_counts(eligibility, "ladcd"), on="ladcd"
    )
    output["core_eligible_share_of_coverage"] = output["core_risk_eligible_count"] / output["coverage_property_count"]
    output["oil_eligible_share_of_coverage"] = output["oil_risk_eligible_count"] / output["coverage_property_count"]
    output["not_estimable_share_of_coverage"] = (
        output["partial_diagnostic_available_count"]
        + output["unsupported_or_unpriced_not_estimable_count"]
        + output["baseline_or_income_ineligible_count"]
    ) / output["coverage_property_count"]
    return output.sort_values("ladcd", kind="mergesort").reset_index(drop=True)


def _rebuild_lsoa_oil(eligibility: pd.DataFrame, oil: pd.DataFrame) -> pd.DataFrame:
    authority = eligibility.loc[:, ["lsoa21cd", "ladcd", "ladnm"]].drop_duplicates()
    counts = eligibility.loc[
        eligibility["risk_estimability_status"].eq("oil_risk_estimable")
    ].groupby("lsoa21cd").size().rename("oil_risk_eligible_count").reset_index()
    metric_columns = [
        column for column in oil if column.startswith("oil_") and pd.api.types.is_numeric_dtype(oil[column])
    ]
    metrics = oil.groupby("lsoa21cd")[metric_columns].mean().rename(
        columns={column: f"mean_property_{column}" for column in metric_columns}
    ).reset_index()
    output = authority.merge(counts, on="lsoa21cd", how="left").merge(
        metrics, on="lsoa21cd", how="left"
    )
    output["oil_risk_eligible_count"] = output["oil_risk_eligible_count"].fillna(0).astype("int64")
    output["structural_cost_basis"] = STRUCTURAL_COST_BASIS
    output["risk_metric_cost_basis"] = RISK_METRIC_COST_BASIS
    output["metric_interpretation"] = METRIC_INTERPRETATION
    output["method_scope"] = "all_inferred_methods"
    return output.sort_values("lsoa21cd", kind="mergesort").reset_index(drop=True)


def _compare_whole_frame(expected: pd.DataFrame, observed: pd.DataFrame, key: str) -> bool:
    if tuple(expected.columns) != tuple(observed.columns):
        return False
    left = expected.sort_values(key, kind="mergesort").reset_index(drop=True)
    right = observed.sort_values(key, kind="mergesort").reset_index(drop=True)
    if len(left) != len(right):
        return False
    try:
        pd.testing.assert_frame_equal(
            left,
            right,
            check_dtype=False,
            check_exact=False,
            rtol=1e-8,
            atol=1e-7,
        )
    except AssertionError:
        return False
    return True


def _privacy_ok(run_dir: Path) -> tuple[bool, list[str]]:
    violations: list[str] = []
    exceptions = {"samplestrictuprn", "samplevalid10strictuprn"}
    for path in sorted((run_dir / "analytical").glob("*")):
        if path.suffix == ".parquet":
            columns = pq.ParquetFile(path).schema_arrow.names
        elif path.suffix == ".csv":
            columns = list(pd.read_csv(path, nrows=0).columns)
        else:
            continue
        for column in columns:
            normalised = re.sub(r"[^a-z0-9]", "", str(column).casefold())
            if normalised in exceptions:
                continue
            if any(
                re.sub(r"[^a-z0-9]", "", token.casefold()) in normalised
                for token in FORBIDDEN_PUBLIC_COLUMN_TOKENS
            ):
                violations.append(f"{path.name}:{column}")
    return not violations, violations


def _formula_reference_ok(path: Path) -> tuple[bool, float]:
    frame = pd.read_csv(path)
    context = pd.DataFrame(
        {
            "income_component_1_weight": [1.0],
            "income_component_1_a": [3.0],
            "income_component_1_b_gbp": [25_000.0],
            "income_component_1_p": [1.0],
            "income_component_2_weight": [0.0],
            "income_component_2_a": [np.nan],
            "income_component_2_b_gbp": [np.nan],
            "income_component_2_p": [np.nan],
        }
    )
    comparisons: list[tuple[float, float]] = []
    for row in frame.itertuples(index=False):
        values = np.asarray([[float(value) for value in str(row.input_values).split("|")]])
        if row.metric == "FPaR_P90":
            value = _burden_quantile(values, context, 0.90)[0]
        elif row.metric == "AGaR_P90":
            value = _gap_quantile(values, context, 0.90)[0]
        elif row.metric == "BurdenUpliftAtRisk_P90":
            value = _signed_quantile(values, context, 0.90)[0]
        else:
            return False, float("inf")
        tolerance = (
            BURDEN_REFERENCE_TOLERANCE
            if row.metric == "FPaR_P90"
            else STRUCTURAL_REFERENCE_TOLERANCE
        )
        comparisons.append((abs(float(row.expected_value) - float(value)), tolerance))
    maximum = max((difference for difference, _ in comparisons), default=0.0)
    return all(difference <= tolerance for difference, tolerance in comparisons), maximum


def _manifest_ok(run_dir: Path, required: bool) -> tuple[bool, str]:
    path = run_dir / "qa" / "run_manifest.json"
    if not path.is_file():
        return (not required), "pre-manifest validation" if not required else "missing"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = manifest.get("artifact_hashes", {})
    actual = {}
    for artifact in sorted(value for value in run_dir.rglob("*") if value.is_file()):
        relative = artifact.relative_to(run_dir).as_posix()
        if relative in {"qa/run_manifest.json", "canonical_run.json"}:
            continue
        actual[relative] = _sha256_file(artifact)
    return expected == actual, f"{len(actual)} final artifacts"


def _pointer_ok(run_dir: Path, required: bool) -> tuple[bool, str]:
    if not required:
        return True, "pointer validation not requested"
    pointer_path = run_dir.parent / "canonical_run.json"
    manifest_path = run_dir / "qa" / "run_manifest.json"
    if not pointer_path.is_file() or not manifest_path.is_file():
        return False, "pointer or final manifest missing"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    condition = (
        pointer.get("relative_path") == run_dir.name
        and pointer.get("run_manifest_sha256") == _sha256_file(manifest_path)
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    condition &= pointer.get("run_id") == manifest.get("run_id")
    return bool(condition), str(pointer.get("run_id", ""))


def validate_independently(
    run_dir: Path,
    *,
    inputs,
    expectations,
    require_run_manifest: bool = True,
    validate_pointer: bool = False,
) -> list[IndependentCheck]:
    """Read-only reconstruction of one candidate or final WP4 tree."""
    run_dir = Path(run_dir).resolve(strict=True)
    analytical = run_dir / "analytical"
    checks: list[IndependentCheck] = []

    try:
        okay, detail = _source_hash_contract(run_dir, inputs)
    except Exception as exc:  # fail closed and retain the rest of the audit
        okay, detail = False, str(exc)
    checks.append(
        _check(
            "independent_source_hashes",
            okay,
            detail,
            "all trusted source bytes and receipts",
            "Independent validator re-resolves every source path and hash.",
        )
    )

    paths = _input_paths(inputs)
    bridge = pd.read_parquet(paths["wp1_property_bridge"], columns=list(WP1_PROPERTY_COLUMNS))
    income = pd.read_parquet(paths["wp1_lsoa_context"], columns=list(WP1_LSOA_COLUMNS))
    baseline = pd.read_parquet(paths["wp3_baseline"], columns=list(WP3_BASELINE_COLUMNS))
    identity = bridge.sort_values("property_id").reset_index(drop=True)
    baseline_identity = baseline.sort_values("property_id").reset_index(drop=True)
    identity_ok = len(identity) == int(expectations.coverage_properties)
    for column in WP1_PROPERTY_COLUMNS:
        identity_ok &= identity[column].astype("string").fillna("<NA>").equals(
            baseline_identity[column].astype("string").fillna("<NA>")
        )
    income_ok = (
        len(income) == int(expectations.lsoa_count)
        and income["lsoa21cd"].is_unique
        and income["lsoa21cd"].notna().all()
    )
    checks.append(
        _check(
            "independent_input_identity_and_income",
            identity_ok and income_ok,
            (len(identity), len(income)),
            (expectations.coverage_properties, expectations.lsoa_count),
            "WP1/WP3 identity and accepted income geography are rebuilt locally.",
        )
    )

    partial_ids = set(
        pd.read_parquet(paths["wp3_partial_facts"], columns=["property_id"])[
            "property_id"
        ].astype(str)
    )
    expected_eligibility = _eligibility_expected(baseline, income, partial_ids)
    observed_eligibility = pd.read_parquet(
        analytical / "property_risk_eligibility.parquet"
    )
    eligibility_columns = [
        "property_id",
        "partial_fact_available",
        "baseline_income_eligible",
        "risk_estimability_status",
        "risk_estimability_reason_codes",
        "downstream_hidden_exposure_status",
    ]
    expected_eligibility_view = expected_eligibility.loc[:, eligibility_columns]
    observed_eligibility_view = (
        observed_eligibility.loc[:, eligibility_columns]
        .sort_values("property_id", kind="mergesort")
        .reset_index(drop=True)
    )
    eligibility_equal = len(expected_eligibility_view) == len(
        observed_eligibility_view
    ) and all(
        expected_eligibility_view[column]
        .astype("string")
        .fillna("<NA>")
        .equals(
            observed_eligibility_view[column]
            .astype("string")
            .fillna("<NA>")
        )
        for column in eligibility_columns
    )
    checks.append(
        _check(
            "independent_eligibility_reconstruction",
            eligibility_equal,
            observed_eligibility["risk_estimability_status"].value_counts().to_dict(),
            expected_eligibility["risk_estimability_status"].value_counts().to_dict(),
            "Eligibility and denominator authority are independently reconstructed.",
        )
    )

    contexts = _contexts(baseline, income)
    expected_baseline = _baseline_expected(contexts["msoa_mean"].reset_index(drop=True))
    observed_baseline = pd.read_parquet(
        analytical / "property_baseline_burden_metrics.parquet"
    )
    baseline_metrics = [
        "baseline_burden_at_mean_income",
        "baseline_burden_P50",
        "baseline_burden_P90",
        "baseline_threshold_prob_gt_10",
    ]
    baseline_equal, baseline_error = _frames_close(
        expected_baseline,
        observed_baseline,
        keys=["property_id"],
        strings=["income_anchor"],
        numeric=baseline_metrics,
        column_atols=_locked_metric_atols(baseline_metrics),
    )
    checks.append(
        _check(
            "independent_baseline_formula_reconstruction",
            baseline_equal,
            baseline_error,
            _MIXED_FORMULA_TOLERANCE,
            "Coverage-wide point, P50, P90, and threshold burden are rebuilt.",
            _MIXED_FORMULA_TOLERANCE,
        )
    )

    output_specs = {
        "core": ("property_core_risk_metrics.parquet", 2),
        "income": ("property_income_sensitivity_metrics.parquet", 2),
        "payment": ("property_payment_path_sensitivity_metrics.parquet", 2),
        "scenario": ("property_core_scenario_burdens.parquet", 8),
        "comparison": ("property_price_geography_comparison.parquet", 1),
    }
    output_iterators = {
        key: _iter_complete_groups(
            analytical / name,
            rows_per_property=rows,
            logical_properties=10_000,
        )
        for key, (name, rows) in output_specs.items()
    }
    formula_ok = True
    scenario_ok = True
    fact_ok = True
    formula_error = 0.0
    scenario_error = 0.0
    central_expected_pieces: list[pd.DataFrame] = []
    try:
        for facts in _iter_complete_groups(
            paths["wp3_core_facts"],
            rows_per_property=48,
            columns=list(WP3_FACT_COLUMNS),
            logical_properties=10_000,
        ):
            ids = facts["property_id"].astype(str).drop_duplicates().tolist()
            products = _local_core_products(facts, contexts)
            observed = {
                key: _take_output(iterator, ids, output_specs[key][0])
                for key, iterator in output_iterators.items()
            }
            for key, keys in (
                ("core", ["property_id", "price_geography"]),
                ("income", ["property_id", "income_anchor"]),
                ("payment", ["property_id", "payment_method"]),
            ):
                equal, error = _frames_close(
                    products[key],
                    observed[key],
                    keys=keys,
                    numeric=list(CORE_METRIC_COLUMNS),
                    column_atols=_locked_metric_atols(CORE_METRIC_COLUMNS),
                )
                formula_ok &= equal
                formula_error = max(formula_error, error)
            comparison_metrics = [
                "actual_minus_common_FPaR_P90",
                "actual_minus_common_BurdenUpliftAtRisk_P90",
                "actual_minus_common_AGaR_P90",
                "actual_minus_common_threshold_crossing_risk_gt_10",
                "actual_minus_common_new_threshold_crossing_prob_gt_10",
            ]
            equal, error = _frames_close(
                products["comparison"],
                observed["comparison"],
                keys=["property_id"],
                numeric=comparison_metrics,
                column_atols=_locked_metric_atols(comparison_metrics),
            )
            formula_ok &= equal
            formula_error = max(formula_error, error)
            scenario_metrics = [
                "scenario_structural_required_cost_index",
                "scenario_absolute_change",
                "scenario_burden_at_mean_income",
                "scenario_burden_P50",
                "scenario_burden_P90",
                "scenario_threshold_prob_gt_10",
                "scenario_new_threshold_crossing_prob_gt_10",
                "scenario_AGaR_P90",
                "unit_electricity_burden_contribution",
                "unit_gas_burden_contribution",
                "unit_oil_burden_contribution",
                "standing_electricity_burden_contribution",
                "standing_gas_burden_contribution",
                "standing_total_burden_contribution",
                "zero_floor_burden_contribution",
                "total_uplift_burden_contribution",
            ]
            equal, error = _frames_close(
                products["scenario"],
                observed["scenario"],
                keys=["property_id", "scenario_id"],
                numeric=scenario_metrics,
                column_atols=_locked_metric_atols(scenario_metrics),
            )
            scenario_ok &= equal
            scenario_error = max(scenario_error, error)
            central = products["core"].loc[
                products["core"]["price_geography"].eq("actual_region")
            ].copy()
            context = contexts["msoa_mean"].loc[central["property_id"].astype(str)]
            central["baseline_burden_P90"] = (
                context["structural_required_cost_index_s0"].to_numpy(float)
                / context["income_q10"].to_numpy(float)
            )
            central_expected_pieces.append(central)
        for key, iterator in output_iterators.items():
            _assert_iterator_exhausted(iterator, output_specs[key][0])
    except Exception:
        fact_ok = formula_ok = scenario_ok = False
    checks.append(
        _check(
            "independent_core_fact_combinations",
            fact_ok,
            fact_ok,
            True,
            "All 48-row core fact combinations are independently streamed and paired.",
        )
    )
    checks.append(
        _check(
            "independent_central_formula_reconstruction",
            formula_ok,
            formula_error,
            _MIXED_FORMULA_TOLERANCE,
            "Every central, price, payment, and income-path metric is reconstructed.",
            _MIXED_FORMULA_TOLERANCE,
        )
    )
    checks.append(
        _check(
            "independent_scenario_mechanism_reconstruction",
            scenario_ok,
            scenario_error,
            _MIXED_FORMULA_TOLERANCE,
            "Every actual-region scenario burden and additive mechanism is reconstructed.",
            _MIXED_FORMULA_TOLERANCE,
        )
    )

    oil_facts = pd.read_parquet(paths["wp3_oil_facts"], columns=list(WP3_FACT_COLUMNS))
    expected_oil = _local_oil(oil_facts, contexts["msoa_mean"])
    observed_oil = pd.read_parquet(analytical / "property_oil_risk_metrics.parquet")
    oil_metrics = [column for column in expected_oil if column != "property_id"]
    oil_equal, oil_error = _frames_close(
        expected_oil,
        observed_oil,
        keys=["property_id"],
        numeric=oil_metrics,
        column_atols=_locked_metric_atols(oil_metrics),
    )
    checks.append(
        _check(
            "independent_oil_formula_reconstruction",
            oil_equal and len(observed_oil) == int(expectations.oil_properties),
            (len(observed_oil), oil_error),
            (expectations.oil_properties, _MIXED_FORMULA_TOLERANCE),
            "Every S0-oil/S5 metric is independently reconstructed.",
            _MIXED_FORMULA_TOLERANCE,
        )
    )

    references_ok, reference_error = _formula_reference_ok(
        run_dir / "qa" / "formula_reference_cases.csv"
    )
    checks.append(
        _check(
            "independent_high_precision_reference_cases",
            references_ok,
            reference_error,
            _REFERENCE_CASE_TOLERANCE,
            "Generalised inverses reproduce independent reference cases.",
            _REFERENCE_CASE_TOLERANCE,
        )
    )

    aggregate_ok = bool(central_expected_pieces)
    try:
        central_expected = pd.concat(central_expected_pieces, ignore_index=True)
        eligibility_for_aggregate = observed_eligibility.copy()
        baseline_for_aggregate = observed_baseline.copy()
        expected_core_handoff = _rebuild_lsoa_core(
            eligibility_for_aggregate, baseline_for_aggregate, central_expected
        )
        expected_lad = _rebuild_lad(eligibility_for_aggregate)
        expected_oil_aggregate = observed_oil.copy()
        expected_oil_handoff = _rebuild_lsoa_oil(
            eligibility_for_aggregate, expected_oil_aggregate
        )
        aggregate_ok &= _compare_whole_frame(
            expected_core_handoff,
            pd.read_parquet(analytical / "lsoa_core_risk_handoff.parquet"),
            "lsoa21cd",
        )
        aggregate_ok &= _compare_whole_frame(
            expected_oil_handoff,
            pd.read_parquet(analytical / "lsoa_oil_risk_handoff.parquet"),
            "lsoa21cd",
        )
        aggregate_ok &= _compare_whole_frame(
            expected_lad,
            pd.read_parquet(analytical / "lad_risk_eligibility_summary.parquet"),
            "ladcd",
        )
    except Exception:
        aggregate_ok = False
    checks.append(
        _check(
            "independent_aggregate_reconstruction",
            aggregate_ok,
            aggregate_ok,
            True,
            "Primary LSOA core/oil and LAD denominator handoffs are rebuilt locally.",
        )
    )

    privacy_ok, violations = _privacy_ok(run_dir)
    checks.append(
        _check(
            "independent_public_privacy",
            privacy_ok,
            violations,
            [],
            "Published schemas exclude direct identifiers and downstream constructs.",
        )
    )
    rows_ok = True
    observed_rows = {}
    expected_rows = {
        "property_risk_eligibility.parquet": int(expectations.coverage_properties),
        "property_baseline_burden_metrics.parquet": int(expectations.coverage_properties),
        "property_core_risk_metrics.parquet": int(expectations.core_properties) * 2,
        "property_core_scenario_burdens.parquet": int(expectations.core_properties) * 8,
        "property_income_sensitivity_metrics.parquet": int(expectations.core_properties) * 2,
        "property_payment_path_sensitivity_metrics.parquet": int(expectations.core_properties) * 2,
        "property_price_geography_comparison.parquet": int(expectations.core_properties),
        "property_oil_risk_metrics.parquet": int(expectations.oil_properties),
    }
    for name, expected_count in expected_rows.items():
        path = analytical / name
        count = pq.ParquetFile(path).metadata.num_rows
        observed_rows[name] = count
        rows_ok &= count == expected_count
        rows_ok &= tuple(pq.ParquetFile(path).schema_arrow.names) == tuple(
            PROPERTY_OUTPUT_COLUMNS[name]
        )
    checks.append(
        _check(
            "independent_artifact_contract",
            rows_ok,
            observed_rows,
            expected_rows,
            "Independent schema and property-cardinality scan matches the locked contract.",
        )
    )

    manifest_ok, manifest_detail = _manifest_ok(run_dir, require_run_manifest)
    checks.append(
        _check(
            "independent_final_manifest",
            manifest_ok,
            manifest_detail,
            "byte-identical final tree",
            "Final manifest covers every non-pointer artifact; pre-manifest mode is explicit.",
        )
    )
    pointer_ok, pointer_detail = _pointer_ok(run_dir, validate_pointer)
    checks.append(
        _check(
            "independent_canonical_pointer",
            pointer_ok,
            pointer_detail,
            "named run and final manifest hash",
            "Canonical pointer is checked only after explicit promotion.",
        )
    )
    return checks
