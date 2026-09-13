"""Numerically stable Dagum and finite-Dagum-mixture income mathematics.

The public contract uses at most two components because the official six-area
2011-to-2021 exact-fit geography contains only unchanged/split targets and
twelve two-parent merged targets.  Zero-weight component slots are ignored.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.special import betaln, expit


COMPONENT_SLOTS = 2


def _scalar_or_array(value: np.ndarray, *sources):
    if all(np.ndim(source) == 0 for source in sources):
        return float(np.asarray(value))
    return value


def dagum_cdf(value, a, b, p):
    """Evaluate F(x)=[1+(x/b)^(-a)]^(-p), with F(x<=0)=0."""
    x, shape_a, scale_b, shape_p = np.broadcast_arrays(
        np.asarray(value, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        np.asarray(p, dtype=float),
    )
    if np.any(~np.isfinite(shape_a)) or np.any(shape_a <= 2.0):
        raise ValueError("Dagum a must be finite and greater than two")
    if np.any(~np.isfinite(scale_b)) or np.any(scale_b <= 0.0):
        raise ValueError("Dagum b must be finite and positive")
    if np.any(~np.isfinite(shape_p)) or np.any(shape_p <= 0.0):
        raise ValueError("Dagum p must be finite and positive")
    result = np.zeros(x.shape, dtype=float)
    positive = x > 0.0
    if np.any(positive):
        logit_value = shape_a[positive] * (
            np.log(x[positive]) - np.log(scale_b[positive])
        )
        result[positive] = np.power(expit(logit_value), shape_p[positive])
    return _scalar_or_array(result, value, a, b, p)


def dagum_quantile(probability, a, b, p):
    """Evaluate the Dagum quantile for probabilities strictly inside (0,1)."""
    u, shape_a, scale_b, shape_p = np.broadcast_arrays(
        np.asarray(probability, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        np.asarray(p, dtype=float),
    )
    if np.any(~np.isfinite(u)) or np.any((u <= 0.0) | (u >= 1.0)):
        raise ValueError("Dagum quantile probability must lie strictly in (0, 1)")
    if np.any(~np.isfinite(shape_a)) or np.any(shape_a <= 2.0):
        raise ValueError("Dagum a must be finite and greater than two")
    if np.any(~np.isfinite(scale_b)) or np.any(scale_b <= 0.0):
        raise ValueError("Dagum b must be finite and positive")
    if np.any(~np.isfinite(shape_p)) or np.any(shape_p <= 0.0):
        raise ValueError("Dagum p must be finite and positive")
    # u^{-1/p}-1 is the odds complement of z=u^{1/p} in the Dagum CDF.
    log_inner = np.log(np.expm1(-np.log(u) / shape_p))
    result = scale_b * np.exp(-log_inner / shape_a)
    return _scalar_or_array(result, probability, a, b, p)


def dagum_mean(a, b, p):
    """Return the finite Dagum mean; the contract's a>2 also ensures variance."""
    shape_a, scale_b, shape_p = np.broadcast_arrays(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(p, dtype=float)
    )
    if np.any(~np.isfinite(shape_a)) or np.any(shape_a <= 2.0):
        raise ValueError("Dagum a must be finite and greater than two")
    if np.any(~np.isfinite(scale_b)) or np.any(scale_b <= 0.0):
        raise ValueError("Dagum b must be finite and positive")
    if np.any(~np.isfinite(shape_p)) or np.any(shape_p <= 0.0):
        raise ValueError("Dagum p must be finite and positive")
    result = np.exp(
        np.log(scale_b)
        + betaln(shape_p + 1.0 / shape_a, 1.0 - 1.0 / shape_a)
        - betaln(shape_p, 1.0)
    )
    return _scalar_or_array(result, a, b, p)


def component_column_names(prefix: str = "") -> tuple[str, ...]:
    return tuple(
        f"{prefix}component_{slot}_{field}"
        for slot in range(1, COMPONENT_SLOTS + 1)
        for field in ("weight", "a", "b_gbp", "p")
    )


def component_arrays(frame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract validated N x 2 component arrays from a DataFrame-like object."""
    weight = np.column_stack(
        [np.asarray(frame[f"income_component_{slot}_weight"], dtype=float) for slot in range(1, 3)]
    )
    a = np.column_stack(
        [np.asarray(frame[f"income_component_{slot}_a"], dtype=float) for slot in range(1, 3)]
    )
    b = np.column_stack(
        [np.asarray(frame[f"income_component_{slot}_b_gbp"], dtype=float) for slot in range(1, 3)]
    )
    p = np.column_stack(
        [np.asarray(frame[f"income_component_{slot}_p"], dtype=float) for slot in range(1, 3)]
    )
    active = weight > 0.0
    if np.any(~np.isfinite(weight)) or np.any(weight < 0.0):
        raise ValueError("component weights must be finite and non-negative")
    if np.any(np.abs(weight.sum(axis=1) - 1.0) > 1.0e-12):
        raise ValueError("component weights must sum to one in every row")
    if np.any(active & (~np.isfinite(a) | (a <= 2.0))):
        raise ValueError("active Dagum a parameters must be finite and greater than two")
    if np.any(active & (~np.isfinite(b) | (b <= 0.0))):
        raise ValueError("active Dagum b parameters must be finite and positive")
    if np.any(active & (~np.isfinite(p) | (p <= 0.0))):
        raise ValueError("active Dagum p parameters must be finite and positive")
    safe_a = np.where(active, a, 3.0)
    safe_b = np.where(active, b, 1.0)
    safe_p = np.where(active, p, 1.0)
    return weight, safe_a, safe_b, safe_p


def mixture_cdf(value, weights, a, b, p):
    """Evaluate a row-aligned finite mixture CDF.

    ``weights/a/b/p`` have shape ``(N,C)``. ``value`` may be scalar, ``(N,)``
    or ``(N,K)``; the return shape follows the broadcasted row-aligned value.
    """
    weight = np.asarray(weights, dtype=float)
    shape_a = np.asarray(a, dtype=float)
    scale_b = np.asarray(b, dtype=float)
    shape_p = np.asarray(p, dtype=float)
    if not (weight.ndim == 2 and weight.shape == shape_a.shape == scale_b.shape == shape_p.shape):
        raise ValueError("mixture parameter arrays must have one common N x C shape")
    if np.any(~np.isfinite(weight)) or np.any(weight < 0.0):
        raise ValueError("mixture weights must be finite and non-negative")
    if np.any(np.abs(weight.sum(axis=1) - 1.0) > 1.0e-12):
        raise ValueError("mixture weights must sum to one")
    active = weight > 0.0
    if np.any(active & (~np.isfinite(shape_a) | (shape_a <= 2.0))):
        raise ValueError("active Dagum a parameters must exceed two")
    if np.any(active & (~np.isfinite(scale_b) | (scale_b <= 0.0))):
        raise ValueError("active Dagum b parameters must be positive")
    if np.any(active & (~np.isfinite(shape_p) | (shape_p <= 0.0))):
        raise ValueError("active Dagum p parameters must be positive")

    x = np.asarray(value, dtype=float)
    n = weight.shape[0]
    scalar_input = x.ndim == 0
    if scalar_input:
        x = np.full(n, float(x), dtype=float)
    if x.shape[0] != n:
        raise ValueError("mixture values must be scalar or row-aligned with parameters")
    expanded_x = x[..., None]
    parameter_expand = (slice(None),) + (None,) * (x.ndim - 1) + (slice(None),)
    expanded_weight = weight[parameter_expand]
    expanded_a = np.where(active, shape_a, 3.0)[parameter_expand]
    expanded_b = np.where(active, scale_b, 1.0)[parameter_expand]
    expanded_p = np.where(active, shape_p, 1.0)[parameter_expand]
    component = np.asarray(dagum_cdf(expanded_x, expanded_a, expanded_b, expanded_p))
    result = np.sum(expanded_weight * component, axis=-1)
    result = np.clip(result, 0.0, 1.0)
    if scalar_input and n == 1:
        return float(result[0])
    return result


def mixture_quantile(probability, weights, a, b, p, *, iterations: int = 160):
    """Invert each row's finite mixture CDF by a deterministic bisection."""
    weight = np.asarray(weights, dtype=float)
    shape_a = np.asarray(a, dtype=float)
    scale_b = np.asarray(b, dtype=float)
    shape_p = np.asarray(p, dtype=float)
    if weight.ndim != 2:
        raise ValueError("mixture weights must be an N x C matrix")
    n = weight.shape[0]
    u = np.asarray(probability, dtype=float)
    scalar_probability = u.ndim == 0
    if scalar_probability:
        u = np.full(n, float(u), dtype=float)
    if u.shape != (n,) or np.any(~np.isfinite(u)) or np.any((u <= 0.0) | (u >= 1.0)):
        raise ValueError("mixture quantile probabilities must be row-aligned inside (0,1)")
    active = weight > 0.0
    safe_a = np.where(active, shape_a, 3.0)
    safe_b = np.where(active, scale_b, 1.0)
    safe_p = np.where(active, shape_p, 1.0)
    component_q = np.asarray(dagum_quantile(u[:, None], safe_a, safe_b, safe_p))
    component_count = active.sum(axis=1)
    if np.any(component_count == 0):
        raise ValueError("every mixture row requires at least one active component")
    result = np.sum(np.where(active, component_q * weight, 0.0), axis=1)
    multiple = component_count > 1
    if not np.any(multiple):
        if scalar_probability and n == 1:
            return float(result[0])
        return result
    upper = np.max(np.where(active[multiple], component_q[multiple], 0.0), axis=1)
    lower = np.zeros(int(multiple.sum()), dtype=float)
    if np.any(~np.isfinite(upper)) or np.any(upper <= 0.0):
        raise ValueError("failed to establish a finite mixture-quantile bracket")
    for _ in range(int(iterations)):
        midpoint = lower + (upper - lower) / 2.0
        values = np.asarray(
            mixture_cdf(
                midpoint,
                weight[multiple],
                safe_a[multiple],
                safe_b[multiple],
                safe_p[multiple],
            )
        )
        move_upper = values >= u[multiple]
        upper[move_upper] = midpoint[move_upper]
        lower[~move_upper] = midpoint[~move_upper]
    result[multiple] = upper
    if scalar_probability and n == 1:
        return float(result[0])
    return result


def distribution_from_mapping(income: Mapping[str, float]) -> tuple[np.ndarray, ...]:
    row = {
        key: np.asarray([income[key]], dtype=float)
        for key in (
            "income_component_1_weight", "income_component_1_a",
            "income_component_1_b_gbp", "income_component_1_p",
            "income_component_2_weight", "income_component_2_a",
            "income_component_2_b_gbp", "income_component_2_p",
        )
    }
    return component_arrays(row)
