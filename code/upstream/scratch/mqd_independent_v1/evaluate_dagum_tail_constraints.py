"""Evaluate finite-variance Dagum MQD fits for all direct-match LSOAs."""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import mqd_fit_independent as base


_ORIGINAL_DECODE = base.decode_parameters
_ORIGINAL_ENCODE = base.encode_parameters
_ORIGINAL_STARTS = base._starting_parameters
_ORIGINAL_BOUNDS = base._bounds_for


def decode_parameters_finite_variance(
    family: str, transformed: np.ndarray
) -> dict[str, float]:
    if family != "dagum":
        return _ORIGINAL_DECODE(family, transformed)
    z = np.asarray(transformed, dtype=float)
    a_excess = base._safe_exp(z[0])
    return {
        "a": 2.0 + a_excess if np.isfinite(a_excess) else math.nan,
        "b": base._safe_exp(z[1]),
        "p": base._safe_exp(z[2]),
        "q": 1.0,
    }


def encode_parameters_finite_variance(
    family: str, parameters: dict[str, float]
) -> np.ndarray:
    if family != "dagum":
        return _ORIGINAL_ENCODE(family, parameters)
    a_excess = parameters["a"] - 2.0
    if a_excess <= 0:
        raise ValueError("Finite-variance Dagum start must satisfy a > 2.")
    return np.log([a_excess, parameters["b"], parameters["p"]])


def starting_parameters_finite_variance(
    family: str, observed_scaled: np.ndarray
) -> list[dict[str, float]]:
    if family != "dagum":
        return _ORIGINAL_STARTS(family, observed_scaled)
    median = float(observed_scaled[4])
    candidates = [
        (3.0, 1.0, 1.0),
        (2.05, 0.75, 1.0),
        (5.0, 1.25, 1.0),
        (2.05, 1.0, 0.5),
        (5.0, 1.0, 2.0),
    ]
    return [
        {"a": a, "b": median * b_multiplier, "p": p, "q": 1.0}
        for a, b_multiplier, p in candidates
    ]


def install_parameterisation(variance_buffer: float = 0.01) -> None:
    if variance_buffer <= 0.0:
        raise ValueError("variance_buffer must be positive.")
    base.decode_parameters = decode_parameters_finite_variance
    base.encode_parameters = encode_parameters_finite_variance
    base._starting_parameters = starting_parameters_finite_variance
    def constrained_bounds(
        family: str, observed_scaled: np.ndarray
    ) -> list[tuple[float, float]]:
        bounds = _ORIGINAL_BOUNDS(family, observed_scaled)
        if family == "dagum":
            bounds[0] = (math.log(variance_buffer), math.log(99.0))
        return bounds
    base._bounds_for = constrained_bounds
    # Select the global feasible-MQD optimum. Binding of the substantive
    # finite-variance restriction is diagnosed explicitly below rather than
    # allowing an arbitrary preference for a much poorer interior optimum.
    base._parameter_at_bound = lambda transformed, bounds: False


def fit_row(
    payload: tuple[str, tuple[float, ...]]
    | tuple[str, tuple[float, ...], float]
) -> dict[str, object]:
    if len(payload) == 2:
        lsoa21cd, observed = payload
        variance_buffer = 0.01
    else:
        lsoa21cd, observed, variance_buffer = payload
    install_parameterisation(variance_buffer)
    result = base.fit_distribution("dagum", observed)
    result["lsoa21cd"] = lsoa21cd
    a = float(result.get("param_a", math.nan))
    result["variance_constraint_excess_a_minus_2"] = a - 2.0
    result["variance_constraint_buffer"] = variance_buffer
    result["variance_constraint_binding"] = bool(
        np.isfinite(a)
        and np.isclose(
            a - 2.0,
            variance_buffer,
            rtol=2.0e-3,
            atol=max(2.0e-7, variance_buffer * 2.0e-3),
        )
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--variance-buffer", type=float, default=0.01)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    direct = pd.read_csv(args.input, dtype={"lsoa21cd": "string"})
    observed_columns = [f"observed_{label}_gbp" for label in base.QUANTILE_LABELS]
    payloads = [
        (
            str(item.lsoa21cd),
            tuple(float(getattr(item, column)) for column in observed_columns),
            float(args.variance_buffer),
        )
        for item in direct.itertuples(index=False)
    ]
    rows: list[dict[str, object]] = []
    if args.workers == 1:
        for index, payload in enumerate(payloads, start=1):
            rows.append(fit_row(payload))
            if index % 100 == 0 or index == len(payloads):
                print(f"completed {index}/{len(payloads)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(fit_row, payload) for payload in payloads]
            for index, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                if index % 100 == 0 or index == len(payloads):
                    print(f"completed {index}/{len(payloads)}", flush=True)
    output = pd.DataFrame(rows).sort_values("lsoa21cd")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(
        {
            "n": int(len(output)),
            "usable": int(output["fit_usable"].sum()),
            "variance_constraint_binding": int(
                output["variance_constraint_binding"].sum()
            ),
            "median_mape_pct": float(output["lsoa_mape_pct"].median()),
            "p95_mean_to_p50": float(
                output["raw_mean_to_fitted_p50_ratio"].quantile(0.95)
            ),
            "max_mean_to_p50": float(
                output["raw_mean_to_fitted_p50_ratio"].max()
            ),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
