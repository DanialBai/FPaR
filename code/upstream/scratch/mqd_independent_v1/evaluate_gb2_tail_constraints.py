"""Evaluate a finite-variance GB2 restriction for MQD tail stability.

This diagnostic reuses the independently implemented feasible-MQD engine but
changes the GB2 parameterisation from q > 1/a (finite mean) to q > 2/a
(finite variance). It is deliberately separate from the phase-3 pilot so that
the original run remains reproducible.
"""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import mqd_fit_independent as base


def decode_parameters_finite_variance(
    family: str, transformed: np.ndarray
) -> dict[str, float]:
    if family != "gb2":
        return _ORIGINAL_DECODE(family, transformed)
    z = np.asarray(transformed, dtype=float)
    a = base._safe_exp(z[0])
    b = base._safe_exp(z[1])
    p = base._safe_exp(z[2])
    excess_q = base._safe_exp(z[3])
    q = (2.0 / a + excess_q) if np.isfinite(a) and a > 0 else math.nan
    return {"a": a, "b": b, "p": p, "q": q}


def encode_parameters_finite_variance(
    family: str, parameters: dict[str, float]
) -> np.ndarray:
    if family != "gb2":
        return _ORIGINAL_ENCODE(family, parameters)
    excess_q = parameters["q"] - 2.0 / parameters["a"]
    if excess_q <= 0:
        raise ValueError("Finite-variance GB2 start must satisfy q > 2/a.")
    return np.log(
        [parameters["a"], parameters["b"], parameters["p"], excess_q]
    )


def starting_parameters_finite_variance(
    family: str, observed_scaled: np.ndarray
) -> list[dict[str, float]]:
    if family != "gb2":
        return _ORIGINAL_STARTS(family, observed_scaled)
    median = float(observed_scaled[4])
    candidates = [
        (3.0, 1.0, 1.0, 1.0),
        (2.0, 0.75, 1.0, 1.5),
        (5.0, 1.25, 1.5, 0.75),
        (2.0, 1.0, 0.5, 2.0),
        (5.0, 1.0, 2.0, 0.75),
        (1.2, 1.0, 2.0, 3.0),
    ]
    return [
        {
            "a": a,
            "b": median * b_multiplier,
            "p": p,
            "q": max(q, 2.0 / a + 0.05),
        }
        for a, b_multiplier, p, q in candidates
    ]


_ORIGINAL_DECODE = base.decode_parameters
_ORIGINAL_ENCODE = base.encode_parameters
_ORIGINAL_STARTS = base._starting_parameters
_ORIGINAL_BOUNDS = base._bounds_for


def bounds_wide(family: str, observed_scaled: np.ndarray) -> list[tuple[float, float]]:
    if family != "gb2":
        return _ORIGINAL_BOUNDS(family, observed_scaled)
    q10 = float(observed_scaled[0])
    q90 = float(observed_scaled[-1])
    b_lower = max(1.0e-6, q10 * 1.0e-4)
    b_upper = max(q90 * 1.0e4, b_lower * 1.0e6)
    return [
        (math.log(0.01), math.log(500.0)),
        (math.log(b_lower), math.log(b_upper)),
        (math.log(0.0005), math.log(2000.0)),
        (math.log(0.001), math.log(2000.0)),
    ]


def install_finite_variance_parameterisation(*, wide_bounds: bool = False) -> None:
    base.decode_parameters = decode_parameters_finite_variance
    base.encode_parameters = encode_parameters_finite_variance
    base._starting_parameters = starting_parameters_finite_variance
    base._bounds_for = bounds_wide if wide_bounds else _ORIGINAL_BOUNDS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--wide-bounds", action="store_true")
    parser.add_argument("--codes-file", type=Path)
    return parser.parse_args()


def fit_row(payload: tuple[str, tuple[float, ...], bool]) -> dict[str, object]:
    lsoa21cd, observed, wide_bounds = payload
    install_finite_variance_parameterisation(wide_bounds=wide_bounds)
    result = base.fit_distribution("gb2", observed)
    result["lsoa21cd"] = lsoa21cd
    return result


def main() -> int:
    args = parse_args()
    direct = pd.read_csv(args.input, dtype={"lsoa21cd": "string"})
    if args.codes_file:
        codes = set(pd.read_csv(args.codes_file, dtype="string")["lsoa21cd"])
        direct = direct.loc[direct["lsoa21cd"].isin(codes)].copy()
    elif not args.all:
        boundary_codes = {
            "E01004646",
            "E01004687",
            "E01004693",
            "E01009344",
            "E01009377",
        }
        direct = direct.loc[direct["lsoa21cd"].isin(boundary_codes)].copy()
    observed_columns = [f"observed_{label}_gbp" for label in base.QUANTILE_LABELS]
    payloads = [
        (
            str(item.lsoa21cd),
            tuple(float(getattr(item, column)) for column in observed_columns),
            bool(args.wide_bounds),
        )
        for item in direct.itertuples(index=False)
    ]
    rows = []
    if args.workers == 1:
        for index, payload in enumerate(payloads, start=1):
            rows.append(fit_row(payload))
            if index % 100 == 0 or index == len(payloads):
                print(f"completed {index}/{len(payloads)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(fit_row, payload): payload[0] for payload in payloads}
            for index, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                if index % 100 == 0 or index == len(payloads):
                    print(f"completed {index}/{len(payloads)}", flush=True)
    output = pd.DataFrame(rows).sort_values("lsoa21cd")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    summary = {
        "n": int(len(output)),
        "usable": int(output["fit_usable"].sum()),
        "at_bound": int(output["parameter_at_bound"].sum()),
        "median_mape_pct": float(output["lsoa_mape_pct"].median()),
        "p95_mean_to_p50": float(
            output["raw_mean_to_fitted_p50_ratio"].quantile(0.95)
        ),
        "max_mean_to_p50": float(output["raw_mean_to_fitted_p50_ratio"].max()),
    }
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
