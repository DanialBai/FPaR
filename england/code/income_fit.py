"""Fit published 2018 income quantiles for every English 2011 LSOA on CREATE."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import build_full_coverage_income as coverage
import evaluate_dagum_tail_constraints as dagum


def prepare(raw, work):
    table = coverage.load_admin_income(raw / "LSOA_income.xlsx")
    england = table.loc[table.source_lsoa11cd.str.fullmatch(r"E01\d{6}")].copy()
    if england.empty or not england.source_lsoa11cd.is_unique:
        raise ValueError("Expected unique English 2011 LSOAs")
    path = work / "source-quantiles.parquet"
    temporary = path.with_suffix(".tmp")
    england.to_parquet(temporary, index=False)
    os.replace(temporary, path)
    print(json.dumps({"source_lsoas": len(england), "source": "ONS 2018 administrative income quantiles"}))


def fit_part(work, part, parts):
    source = pd.read_parquet(work / "source-quantiles.parquet")
    if not 0 <= part < parts <= len(source):
        raise ValueError("Invalid income shard")
    selected = source.iloc[part::parts]
    rows = []
    for item in selected.itertuples(index=False):
        quantiles = tuple(getattr(item, name) for name in coverage.OBSERVED_COLUMNS)
        rows.append(dagum.fit_row((item.source_lsoa11cd, quantiles)))
    fits = pd.DataFrame(rows).rename(columns={"lsoa21cd": "source_lsoa11cd"})
    fits = fits.merge(selected, on="source_lsoa11cd", validate="one_to_one")
    q10 = fits.observed_p10_gbp.to_numpy(float)
    q90 = fits.observed_p90_gbp.to_numpy(float)
    fits["nuisance_parameter_bound"] = (
        np.isclose(fits.param_a - 2.0, 99, rtol=1e-4)
        | np.isclose(fits.param_b_gbp, q10 * .01, rtol=1e-4)
        | np.isclose(fits.param_b_gbp, q90 * 100, rtol=1e-4)
        | np.isclose(fits.param_p, .005, rtol=1e-4)
        | np.isclose(fits.param_p, 200, rtol=1e-4)
    )
    fits["fit_quality_pass"] = (
        fits.fit_usable.fillna(False) & fits.finite_variance.fillna(False)
        & ~fits.nuisance_parameter_bound
    )
    path = work / f"fits-{part:03d}-of-{parts:03d}.parquet"
    temporary = work / f"{path.name}.{os.getpid()}.tmp"
    fits.to_parquet(temporary, index=False)
    os.replace(temporary, path)
    print(json.dumps({"part": part, "fits": len(fits), "pass": int(fits.fit_quality_pass.sum())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "fit"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=32)
    args = parser.parse_args()
    input_dir = args.root / "raw" / "context"
    output_dir = args.root / "intermediate" / "income"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(input_dir, output_dir)
    else:
        fit_part(output_dir, args.part, args.parts)
