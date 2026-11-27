"""Calibrate exact-fit neighbourhood income mixtures to the official English MSOA means."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from build_full_coverage_income import mixture_quantile


def calibrate(root, parts):
    raw = root / "raw/context"
    work = root / "intermediate"
    final = work / "calibrated"
    if (final / "inventory.json").is_file():
        return
    out = Path(tempfile.mkdtemp(prefix=".calibrated-", dir=work))
    scope = pd.read_parquet(work / "geography/lsoas.parquet").set_index("lsoa21cd")
    source = pd.read_parquet(work / "income/source-quantiles.parquet")
    fits = pd.concat([pd.read_parquet(work / "income" / f"fits-{i:03d}-of-{parts:03d}.parquet")
                      for i in range(parts)], ignore_index=True)
    if not fits.source_lsoa11cd.is_unique or set(fits.source_lsoa11cd) != set(source.source_lsoa11cd):
        raise ValueError("Income shards do not cover the source frame exactly once")
    rel = pd.read_csv(raw / "ons_lsoa11_lsoa21_lad22_exact_fit_v3.csv").rename(
        columns={"LSOA11CD": "source_lsoa11cd", "LSOA21CD": "lsoa21cd", "CHGIND": "change"})
    rel = rel[rel.lsoa21cd.isin(scope.index)].copy()
    if set(rel.lsoa21cd) != set(scope.index) or rel.duplicated(["source_lsoa11cd", "lsoa21cd"]).any():
        raise ValueError("Census and fuel-poverty geography frames disagree")
    nomis = pd.read_csv(raw / "nomis-england-wales-households.csv").rename(
        columns={"GEOGRAPHY_CODE": "source_lsoa11cd", "OBS_VALUE": "households_2011"})
    rel = rel.merge(fits[["source_lsoa11cd", "param_a", "param_b_gbp", "param_p", "abis_income_coverage_pct",
                         "fit_quality_pass", "raw_mean_gbp", "fitted_p10_gbp"]], on="source_lsoa11cd",
                    how="left", validate="many_to_one").merge(nomis[["source_lsoa11cd", "households_2011"]],
                    on="source_lsoa11cd", how="left", validate="many_to_one")
    grouped = rel.groupby("lsoa21cd")
    changes = grouped.change.first()
    n = grouped.size()
    if (grouped.change.nunique() != 1).any() or not set(changes).issubset({"U", "S", "M", "X"}):
        raise ValueError("Unknown or mixed ONS changes")
    if ((changes.isin(["U", "S"]) & n.ne(1)) | (changes.eq("M") & n.lt(2))).any():
        raise ValueError("Unexpected exact-fit relationship structure")
    scope["income_status"] = "calibrated"
    scope.loc[changes[changes.eq("X")].index, "income_status"] = "complex_boundary"
    failed = rel.loc[~rel.fit_quality_pass.fillna(False), "lsoa21cd"].unique()
    scope.loc[failed, "income_status"] = "unusable_source_fit"
    missing_merge = rel.loc[rel.change.eq("M") & ~rel.households_2011.gt(0), "lsoa21cd"].unique()
    scope.loc[missing_merge, "income_status"] = "missing_merge_households"
    scope.loc[~(scope.msoa_income_mean.gt(0) & scope.fuel_poverty_households.gt(0)), "income_status"] = "missing_anchor"
    incomplete = scope.loc[scope.income_status.ne("calibrated"), "msoa21cd"]
    scope.loc[scope.msoa21cd.isin(incomplete) & scope.income_status.eq("calibrated"),
              "income_status"] = "incomplete_calibration_msoa"
    comp = rel[rel.lsoa21cd.isin(scope.index[scope.income_status.eq("calibrated")])].copy()
    weight = np.where(comp.change.eq("M"), comp.households_2011 * comp.abis_income_coverage_pct / 100, 1.0)
    comp["component_weight"] = weight / pd.Series(weight, index=comp.index).groupby(comp.lsoa21cd).transform("sum")
    if not np.allclose(comp.groupby("lsoa21cd").component_weight.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("Mixture weights do not sum to one")
    scope["raw_mean"] = (comp.component_weight * comp.raw_mean_gbp).groupby(comp.lsoa21cd).sum()
    p10 = comp.drop_duplicates("lsoa21cd").set_index("lsoa21cd").fitted_p10_gbp.copy()
    for target, group in comp[comp.change.eq("M")].groupby("lsoa21cd"):
        p10.loc[target] = mixture_quantile(.10, group)
    use = scope.income_status.eq("calibrated")
    valid = scope.loc[use]
    weights = valid.fuel_poverty_households
    means = (valid.raw_mean * weights).groupby(valid.msoa21cd).sum() / weights.groupby(valid.msoa21cd).sum()
    scope["scale"] = scope.msoa_income_mean.div(scope.msoa21cd.map(means)).where(use)
    scope["income_p10"] = p10.reindex(scope.index) * scope.scale
    scope["income_mean"] = scope.raw_mean * scope.scale
    reconciled = (scope.loc[use, "income_mean"] * weights).groupby(valid.msoa21cd).sum() / weights.groupby(valid.msoa21cd).sum()
    errors = (valid.msoa_income_mean - valid.msoa21cd.map(reconciled)).abs()
    if errors.max() > 1e-7 or not (scope.loc[use, "income_p10"] > 0).all():
        raise ValueError("MSOA reconciliation or P10 failed")
    comp["b_ahc"] = comp.param_b_gbp * comp.lsoa21cd.map(scope.scale)
    comp[["lsoa21cd", "source_lsoa11cd", "component_weight", "param_a", "param_p", "b_ahc"]].to_parquet(
        out / "components.parquet", index=False)
    scope.reset_index().to_parquet(out / "lsoas.parquet", index=False)
    stats = {"source_fits": len(fits), "failed_source_fit": int((~fits.fit_quality_pass).sum()),
             "lsoas": len(scope), "income_status": scope.income_status.value_counts().to_dict(),
             "max_anchor_error_gbp": float(errors.max())}
    (out / "inventory.json").write_text(json.dumps(stats, indent=2))
    out.rename(final)
    print(json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--parts", default=32, type=int)
    args = p.parse_args()
    calibrate(args.root, args.parts)
