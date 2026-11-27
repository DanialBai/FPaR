"""Official fuel-poverty rule applied to the inputs of the exposure calculation.

For coverage property i in neighbourhood l the expected low-income-low-efficiency indicator is
I(EPC band D-G) * F_l(line + C_i), where F_l is the fitted neighbourhood income distribution and
C_i the structural required-energy cost at S0. The line is 60% of the national median income after
housing costs in the 2024 official statistics. Neighbourhood means are published so that the local
scripts read no property data. Runs on CREATE.

    python code/official_rule.py --root $FUEL_RISK_ROOT --workers 12
"""

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import risk

MEDIAN_INCOME = 30025.0  # national median income after housing costs, 2024 official statistics (GBP)
LINE = .6 * MEDIAN_INCOME
LOW_BANDS = ("D", "E", "F", "G")
RESULT = "results/england-20260630-official-rule"


def one(task):
    root, lad = task
    inter = root / "intermediate"
    data = pd.read_parquet(inter / "housing-windows" / lad / "properties.parquet",
                           columns=["primary_property_id", "lsoa21cd", "current_energy_rating", "structural_required_cost_index_s0"])
    data = data.loc[data.primary_property_id.notna()].reset_index(drop=True)  # coverage sample
    scope = pd.read_parquet(inter / "calibrated/lsoas.parquet", filters=[("ladcd", "=", lad)])
    comps = pd.read_parquet(inter / "calibrated/components.parquet", filters=[("lsoa21cd", "in", scope.lsoa21cd.tolist())])
    groups = {key: [(r.component_weight, r.param_a, r.param_p, np.log(r.b_ahc)) for r in rows.itertuples()]
              for key, rows in comps.groupby("lsoa21cd")}
    data = data[data.lsoa21cd.isin(groups)].reset_index(drop=True)
    band = data.current_energy_rating.astype("string").str.strip().str.upper()
    low_band = band.isin(LOW_BANDS).to_numpy()
    cost = data.structural_required_cost_index_s0.to_numpy(float)
    usable = band.isin(list("ABCDEFG")).to_numpy() & np.isfinite(cost) & (cost >= 0)
    rows = []
    for key, indices in data.groupby("lsoa21cd", sort=False).indices.items():
        idx = indices[usable[indices]]
        if len(idx):
            below = risk.income_cdf(LINE + cost[idx], groups[key])
            rows.append({"lsoa21cd": key, "ladcd": lad, "rule_properties": len(idx), "rule_low_band_share": low_band[idx].mean(),
                         "rule_rate": (low_band[idx] * below).mean()})
    return pd.DataFrame(rows), int((~usable).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    out = args.root / RESULT
    out.mkdir(parents=True, exist_ok=True)
    lads = (args.root / "intermediate/geography/lads.txt").read_text().splitlines()
    with Pool(args.workers) as pool:
        results = pool.map(one, [(args.root, lad) for lad in lads], chunksize=1)
    table = pd.concat([frame for frame, _ in results if len(frame)], ignore_index=True).sort_values("lsoa21cd").reset_index(drop=True)
    if not table.lsoa21cd.is_unique:
        raise ValueError("Neighbourhood appears in more than one authority")
    target = out / "neighbourhood-official-rule.parquet"
    table.to_parquet(target, index=False, compression="zstd")
    manifest = {"median_income": MEDIAN_INCOME, "income_line": LINE, "low_efficiency_bands": list(LOW_BANDS), "authorities": len(lads),
                "neighbourhoods": len(table), "properties": int(table.rule_properties.sum()),
                "unusable_properties": int(sum(unusable for _, unusable in results)),
                "low_band_share": float(np.average(table.rule_low_band_share, weights=table.rule_properties)),
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))
