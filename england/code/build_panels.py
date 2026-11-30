"""Restated housing panels for the overlay project (both certificate windows), one authority per call.

Reads the original panel `intermediate/housing-windows/<lad>/properties.parquet` and the certificates of the original
project, restates every core dwelling with restate.restate() and writes the panel to the overlay project with:

  rating_cost_s0          original structural cost (rating-method prices)
  energy_cost_s0          restated energy part (scales with unit rates)
  fixed_cost_s0           restated standing charges (fixed)
  structural_required_cost_index_s0 = energy_cost_s0 + fixed_cost_s0
  weight_mains_gas, weight_electricity  shares of the restated energy part

Non-core rows keep their original values (energy = original cost, fixed = 0).

    python build_panels.py --root <original project> --overlay <overlay project> --index 0..295
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from extension import lad_list, tariffs
from restate import FIELDS, restate


def certificates(root, lad):
    from housing import identity_history
    from six_area_required_cost.sap import infer_method_versions, load_method_registry
    work = root / "intermediate"
    aliases = json.loads((work / "geography/source-lads.json").read_text())[lad]
    files = sorted(p for code in aliases for p in (work / "certificates").glob(
        "[0-9][0-9][0-9][0-9]/local_authority=" + code + "/*.parquet"))
    union, _ = identity_history(files, lad)
    parts = []
    for path in files:
        d = pq.ParquetFile(path).read(columns=FIELDS).to_pandas()
        d["certificate_number"] = d.certificate_number.str.strip()
        parts.append(d[d.certificate_number.isin(union.index)])
    x = pd.concat(parts, ignore_index=True).join(union, on="certificate_number", validate="one_to_one")
    registry = load_method_registry(root / "raw/context/required_cost_method_registry.csv")
    x[["method", "transition_flag"]] = infer_method_versions(x, registry).to_numpy()
    return x


def build(root, overlay, lad):
    final = overlay / "intermediate/housing-windows" / lad
    if (final / "inventory.json").is_file():
        return
    final.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="." + lad + "-", dir=final.parent))
    panel = pd.read_parquet(root / "intermediate/housing-windows" / lad / "properties.parquet")
    x = certificates(root, lad)
    by_primary = x.dropna(subset=["primary_property_id"]).set_index("primary_property_id")
    by_archive = x.dropna(subset=["archive_property_id"]).set_index("archive_property_id")
    if not (by_primary.index.is_unique and by_archive.index.is_unique):
        raise ValueError("Property identifiers are not unique in " + lad)
    fields = [c for c in ("energy_tariff", "heating_cost_current", "hot_water_cost_current", "lighting_cost_current",
                          "mainheat_description", "hotwater_description", "method")]
    joined = panel[["primary_property_id"]].join(by_primary[fields], on="primary_property_id")
    missing = joined.method.isna() & panel.archive_property_id.notna()
    if missing.any():
        alt = panel.loc[missing, ["archive_property_id"]].join(by_archive[fields], on="archive_property_id")
        joined.loc[missing, fields] = alt[fields].to_numpy()
    core_mask = panel.core_scenario_eligible.to_numpy(bool)
    if joined.loc[core_mask, "method"].isna().any():
        raise ValueError("Core dwelling without its certificate in " + lad)
    panel["rating_cost_s0"] = panel.structural_required_cost_index_s0
    panel["energy_cost_s0"] = panel.structural_required_cost_index_s0.astype(float)
    panel["fixed_cost_s0"] = 0.0
    info = {"lad": lad, "rows": len(panel), "core": int(core_mask.sum())}
    if core_mask.any():
        core = pd.concat([panel.loc[core_mask].reset_index(drop=True), joined.loc[core_mask, fields].reset_index(drop=True)], axis=1)
        bases, pinfo, mismatch, _ = restate(core, tariffs(root), pd.read_csv(Path(__file__).resolve().parents[1] / "data/tariffs/s0_multiregister.csv"))
        g, e, f = bases["restated"]
        energy = g + e
        w = np.where(energy > 0, g / np.where(energy > 0, energy, 1.0), core.weight_mains_gas.to_numpy(float))
        idx = panel.index[core_mask]
        panel.loc[idx, "energy_cost_s0"] = energy
        panel.loc[idx, "fixed_cost_s0"] = f
        panel.loc[idx, "weight_mains_gas"] = w
        panel.loc[idx, "weight_electricity"] = 1.0 - w
        panel.loc[idx, "structural_required_cost_index_s0"] = energy + f
        info.update({"weight_mismatch": mismatch, "energy_zero": int((energy <= 0).sum()),
                     "rating_cost_sum": float(core.structural_required_cost_index_s0.sum()), "restated_cost_sum": float((energy + f).sum())})
    panel.to_parquet(out / "properties.parquet", index=False, compression="zstd")
    shutil.copyfile(root / "intermediate/housing-windows" / lad / "inventory.json", out / "inventory.json")
    (out / "restatement.json").write_text(json.dumps(info))
    out.rename(final)
    print(json.dumps(info))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--overlay", type=Path, required=True)
    ap.add_argument("--index", type=int, required=True)
    a = ap.parse_args()
    build(a.root, a.overlay, lad_list(a.root)[a.index])
