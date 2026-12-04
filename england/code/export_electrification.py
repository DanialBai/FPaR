"""Export the public heat-pump inputs from the CREATE collation and the restated neighbourhood frame."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd


def export(source, frame_path, destination):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    national_tables = ("national-tabulations.csv", "stock-groups.csv", "conversion-effects.csv")
    detailed = "neighbourhood-variants.parquet" in manifest["sha256"]
    if detailed:
        national_tables += ("variant-tabulations.csv", "variant-converted.csv", "conversion-effects-detail.csv", "break-even.csv")
    neighbourhood_files = ["neighbourhood-scenarios.parquet"]
    if detailed:
        neighbourhood_files.append("neighbourhood-variants.parquet")
    for name in (*national_tables, *neighbourhood_files):
        with (source / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"CREATE checksum mismatch for {name}")

    frame = pd.read_parquet(frame_path, columns=["lsoa21cd", "assessable"])
    eligible = frame.loc[frame.assessable, "lsoa21cd"]
    # National heating-group totals supply reach and probability. Local rankings use
    # burden components, mean burdens and threshold counts for the indicated tariffs.
    states = ["S0", "S3", "S7", "gas_3x", "electricity_3x", "gas_S0_electricity_S7", "S7_electricity_150"]
    counts = ["S0", "S7", "gas_3x", "electricity_3x", "gas_S0_electricity_S7"]
    cols = ["lsoa21cd", "scenario", "core_properties", "converted", "burden_gas_s0",
            "burden_electricity_s0", "burden_fixed_s0", *("p90_" + s for s in states),
            *("above10_" + s for s in counts)]
    areas = pd.read_parquet(source / "neighbourhood-scenarios.parquet", columns=cols)
    ranked = areas.loc[areas.lsoa21cd.isin(eligible)].sort_values(["scenario", "lsoa21cd"])
    sizes = ranked.groupby("scenario").size()
    if (ranked.duplicated(["scenario", "lsoa21cd"]).any() or not sizes.eq(len(eligible)).all()
            or set(sizes.index) != set(manifest["reach"])):
        raise ValueError("Incomplete area-by-scenario frame")

    destination.mkdir(parents=True, exist_ok=True)
    ranked.to_parquet(destination / "neighbourhood-rank-inputs.parquet", compression="zstd", index=False)
    if detailed:
        pool = pd.read_parquet(source / "neighbourhood-scenarios.parquet", columns=["lsoa21cd", "gas_houses"])
        pool = pool.loc[pool.lsoa21cd.isin(eligible)].drop_duplicates().sort_values("lsoa21cd")
        if pool.lsoa21cd.duplicated().any() or set(pool.lsoa21cd) != set(eligible):
            raise ValueError("Conversion pool must be fixed across scenarios and cover all ranked areas")
        columns = ["lsoa21cd", "variant", "converted", "burden_gas_s0", "burden_electricity_s0", "burden_fixed_s0"]
        variants = pd.read_parquet(source / "neighbourhood-variants.parquet", columns=columns)
        variants = variants.loc[variants.lsoa21cd.isin(eligible)].sort_values(["variant", "lsoa21cd"])
        if variants.duplicated(["variant", "lsoa21cd"]).any() or not variants.groupby("variant").size().eq(len(eligible)).all():
            raise ValueError("Incomplete neighbourhood conversion variants")
        pool.to_parquet(destination / "neighbourhood-conversion-pool.parquet", compression="zstd", index=False)
        variants.to_parquet(destination / "neighbourhood-variant-rank-inputs.parquet", compression="zstd", index=False)
    for name in (*national_tables, "manifest.json"):
        shutil.copyfile(source / name, destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("create_results", type=Path)
    parser.add_argument("neighbourhood_frame", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.create_results, args.neighbourhood_frame, args.destination)
