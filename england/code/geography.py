"""Build the common England LSOA frame and postcode-linked tariff regions on CREATE."""

import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from epc_foundation.geography import LOOKUP_COLUMNS, _normalise_postcode_series
from six_area_income_context.inputs import load_msoa_income, load_official_fuel_poverty
from six_area_price_spine.geography import BOUNDARY_AMBIGUITY_METRES, load_dno_regions, load_gsp_regions


def postcode_lookup(raw):
    # The three ONS postcode formats should encode exactly the same key. This
    # permits one copy of each row instead of expanding the entire UK threefold.
    pieces = []
    for chunk in pd.read_csv(raw, usecols=LOOKUP_COLUMNS, dtype="string", chunksize=150000):
        keys = pd.concat([_normalise_postcode_series(chunk[c]) for c in ("pcds", "pcd7", "pcd8")], axis=1)
        best = keys.bfill(axis=1).iloc[:, 0]
        if ((keys.ne(best, axis="index") & keys.notna()).fillna(False)).any().any():
            raise ValueError("Differing normalized keys among ONS postcode formats")
        chunk["postcode_key"] = best
        chunk["postcode_match_source"] = keys.notna().idxmax(axis=1)
        chunk["_rank"] = chunk.postcode_match_source.map({"pcds": 0, "pcd7": 1, "pcd8": 2})
        chunk["postcode_active_flag"] = chunk.doterm.isna() | chunk.doterm.str.strip().isin(["", "0", "<NA>"])
        for col in ("dointr", "doterm"):
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(-1)
        pieces.append(chunk.loc[best.notna()].drop(columns=["pcds", "pcd7", "pcd8"]))
    all_codes = pd.concat(pieces, ignore_index=True).sort_values(
        ["postcode_key", "_rank", "postcode_active_flag", "dointr", "doterm", "ladcd", "lsoa21cd", "msoa21cd"],
        ascending=[True, True, False, False, False, True, True, True], kind="stable")
    canonical = all_codes.drop_duplicates("postcode_key").drop(columns=["dointr", "doterm", "_rank"])
    return canonical[canonical.ladcd.str.fullmatch(r"E(06|07|08|09)\d{6}", na=False)].copy()


def intersects_masks(geometry, x, y):
    masks = np.zeros(len(x), dtype=np.uint16)
    for index, shape in enumerate(geometry):
        shapely.prepare(shape)
        xmin, ymin, xmax, ymax = shape.bounds
        near = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
        if near.any():
            masks[near] |= shapely.intersects_xy(shape, x[near], y[near]).astype(np.uint16) << index
    return masks


def price_points(table, dno, gsp):
    xy = table[["oseast1m", "osnrth1m"]].apply(pd.to_numeric, errors="coerce")
    x, y = xy.oseast1m.to_numpy(float), xy.osnrth1m.to_numpy(float)
    d = intersects_masks(dno.geometry, x, y)
    g = intersects_masks(gsp.geometry, x, y)
    single_d = (d > 0) & ((d & (d - 1)) == 0)
    single_g = (g > 0) & ((g & (g - 1)) == 0)
    resolved = np.where(single_d, d, np.where(single_g & ((d & g) > 0), g, 0))
    flags = np.full(len(table), "unresolved", dtype=object)
    labels = np.full(len(table), None, dtype=object)
    for i, shape in enumerate(dno.geometry):
        use = (resolved == 1 << i) & single_g
        agree = use & (g == resolved)
        flags[agree] = "agreed"
        labels[agree] = dno.ofgem_region.iloc[i]
        different = np.flatnonzero(use & (g != resolved))
        if different.size:
            distance = shapely.distance(shapely.points(x[different], y[different]), shape.boundary)
            close = different[distance <= BOUNDARY_AMBIGUITY_METRES]
            flags[different] = "dno_gsp_disagreement"
            flags[close] = "boundary_agreement_rule"
            labels[close] = dno.ofgem_region.iloc[i]
    return pd.DataFrame({"postcode_key": _normalise_postcode_series(table.pcds),
                         "ofgem_region": labels, "price_region_status": flags})


def build(root):
    raw = root / "raw" / "context"
    final = root / "intermediate" / "geography"
    if (final / "inventory.json").exists():
        return
    out = Path(tempfile.mkdtemp(prefix=".geography-", dir=final.parent))
    lookup = postcode_lookup(raw / "PCD_OA21_LSOA21_MSOA21_LAD_FEB25_UK_LU.csv")
    crosswalk = pd.read_csv(raw / "gsp_ofgem_region_crosswalk.csv")
    dno = load_dno_regions(raw / "gb_dno_license_areas_20240503.geojson", crosswalk).sort_values("ofgem_region").reset_index(drop=True)
    gsp = load_gsp_regions(raw / "gsp_regions_20251204.zip", crosswalk).sort_values("ofgem_region").reset_index(drop=True)
    if not dno.ofgem_region.equals(gsp.ofgem_region):
        raise ValueError("Region labels differ in DNO and GSP")
    postcode_set = set(lookup.postcode_key)
    pieces = []
    with ZipFile(raw / "onspd_may_2026.zip") as archive:
        members = [n for n in archive.namelist() if n.startswith("Data/multi_csv/") and n.endswith(".csv")]
        if not members:
            raise ValueError("No ONSPD area files")
        for name in sorted(members):
            with archive.open(name) as stream:
                table = pd.read_csv(stream, encoding="latin1", usecols=["pcds", "east1m", "north1m"])
                table = table.rename(columns={"east1m": "oseast1m", "north1m": "osnrth1m"})
            keep = _normalise_postcode_series(table.pcds).isin(postcode_set)
            if keep.any():
                pieces.append(price_points(table.loc[keep].reset_index(drop=True), dno, gsp))
    regions = pd.concat(pieces, ignore_index=True).drop_duplicates()
    lookup = lookup.merge(regions, on="postcode_key", how="left", validate="one_to_one")
    # A unique postcode assignment can leave an LSOA with zero assigned postcodes.
    # Preserve the complete official geography, independently of matchable properties.
    raw_scope = pd.read_csv(raw / "PCD_OA21_LSOA21_MSOA21_LAD_FEB25_UK_LU.csv",
                            usecols=["lsoa21cd", "msoa21cd", "ladcd", "ladnm"], dtype="string", chunksize=200000)
    scope = pd.concat([part.dropna(subset=["lsoa21cd", "msoa21cd", "ladcd"]).drop_duplicates() for part in raw_scope],
                      ignore_index=True).drop_duplicates(["lsoa21cd", "msoa21cd", "ladcd"])
    print("Canonical English postcodes", len(lookup), "with tariff", int(lookup.ofgem_region.notna().sum()), flush=True)
    fp = load_official_fuel_poverty(raw / "fuel-poverty-sub-regional-2026-2024-data-tables.xlsx")
    income = load_msoa_income(raw / "datasetfinal.xlsx")
    scope = scope[scope.lsoa21cd.isin(fp.lsoa21cd)]
    scope = fp.merge(scope, on="lsoa21cd", how="left", validate="one_to_one")
    if scope.msoa21cd.isna().any() or scope.ladcd.isna().any():
        raise ValueError("Official LSOAs without a parent mapping: " + str(scope.loc[
            scope.msoa21cd.isna() | scope.ladcd.isna(), "lsoa21cd"].tolist()[:12]))
    # Join across administrative vintages by the unchanged LSOA21 identifier.
    # The Feb 2025 postcode lookup predates the South Yorkshire LAD recodes.
    # Keep both code systems and resolve property membership by postcode.
    pairs = scope[["fuel_poverty_source_ladcd", "ladcd"]].drop_duplicates()
    aliases = {lad: sorted(set(group.ladcd) | {lad}) for lad, group in pairs.groupby("fuel_poverty_source_ladcd")}
    (out / "source-lads.json").write_text(json.dumps(aliases, indent=2))
    changes = scope[scope.ladcd.ne(scope.fuel_poverty_source_ladcd)].copy()
    changes.groupby(["ladcd", "ladnm", "fuel_poverty_source_ladcd", "fuel_poverty_source_ladnm"]).size().rename("lsoas").reset_index().to_csv(out / "lad-vintage-crosswalk.csv", index=False)
    scope.rename(columns={"ladcd": "postcode_ladcd", "ladnm": "postcode_ladnm"}, inplace=True)
    scope["ladcd"] = scope.fuel_poverty_source_ladcd
    scope["ladnm"] = scope.fuel_poverty_source_ladnm
    official = scope.set_index("lsoa21cd")
    lookup["ladcd"] = lookup.lsoa21cd.map(official.ladcd).fillna(lookup.ladcd)
    lookup["ladnm"] = lookup.lsoa21cd.map(official.ladnm).fillna(lookup.ladnm)
    scope = scope.merge(income, on="msoa21cd", how="left", validate="many_to_one")
    scope.to_parquet(out / "lsoas.parquet", index=False)
    for lad, group in lookup.groupby("ladcd"):
        group.to_parquet(out / (lad + ".parquet"), index=False)
    lads = scope.ladcd.drop_duplicates().sort_values()
    (out / "lads.txt").write_text("\n".join(lads) + "\n")
    numbers = {"official_lsoas": len(scope), "lads": len(lads), "postcodes": len(lookup),
               "lsoas_with_changed_lad_codes": len(changes),
               "changed_lad_pairs": changes[["ladcd", "fuel_poverty_source_ladcd"]].drop_duplicates().to_dict("records"),
               "assigned_postcodes": int(lookup.ofgem_region.notna().sum()),
               "region_status": lookup.price_region_status.fillna("no_point").value_counts().to_dict(),
               "missing_income_anchor": int(scope.msoa_income_mean.isna().sum())}
    (out / "inventory.json").write_text(json.dumps(numbers, indent=2))
    out.rename(final)
    print(json.dumps(numbers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    build(p.parse_args().root)
