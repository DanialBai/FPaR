"""France at national scale, step 1: from certificate pages to one table of homes per departement.

Usage:  python france_build.py DPE_DIR IRIS_FGB OUT_DIR [workers] [departements]

For every metropolitan departement this reads the certificate pages written by fetch_dpe_national.py and keeps one
row per home: the latest certificate of a dwelling, with its yearly final energy by carrier and the IRIS statistical
area that contains its address. Prices and incomes are applied later (france_analysis.py), so they can be changed
without repeating this step. It follows pilot_rhone.py with these changes: whole-building certificates are left out;
a home is identified by address, floor, door and floor area and only its latest certificate is kept; electricity
generated and used on site carries no cost; heating and hot-water energy are kept by carrier.
"""
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC = ["surface_habitable_logement", "annee_construction", "coordonnee_cartographique_x_ban", "coordonnee_cartographique_y_ban",
           "score_ban", "conso_5_usages_ef", "conso_chauffage_ef", "conso_ecs_ef", "conso_refroidissement_ef", "conso_eclairage_ef",
           "conso_auxiliaires_ef", "cout_total_5_usages"] + [
    f"{k}_energie_n{n}" for n in (1, 2, 3) for k in ("conso_5_usages_ef", "conso_chauffage_ef", "conso_ecs_ef", "cout_total_5_usages")]
ELECTRICITY, GAS, ON_SITE = "Électricité", "Gaz naturel", "Électricité d'origine renouvelable utilisée dans le bâtiment"
MAIN = {"Électricité": "electricity", ON_SITE: "electricity", "Gaz naturel": "gas", "Réseau de Chauffage urbain": "district_heat",
        "Fioul domestique": "oil", "GPL": "bottled_gas", "Propane": "bottled_gas", "Butane": "bottled_gas", "Charbon": "other"}
IRIS = None


def carrier(series):
    return series.map(lambda v: "none" if pd.isna(v) else ("electricity" if v == ELECTRICITY else "gas" if v == GAS else
                                                          "on_site" if v == ON_SITE else "other"))


def read_pages(folder):
    frames = []
    for f in sorted(glob.glob(str(folder / "p*.csv.gz"))):
        d = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
        d.columns = [c.strip().replace(" ", "_") for c in d.columns]  # the CSV export keeps spaces in five names
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build(args):
    dep, dpe_dir, out_dir = args
    import geopandas as gpd
    folder = Path(dpe_dir) / dep
    C = {"departement": dep, "download": json.loads((folder / "DONE").read_text()) if (folder / "DONE").exists() else None}
    d = read_pages(folder)
    C["certificates"] = len(d)
    if d.empty:
        return C
    d = d.drop_duplicates("numero_dpe")
    C["distinct_certificates"] = len(d)
    d = d[~d.numero_dpe.isin(set(d.numero_dpe_remplace.dropna()))]
    C["not_replaced"] = len(d)
    d = d[d.type_batiment.isin(["appartement", "maison"])].copy()
    C["dwelling_certificates"] = len(d)
    for c in NUMERIC:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.surface_habitable_logement.between(9, 400) & d.conso_5_usages_ef.gt(0)]
    C["valid_area_and_energy"] = len(d)
    # One home, one certificate: address, floor, door and floor area identify a dwelling; keep the latest.
    door = d.complement_adresse_logement.fillna("").str.lower().str.replace(r"[^0-9a-z]", "", regex=True)
    key = (d.identifiant_ban.fillna("no-address-" + d.numero_dpe) + "|" + d.type_batiment + "|" + d.numero_etage_appartement.fillna("")
           + "|" + door + "|" + d.surface_habitable_logement.round().astype(int).astype(str))
    d = d.assign(home=key).sort_values("date_etablissement_dpe").drop_duplicates("home", keep="last")
    C["latest_per_home"] = len(d)
    d = d[d.coordonnee_cartographique_x_ban.notna() & d.coordonnee_cartographique_y_ban.notna() & d.score_ban.ge(.5)].copy()
    C["geocoded"] = len(d)
    # Yearly final energy by carrier (kWh): all five uses, heating, hot water.
    for use, stem in (("", "conso_5_usages_ef"), ("_heating", "conso_chauffage_ef"), ("_hot_water", "conso_ecs_ef")):
        for k in ("electricity", "gas", "on_site", "other"):
            d[f"kwh_{k}{use}"] = 0.0
        for n in (1, 2, 3):
            kind = carrier(d[f"type_energie_n{n}"])
            q = d[f"{stem}_energie_n{n}"].fillna(0)
            for k in ("electricity", "gas", "on_site", "other"):
                d[f"kwh_{k}{use}"] += q.where(kind.eq(k), 0)
    d["by_carrier_over_total"] = (d.kwh_electricity + d.kwh_gas + d.kwh_on_site + d.kwh_other) / d.conso_5_usages_ef
    d["main_heating"] = d.type_energie_principale_chauffage.map(MAIN).fillna(
        d.type_energie_principale_chauffage.map(lambda v: "none" if pd.isna(v) else "wood" if str(v).startswith("Bois") else "other"))
    d["core"] = d.kwh_other.eq(0) & (d.kwh_electricity + d.kwh_gas).gt(0) & d.main_heating.isin(["electricity", "gas"])
    C["core_gas_electricity"] = int(d.core.sum())
    generator = d.type_generateur_chauffage_principal.fillna("")
    d["heat_pump"] = generator.str.startswith("PAC")
    d["storage_heater"] = generator.str.contains("accumulation", case=False)
    d["flat"] = d.type_batiment.eq("appartement")
    d["collective_heating"] = d.type_installation_chauffage.isin(["collectif", "mixte (collectif-individuel)"])
    d["from_building_certificate"] = d.methode_application_dpe.fillna("").str.contains("partir des donn")
    d["built_after_1988"] = d.periode_construction.isin(["1989-2000", "2001-2005", "2006-2012", "2013-2021", "après 2021"])
    d["label_efg"] = d.etiquette_dpe.isin(["E", "F", "G"])
    d["year"] = d.date_etablissement_dpe.str[:4]
    pts = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.coordonnee_cartographique_x_ban, d.coordonnee_cartographique_y_ban), crs=2154)
    polygons = IRIS[IRIS.dep.eq(dep)]
    j = gpd.sjoin(pts, polygons[["iris", "geometry"]], predicate="within", how="left").drop(columns=["index_right", "geometry"])
    j = j[~j.index.duplicated()]
    C["in_an_iris_of_the_departement"] = int(j.iris.notna().sum())
    C["core_in_an_iris"] = int((j.iris.notna() & j.core).sum())
    C["main_heating_all"] = j.main_heating.value_counts().to_dict()
    C["carrier_sum_over_total_median"] = float(j.by_carrier_over_total.median())
    keep = ["numero_dpe", "iris", "code_insee_ban", "year", "core", "main_heating", "flat", "heat_pump", "storage_heater", "collective_heating",
            "from_building_certificate", "built_after_1988", "label_efg", "etiquette_dpe", "periode_construction", "version_dpe",
            "surface_habitable_logement", "score_ban", "conso_5_usages_ef", "cout_total_5_usages"] + [
        c for c in j.columns if c.startswith("kwh_")]
    out = j.loc[j.iris.notna(), keep].copy()
    out["departement"] = dep
    for c in [c for c in out.columns if c.startswith("kwh_")] + ["surface_habitable_logement", "score_ban", "conso_5_usages_ef", "cout_total_5_usages"]:
        out[c] = out[c].astype("float32")
    out.to_parquet(Path(out_dir) / f"homes_{dep}.parquet", index=False)
    return C


def main():
    global IRIS
    import pyogrio
    dpe_dir, fgb, out_dir = sys.argv[1:4]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    deps = sys.argv[5].split(",") if len(sys.argv) > 5 else sorted(p.name for p in Path(dpe_dir).iterdir() if (p / "DONE").exists())
    clean = lambda s: s.astype(str).str.replace(r"[\[\]'\" ]", "", regex=True)
    IRIS = pyogrio.read_dataframe(fgb, columns=["iris_code", "dep_code", "com_code", "iris_type"]).to_crs(2154)
    IRIS["iris"], IRIS["dep"] = clean(IRIS.iris_code), clean(IRIS.dep_code)
    IRIS[["iris", "dep", "com_code", "iris_type"]].assign(com_code=clean(IRIS.com_code), iris_type=clean(IRIS.iris_type)).to_csv(
        Path(out_dir) / "iris_list.csv", index=False)
    with Pool(workers) as pool:  # workers inherit the polygons
        counts = pool.map(build, [(dep, dpe_dir, out_dir) for dep in deps])
    pd.DataFrame([{k: v for k, v in c.items() if not isinstance(v, dict)} for c in counts]).to_csv(Path(out_dir) / "attrition_by_departement.csv", index=False)
    (Path(out_dir) / "attrition_by_departement.json").write_text(json.dumps(counts, indent=1, default=float, ensure_ascii=False))
    total = pd.DataFrame([{k: v for k, v in c.items() if isinstance(v, (int, float))} for c in counts]).sum(numeric_only=True)
    print(total.astype(int).to_string())


if __name__ == "__main__":
    main()
