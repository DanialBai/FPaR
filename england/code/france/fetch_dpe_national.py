"""Download the French energy certificates (ADEME, existing dwellings since July 2021) for metropolitan France.

Usage:  python fetch_dpe_national.py OUT_DIR [--workers 2] [--departements 69,75]

One folder per departement, one gzipped CSV file per page of 10,000 certificates. The download can be stopped and
started again: a finished departement has a DONE file, and an unfinished one resumes from the address of its next page.
The API has no bulk file and slows parallel requests, so two workers are the default.
"""
import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://data.ademe.fr/data-fair/api/v1/datasets/dpe03existant"
FIELDS = [
    # identity and method
    "numero_dpe", "numero_dpe_remplace", "numero_dpe_immeuble_associe", "date_etablissement_dpe", "version_dpe",
    "methode_application_dpe", "id_rnb",
    # dwelling and building
    "type_batiment", "annee_construction", "periode_construction", "type_installation_chauffage", "type_installation_ecs",
    "nombre_appartement", "surface_habitable_logement", "surface_habitable_immeuble", "typologie_logement",
    "numero_etage_appartement", "complement_adresse_logement", "etiquette_dpe", "etiquette_ges",
    # location
    "code_insee_ban", "code_departement_ban", "identifiant_ban", "coordonnee_cartographique_x_ban",
    "coordonnee_cartographique_y_ban", "score_ban", "zone_climatique",
    # final energy by use
    "conso_5_usages_ef", "conso_chauffage_ef", "conso_ecs_ef", "conso_refroidissement_ef", "conso_eclairage_ef",
    "conso_auxiliaires_ef",
    # final energy and certificate cost by energy carrier
    "type_energie_n1", "conso_5_usages_ef_energie_n1", "conso_chauffage_ef_energie_n1", "conso_ecs_ef_energie_n1",
    "cout_total_5_usages_energie_n1",
    "type_energie_n2", "conso_5_usages_ef_energie_n2", "conso_chauffage_ef_energie_n2", "conso_ecs_ef_energie_n2",
    "cout_total_5_usages_energie_n2",
    "type_energie_n3", "conso_5_usages_ef_energie_n3", "conso_chauffage_ef_energie_n3", "conso_ecs_ef_energie_n3",
    "cout_total_5_usages_energie_n3",
    "cout_total_5_usages",
    # heating and hot-water systems, on-site generation
    "type_energie_principale_chauffage", "type_generateur_chauffage_principal", "type_energie_principale_ecs",
    "electricite_pv_autoconsommee", "presence_production_pv",
]
# Metropolitan departements: 01-95 without 20, plus 2A and 2B.
DEPARTEMENTS = [f"{i:02d}" for i in range(1, 96) if i != 20] + ["2A", "2B"]
HEADERS = {"User-Agent": "research-client/1.0"}


def get(url, tries=8):
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=300)
            if r.status_code == 200:
                return r
            wait = 20 * (attempt + 1) if r.status_code in (429, 500, 502, 503, 504) else 10
        except requests.RequestException:
            wait = 20 * (attempt + 1)
        time.sleep(wait)
    raise RuntimeError(f"no answer after {tries} tries: {url[:120]}")


def expected(dep):
    r = get(f"{BASE}/lines?size=0&qs=code_departement_ban:{dep}")
    return int(r.json()["total"])


def fetch(dep, out):
    d = out / dep
    d.mkdir(parents=True, exist_ok=True)
    if (d / "DONE").exists():
        return dep, json.loads((d / "DONE").read_text())["rows"], "already complete"
    state = d / "state.json"
    if state.exists():
        s = json.loads(state.read_text())
        url, page, rows, total = s["next"], s["page"], s["rows"], s["expected"]
    else:
        total = expected(dep)
        url = f"{BASE}/lines?size=10000&format=csv&qs=code_departement_ban:{dep}&select={','.join(FIELDS)}"
        page, rows = 0, 0
    while url:
        r = get(url)
        text = r.content
        n = max(text.count(b"\n") - 1, 0) if text else 0  # counted again exactly by the build step
        if n <= 0:
            break
        with gzip.open(d / f"p{page:04d}.csv.gz", "wb") as f:
            f.write(text)
        page, rows = page + 1, rows + n
        url = r.links.get("next", {}).get("url")
        state.write_text(json.dumps({"next": url, "page": page, "rows": rows, "expected": total}))
    (d / "DONE").write_text(json.dumps({"rows": rows, "pages": page, "expected": total,
                                        "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    return dep, rows, f"expected {total}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--departements", default="")
    a = p.parse_args()
    out = Path(a.out)
    deps = a.departements.split(",") if a.departements else DEPARTEMENTS
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        for dep, rows, note in pool.map(lambda x: fetch(x, out), deps):
            print(f"{time.strftime('%H:%M:%S')} departement {dep}: {rows} line breaks ({note}); elapsed {time.time() - t0:.0f}s", flush=True)
    print("all departements done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
