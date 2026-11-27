"""Fetch the two public national lookup tables directly into the CREATE raw directory."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

NOMIS = "https://www.nomisweb.co.uk/api/v01/dataset/NM_605_1.data.csv"
RUC = ("https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
       "LSOA21_RUC21_EW_LU/FeatureServer/0/query")


def read(url, params):
    with urlopen(url + "?" + urlencode(params), timeout=90) as response:
        return response.read()


def acquire(root):
    raw = root / "raw/context"
    nomis = raw / "nomis-england-wales-households.csv"
    if not nomis.exists():
        offset, rows = 0, []
        while True:
            data = read(NOMIS, {"geography": "TYPE298", "date": "latest", "rural_urban": 0, "cell": 0,
                                "measures": 20100, "select": "geography_code,geography_name,obs_value",
                                "recordoffset": offset, "recordlimit": 25000})
            batch = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
            rows.extend(batch)
            if len(batch) < 25000:
                break
            offset += len(batch)
        frame = pd.DataFrame(rows)
        if not frame.GEOGRAPHY_CODE.is_unique or len(frame) != 34753:
            raise ValueError("Incomplete Nomis pagination")
        temp = nomis.with_suffix(".tmp")
        frame.to_csv(temp, index=False)
        os.replace(temp, nomis)
    households = pd.read_csv(nomis).set_index("GEOGRAPHY_CODE").OBS_VALUE
    old = pd.read_csv(raw / "nomis_ks105ew_households_relevant_lsoa11.csv").set_index("GEOGRAPHY_CODE").OBS_VALUE
    if len(households) != 34753 or not households.index.is_unique or not households.reindex(old.index).eq(old).all():
        raise ValueError("The national Census extract does not match the original lookup")

    ruc = raw / "ons-rural-urban-lsoa21.csv"
    if not ruc.exists():
        base = {"where": "1=1", "f": "json"}
        expected = json.loads(read(RUC, {**base, "returnCountOnly": "true"}))["count"]
        rows = []
        while len(rows) < expected:
            batch = json.loads(read(RUC, {**base, "orderByFields": "ObjectId", "resultOffset": len(rows),
                                     "resultRecordCount": 2000, "returnGeometry": "false",
                                     "outFields": "LSOA21CD,RUC21CD,RUC21NM,Urban_rural_flag"}))
            page = [f["attributes"] for f in batch["features"]]
            if not page:
                raise ValueError("Incomplete RUC pagination")
            rows.extend(page)
        table = pd.DataFrame(rows)
        if len(table) != expected or not table.LSOA21CD.is_unique or table.isna().any().any():
            raise ValueError("Incomplete ONS classification")
        temp = ruc.with_suffix(".tmp")
        table.to_csv(temp, index=False)
        os.replace(temp, ruc)
    table = pd.read_csv(ruc)
    england = table[table.LSOA21CD.str.startswith("E")]
    if not table.LSOA21CD.is_unique or len(england) != 33755:
        raise ValueError("Rural/urban lookup does not cover the English 2021 LSOAs")
    result = {"nomis_counts": len(households), "six_area_benchmark_matches": len(old),
              "ruc_england": len(england), "ruc_categories": england.Urban_rural_flag.value_counts().to_dict(),
              "sources": [NOMIS, RUC], "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (nomis, ruc)}}
    (root / "logs/public-inputs.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    acquire(parser.parse_args().root)
