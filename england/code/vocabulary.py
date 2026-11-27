"""Audit the technical EPC labels in a reduced two-column scan of each dated year."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pyarrow.compute as pc
import pyarrow.parquet as pq


def inventory(root, year):
    result = {}
    for field in ["main_fuel", "hotwater_description"]:
        values = Counter()
        for file in sorted((root / "intermediate/certificates" / str(year)).glob("local_authority=*/*.parquet")):
            counts = pc.value_counts(pq.ParquetFile(file).read(columns=[field])[field]).to_pylist()
            values.update({row["values"]: row["counts"] for row in counts if row["values"] is not None})
        result[field] = dict(values.most_common())
    path = root / "intermediate/vocabulary"
    path.mkdir(exist_ok=True)
    (path / f"{year}.json").write_text(json.dumps(result, ensure_ascii=False))
    print(year, {k:len(v) for k,v in result.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--year", type=int, required=True)
    a = p.parse_args()
    inventory(a.root,a.year)
