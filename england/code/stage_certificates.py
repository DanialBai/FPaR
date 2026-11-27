"""Partition the official bulk EPC archive for the June 2026 back-cast, with bounded memory."""

import argparse
import csv
import fcntl
import io
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as acsv
import pyarrow.parquet as pq

from epc_foundation.config import CERTIFICATE_SOURCE_COLUMNS
from epc_foundation.normalise import coalesce_certificate_datetime


def stage(root, year):
    raw = root / "raw/domestic-csv.zip"
    if not raw.with_suffix(".zip.sha256").is_file():
        raise ValueError("Complete intake checksum before reading certificates")
    parent = root / "intermediate/certificates"
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / str(year)
    if (final / "inventory.json").is_file():
        print("Verified staged year already present", year)
        return
    out = Path(tempfile.mkdtemp(prefix=f".{year}-", dir=parent))
    counts = {"source_rows": 0, "english_lad_rows": 0, "retained": 0, "after_cutoff": 0,
              "undated": 0, "english_country_outside_lad_codes": 0}
    member = f"certificates-{year}.csv"
    writers = {}
    n_buckets = 12
    try:
        with ZipFile(raw) as archive:
            with archive.open(member) as stream:
                header = next(csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
            if tuple(header) != CERTIFICATE_SOURCE_COLUMNS:
                raise ValueError(f"Unexpected header in {member}")
            with archive.open(member) as stream:
                reader = acsv.open_csv(stream, read_options=acsv.ReadOptions(block_size=8 << 20, use_threads=False),
                                       parse_options=acsv.ParseOptions(newlines_in_values=True),
                                       convert_options=acsv.ConvertOptions(column_types={n: pa.string() for n in header},
                                                                           strings_can_be_null=True, null_values=[""]))
                for batch in reader:
                    start = counts["source_rows"] + 2
                    counts["source_rows"] += len(batch)
                    table = pa.Table.from_batches([batch])
                    mask = pc.fill_null(pc.match_substring_regex(table["local_authority"], r"^E(06|07|08|09)[0-9]{6}$"), False)
                    country = pc.fill_null(pc.equal(pc.utf8_lower(table["country"]), "england"), False)
                    counts["english_country_outside_lad_codes"] += pc.sum(pc.and_(country, pc.invert(mask))).as_py() or 0
                    table = table.append_column("source_row_number", pa.array(range(start, start + len(table)))).filter(mask)
                    counts["english_lad_rows"] += len(table)
                    if not len(table):
                        continue
                    dates = coalesce_certificate_datetime(table.select(["lodgement_datetime", "lodgement_date", "inspection_date"]).to_pandas())
                    counts["after_cutoff"] += int((dates > "2026-06-30").sum())
                    counts["undated"] += int(dates.isna().sum())
                    table = table.filter(pa.array(dates.notna() & (dates <= "2026-06-30")))
                    counts["retained"] += len(table)
                    # Twelve concurrently open writers bound memory independently of LAD count.
                    bucket = pc.cast(pc.utf8_slice_codeunits(table["local_authority"], start=3), pa.int32()).to_numpy() % n_buckets
                    for b in np.unique(bucket):
                        if b not in writers:
                            writers[b] = pq.ParquetWriter(out / f".bucket-{b}.pq", table.schema, compression="zstd",
                                                         use_dictionary=False, write_statistics=False)
                        writers[b].write_table(table.filter(pa.array(bucket == b)))
    finally:
        for writer in writers.values():
            writer.close()
    recovered = 0
    for file in sorted(out.glob(".bucket-*.pq")):
        writers = {}
        try:
            for batch in pq.ParquetFile(file).iter_batches(batch_size=16000, use_threads=False):
                table = pa.Table.from_batches([batch])
                lad = table["local_authority"]
                body = table.drop(["local_authority"])
                for scalar in pc.unique(lad):
                    code = scalar.as_py()
                    if code not in writers:
                        directory = out / ("local_authority=" + code)
                        directory.mkdir(exist_ok=True)
                        writers[code] = pq.ParquetWriter(directory / "part-0.parquet", body.schema, compression="zstd",
                                                        use_dictionary=False, write_statistics=False)
                    subset = body.filter(pc.equal(lad, code))
                    writers[code].write_table(subset)
                    recovered += len(subset)
        finally:
            for writer in writers.values():
                writer.close()
        file.unlink()  # Only an owned, fully consumed temporary bucket.
    if recovered != counts["retained"] or recovered + counts["undated"] + counts["after_cutoff"] != counts["english_lad_rows"]:
        raise ValueError("Retained records do not reconcile to source")
    (out / "inventory.json").write_text(json.dumps({"year": year, **counts}, indent=2))
    out.rename(final)
    print(json.dumps({"year": year, **counts}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True, choices=range(2008, 2027))
    args = parser.parse_args()
    locks = args.root / "intermediate/certificates"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f".{args.year}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        stage(args.root, args.year)
