"""Regenerate the England figures and Table 1 from the public FPaR checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "code"))

import national_analysis as analysis
import national_figures as figures
import national_si as supplement
import national_values as values


def verify_files():
    manifest = json.loads((ROOT / "metadata/checksums.json").read_text(encoding="utf-8-sig"))
    shared = {"data/geography/study_lsoa.gpkg", "data/analysis/dynamic/regional_price_spine.csv"}
    required = {p.relative_to(ROOT).as_posix() for p in (HERE / "data").rglob("*")
                if p.suffix.lower() in {".csv", ".parquet", ".json", ".gpkg"}} | shared
    files = {name: value for name, value in manifest.items() if name.startswith("england/") or name in shared}
    if not required.issubset(files):
        raise ValueError(f"Unregistered release inputs: {sorted(required.difference(files))}")
    for name, digest in files.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Release checksum mismatch: {name}")
    print(f"Verified {len(files)} England and shared files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check the release and recalculate Table 1.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/england")
    parser.add_argument("--figure-7-python", metavar="PYTHON", help="Render Figure 7 with its original Matplotlib 3.9.4 environment.")
    args = parser.parse_args()
    if not analysis.PUBLIC_DATA:
        parser.error("Unset FUEL_RISK_ANALYSIS_ROOT to run with the public files.")
    verify_files()
    frame = analysis.neighbourhoods()
    assessable = frame[frame.assessable]
    table = values.region_table(frame, extension=True)
    expected = pd.read_csv(analysis.DERIVED / "table-1-regions.csv")
    pd.testing.assert_frame_equal(table, expected, check_dtype=False, rtol=1e-12, atol=1e-12)
    print(f"Table 1 matches the published values for all {len(table)} rows and {len(table.columns)} columns.", flush=True)
    if args.verify_only:
        return
    output = args.output.resolve()
    if output.is_relative_to(HERE) or output.is_relative_to(ROOT / "data"):
        parser.error("Choose an output directory outside the release inputs.")
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "table-1-regions.csv", index=False)
    (output / "area_context_response.tex").write_text(values.table_one(table, len(assessable)), encoding="utf-8")
    figures.configure_style()
    for number, draw in figures.FIGURES.items():
        if number == 7 and args.figure_7_python:
            subprocess.run([args.figure_7_python, "-E", "-s", str(HERE / "code/national_figures.py"),
                            "--only", "7", "--output", str(output)], check=True)
        else:
            draw(output)
            print(f"Figure {number} written.", flush=True)
    supplement.figures(output, {
        "frame": frame, "a": assessable, "lad": analysis.authorities(frame),
        "tabs": pd.read_csv(analysis.EXTENSION / "regional-tabulations.csv"),
        "weights": values.weight_sensitivity(assessable),
        "composition": pd.read_csv(analysis.DERIVED / "state-composition.csv"),
    })
    print(f"Supplementary Figures 1–5 written. Outputs are in {output}.", flush=True)


if __name__ == "__main__":
    main()
