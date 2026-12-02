"""Reproduce the restated fuel-price study in England, France and the United States."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
CODE = HERE / "code"
REFERENCE = HERE / "reference"
sys.path.insert(0, str(CODE))

import check_results
import national_analysis as analysis
import national_figures as graphics
import national_si as supplement

FIGURES = [
    ("fig_v1_01_2027_shock", "figure-1"),
    ("fig_v1_02_hidden_map", "figure-2"),
    ("fig_v1_03_fuel_turnover", "figure-3"),
    ("fig_v1_04_mechanism", "figure-4"),
    ("fig_v1_05_transfer", "figure-5"),
    ("fig_v1_06_electrification", "figure-6"),
    ("fig_s03_continuous_gap", "supplementary-figure-1"),
    ("fig_s05_official_rule", "supplementary-figure-2"),
    ("fig_s02_exposure_distributions", "supplementary-figure-3"),
    ("fig_s_systems", "supplementary-figure-4"),
]


def verify_files():
    manifest = json.loads((ROOT / "metadata/checksums.json").read_text(encoding="utf-8-sig"))
    shared = {"data/geography/study_lsoa.gpkg", "data/analysis/dynamic/regional_price_spine.csv"}
    required = {p.relative_to(ROOT).as_posix() for p in HERE.rglob("*") if p.is_file()
                and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo", ".tmp"}} | shared
    registered = {p for p in manifest if p.startswith("england/") or p in shared}
    if registered != required:
        raise ValueError(f"Release inventory differs: {sorted(required ^ registered)}")
    for name in sorted(registered):
        with (ROOT / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest[name]:
                raise ValueError(f"Release checksum mismatch: {name}")
    print(f"Verified {len(registered)} release and shared files.", flush=True)


def run(script, *arguments, python=sys.executable):
    # The French and US programs use their data subdirectories relative to the working directory.
    command = [str(python), "-X", "utf8", str(CODE / script), *(str(v) for v in arguments)]
    process = subprocess.run(command, cwd=DATA, capture_output=True, encoding="utf-8", errors="replace")
    if process.returncode:
        raise RuntimeError(f"{script} failed.\n{process.stderr}\n{process.stdout[-1200:]}")


def check_nested(actual, expected, name):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Different fields in {name}")
        for key, value in expected.items():
            check_nested(actual[key], value, f"{name}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Different lengths in {name}")
        for index, value in enumerate(expected):
            check_nested(actual[index], value, f"{name}[{index}]")
    elif isinstance(expected, (int, float)):
        # The bivariate Gaussian CDF used for predicted turnover is a numerical integral.
        tol = 0.00005 if ("rule_validation" in name and any(x in name for x in
                           ("predicted", "pearson", "spearman", "error"))) else 1e-10
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tol, err_msg=name)
    elif actual != expected:
        raise ValueError(f"Different value for {name}: {actual!r} vs {expected!r}")


def prepare_results(work, recompute):
    summaries = DATA / "summaries"
    if not recompute:
        for path in summaries.iterdir():
            shutil.copyfile(path, work / path.name)
        return
    run("v1_analysis.py", DATA, work)
    run("systems_england.py", DATA, work)
    for path in sorted(summaries.iterdir()):
        actual = work / path.name
        if path.suffix == ".json":
            check_nested(json.loads(actual.read_text(encoding="utf-8")),
                         json.loads(path.read_text(encoding="utf-8")), path.stem)
        else:
            source, rebuilt = pd.read_csv(path), pd.read_csv(actual)
            rule = [col for col in source if col.startswith("rule_")]
            pd.testing.assert_frame_equal(source.drop(columns=rule), rebuilt.drop(columns=rule), rtol=1e-10, atol=1e-10)
            if rule:
                np.testing.assert_allclose(source[rule], rebuilt[rule], atol=5e-5, rtol=0)
    print("Recalculated the English summaries, sensitivity curves and local system results.", flush=True)


def table_rows(path):
    body = path.read_text(encoding="utf-8-sig").split("\\midrule\n", 1)[1].split("\\bottomrule", 1)[0]
    return [[cell.strip() for cell in line.strip()[:-2].split(" & ")]
            for line in body.splitlines() if line.strip().endswith(r"\\")]


def build_tables(work):
    tables = work / "table-calculations"
    tables.mkdir()
    analyses = supplement.build_tables(tables)
    run("v1_tables.py", work, tables)
    run("systems_values.py", work, work / "country-values.tex", tables)
    run("restatement_table.py", DATA / "sensitivity/national-restatement.csv", tables / "table_restatement.tex")
    heat = work / "heat-pumps"
    run("electrification_analysis.py", DATA / "electrification", DATA, heat)
    run("electrification_values.py", heat, heat / "values.tex", tables)
    published = (REFERENCE / "values_electrification.tex").read_text(encoding="utf-8").splitlines()
    calculated = (heat / "values.tex").read_text(encoding="utf-8").splitlines()
    if [v for v in calculated if v.startswith(r"\newcommand")] != [v for v in published if v.startswith(r"\newcommand")]:
        raise ValueError("Heat-pump values differ from the manuscript")
    pd.testing.assert_frame_equal(pd.read_csv(heat / "map_shift_by_share.csv"),
                                  pd.read_csv(REFERENCE / "figure-6-map-shift.csv"), rtol=1e-10, atol=1e-12)
    print("Recalculated heat-pump exposure and hotspot turnover, including the Figure 6c intervals.", flush=True)
    references = sorted((REFERENCE / "tables").glob("*.tex"))
    if [p.name[:2] for p in references] != [f"{n:02d}" for n in range(1, 18)]:
        raise ValueError("Expected Supplementary Tables 1–17 in manuscript order")
    for ref in references:
        calculated = tables / ("table_" + ref.stem.split("-", 1)[1] + ".tex")
        actual, expected = table_rows(calculated), table_rows(ref)
        if actual != expected:
            index = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
            raise ValueError(f"Supplementary Table {ref.name[:2]}, row {index + 1} differs: "
                             f"{actual[index:index + 1]} vs {expected[index:index + 1]}")
    print("All numerical rows match Supplementary Tables 1–17, including confidence intervals and correlations.", flush=True)
    return analyses


def draw_figures(work, analyses, panel_python):
    rendered = work / "figures"
    graphics.configure_style()
    graphics.threshold_panel(work)
    supplement.figures(rendered, analyses)
    run("v1_figures.py", DATA, work, work, rendered)
    if panel_python:
        run("systems_figure.py", work, rendered, "--panel-a-only", python=panel_python)
        run("systems_figure.py", work, rendered, "--panel-a-file", rendered / "panel-a.pdf")
    else:
        run("systems_figure.py", work, rendered)
    run("electrification_figure.py", work / "heat-pumps", rendered)
    return rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check data, hotspot counts, country rankings and table rows.")
    parser.add_argument("--recompute", action="store_true", help="Recalculate English scenario and local-system summaries from neighbourhoods.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/england")
    parser.add_argument("--panel-a-python", type=Path, metavar="PYTHON", help="Use the original Matplotlib 3.9.4 renderer for Figure 5a.")
    args = parser.parse_args()
    if not analysis.PUBLIC_DATA:
        parser.error("Unset FUEL_RISK_ANALYSIS_ROOT to reproduce this release.")
    output = args.output.resolve()
    if not args.verify_only and (output == ROOT or (output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "outputs"))):
        parser.error("Choose an output directory under outputs/ or outside the release.")
    verify_files()
    check_results.verify_england(DATA, analysis.neighbourhoods())
    check_results.verify_countries(DATA)
    with tempfile.TemporaryDirectory(prefix="fpar-restated-") as directory:
        work = Path(directory)
        prepare_results(work, args.recompute)
        analyses = build_tables(work)
        if args.verify_only:
            return
        rendered = draw_figures(work, analyses, args.panel_a_python.resolve() if args.panel_a_python else None)
        output.mkdir(parents=True, exist_ok=True)
        for source, name in FIGURES:
            for suffix in (".pdf", ".png"):
                folder = rendered if (rendered / (source + suffix)).exists() else work
                shutil.copyfile(folder / (source + suffix), output / (name + suffix))
        tables = output / "supplementary-tables"
        tables.mkdir(exist_ok=True)
        # The previous release used numbers 15 and 16 for the last two tables.
        for previous, current in (("15-coverage.tex", "16-coverage.tex"), ("16-restatement.tex", "17-restatement.tex")):
            old = tables / previous
            if old.is_file() and old.read_bytes() == (REFERENCE / "tables" / current).read_bytes():
                old.unlink()
        for ref in sorted((REFERENCE / "tables").glob("*.tex")):
            shutil.copyfile(ref, tables / ref.name)
        shutil.copyfile(REFERENCE / "table-values.tex", tables / "table-values.tex")
    print(f"Six main figures, four supplementary figures and seventeen supplementary tables written to {output}.", flush=True)


if __name__ == "__main__":
    main()
