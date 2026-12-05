"""Reproduce the restated fuel-price study in England, France and the United States."""

import argparse
import hashlib
import json
import re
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

MAIN_FIGURES = ["fig_v2_01_price_cases", "fig_v2_02_hidden_map", "fig_v2_03_stress_tests",
                "fig_v2_04_mechanism", "fig_v2_05_transfer", "fig_v2_06_conversion"]
SUPPLEMENTARY_FIGURES = ["fig_v2_s_hotspot_quadrants", "fig_s03_continuous_gap", "fig_s05_official_rule",
                         "fig_v2_s_turnover_curve", "fig_v2_s_exposure_distributions", "fig_v2_s_regional_profiles",
                         "fig_v2_s_systems", "fig_v2_s_conversion_performance", "fig_v2_s_retail_price_moves"]
FIGURES = [(stem, f"figure-{i}") for i, stem in enumerate(MAIN_FIGURES, 1)]
FIGURES += [(stem, f"supplementary-figure-{i}") for i, stem in enumerate(SUPPLEMENTARY_FIGURES, 1)]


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
    # The conversion-order table has two independent tabular environments.
    rows = []
    for part in path.read_text(encoding="utf-8-sig").split(r"\bottomrule")[:-1]:
        body = part.split("\\midrule\n", 1)[1]
        rows.extend([[cell.strip() for cell in re.split(r"(?<!\\)&", line.strip()[:-2])]
                     for line in body.splitlines() if line.strip().endswith(r"\\")])
    if not rows:
        raise ValueError(f"No numerical rows found in {path}")
    return rows


def verify_macros(path):
    def macros(p):
        return [line for line in p.read_text(encoding="utf-8-sig").splitlines() if line.startswith(r"\newcommand")]
    expected = macros(REFERENCE / path.name)
    if not expected or macros(path) != expected:
        raise ValueError(f"Manuscript values differ in {path.name}")


def prepare_retail(work, recompute):
    archived = DATA / "retail"
    source = archived
    if recompute:
        source = work / "retail"
        run("retail_strip_compute.py", "--raw", archived / "raw", "--output", source)
        table = "retail_relative_price_moves.csv"
        pd.testing.assert_frame_equal(pd.read_csv(source / table), pd.read_csv(archived / table), check_exact=True)
        summary = "retail_strip_summary.json"
        if json.loads((source / summary).read_text(encoding="utf-8")) != json.loads((archived / summary).read_text(encoding="utf-8")):
            raise ValueError("Eurostat or EIA retail price summaries differ from the archive.")
    run("retail_values.py", source, work / "values_retail.tex")
    verify_macros(work / "values_retail.tex")
    print("Verified the 20 retail price values used in the manuscript and supplement.", flush=True)
    return source


def main_table(work):
    cases = json.loads((work / "cases_results.json").read_text(encoding="utf-8"))
    housing = json.loads((work / "v5_results.json").read_text(encoding="utf-8"))
    heat = json.loads((DATA / "electrification/manifest.json").read_text(encoding="utf-8"))
    result = {}
    for state in ("S0", "S3", "S4", "S6d", "S7"):
        tariff = cases["dated_states"][state]
        turnover = cases["points"][state.lower()]["replaced_since_2021"]["mean"]
        result[state] = {
            "Price case": str(tariff["case"]),
            "Gas unit rate (2021 = 1)": f"{tariff['gas']:.1f}",
            "Electricity unit rate (2021 = 1)": f"{tariff['electricity']:.1f}",
            "Relative price move": f"{tariff['relative_price_move']:.2f}",
            "Electricity-to-gas price per kWh": f"{tariff['price_ratio']:.1f}",
            "Heat-pump-to-gas-boiler heat cost": f"{tariff['price_ratio'] * heat['eta'] / heat['spf_central']:.2f}",
            "Homes at high burden (%)": f"{100 * tariff['homes_high']:.1f}",
            "Homes at high burden in the least electric neighbourhoods (%)": f"{100 * housing['homes_high_least_electric'][state]:.0f}",
            "Homes at high burden in the most electric neighbourhoods (%)": f"{100 * housing['homes_high_most_electric'][state]:.0f}",
            "Most exposed quarter replaced since 2021 (%)": f"{100 * turnover:.0f}",
            "Most electric neighbourhoods in the most exposed quarter (%)": f"{100 * housing['most_electric_on_list'][state]:.0f}",
        }
    calculated = pd.DataFrame(result).rename_axis("Measure")
    pd.testing.assert_frame_equal(calculated, pd.read_csv(REFERENCE / "table-1.csv", dtype=str, index_col="Measure"))
    calculated.to_csv(work / "table-1.csv")


def build_tables(work):
    tables = work / "table-calculations"
    tables.mkdir()
    analyses = supplement.build_tables(tables)
    run("v1_tables.py", work, tables)
    run("systems_values.py", work, work / "country-values.tex", tables)
    run("restatement_table.py", DATA / "sensitivity/national-restatement.csv", tables / "table_restatement.tex")

    heat = work / "heat-pumps"
    for script in ["electrification_analysis.py", "electrification_detail_analysis.py"]:
        run(script, DATA / "electrification", DATA, heat)
    run("electrification_values.py", heat, heat / "values_electrification.tex", tables)
    run("electrification_detail_values.py", heat, heat / "values_electrification_detail.tex", tables)
    verify_macros(heat / "values_electrification.tex")
    verify_macros(heat / "values_electrification_detail.tex")
    pd.testing.assert_frame_equal(pd.read_csv(heat / "map_shift_by_share.csv"),
                                  pd.read_csv(REFERENCE / "figure-6-map-shift.csv"), rtol=1e-10, atol=1e-12)

    for script in ["v4_analysis.py", "v5_analysis.py"]:
        run(script, DATA, work)
    run("cases_analysis.py", DATA, work, DATA / "electrification")
    run("v4_values.py", work, work / "values_v4.tex", tables)
    run("v5_values.py", work, work / "values_v5.tex")
    run("cases_values.py", work, work / "values_cases.tex")
    run("systems_dated.py", work, work / "values_systems_dated.tex", tables)
    for name in ["v4", "v5", "cases", "systems_dated"]:
        verify_macros(work / f"values_{name}.tex")
    main_table(work)
    references = sorted((REFERENCE / "tables").glob("*.tex"))
    if [p.name[:2] for p in references] != [f"{n:02d}" for n in range(1, 21)]:
        raise ValueError("Expected Supplementary Tables 1–20 in manuscript order")
    for ref in references:
        calculated = tables / ("table_" + ref.stem.split("-", 1)[1] + ".tex")
        actual, expected = table_rows(calculated), table_rows(ref)
        if actual != expected:
            index = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
            raise ValueError(f"Supplementary Table {ref.name[:2]}, row {index + 1} differs: "
                             f"{actual[index:index + 1]} vs {expected[index:index + 1]}")
    print("Recalculated the four price cases, dated system rankings and conversion orders. "
          "Main Table 1, all 20 supplementary tables and the reference value macros match the manuscript.", flush=True)
    return analyses


def draw_figures(work, analyses, retail):
    rendered = work / "figures"
    rendered.mkdir()
    graphics.configure_style()
    supplement.figures(rendered, analyses)
    shared = ["--output", rendered]
    run("figure_one.py", "--cases", work, "--summaries", work, *shared)
    run("figure_two.py", "--release", DATA, "--summaries", work, *shared)
    run("figure_three.py", "--release", DATA, *shared)
    run("figure_four.py", "--release", DATA, "--summaries", work, "--cases", work, *shared)
    run("figure_five.py", "--summaries", work, "--cases", work, "--retail", retail, *shared)
    run("figure_six.py", "--data", work / "heat-pumps", *shared)
    run("supplementary_figure_four.py", "--summaries", work, *shared)
    run("supplementary_figure_five.py", "--release", DATA, *shared)
    run("supplementary_figure_six.py", "--release", DATA, *shared)
    run("supplementary_figure_seven.py", "--summaries", work, *shared)
    run("supplementary_figure_eight.py", "--summaries", work / "heat-pumps", *shared)
    run("supplementary_figure_nine.py", "--retail", retail, "--cases", work, *shared)
    return rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check data, hotspot counts, country rankings and table rows.")
    parser.add_argument("--recompute", action="store_true", help="Recalculate English neighbourhood summaries and the Eurostat and EIA retail price series.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/england")
    parser.add_argument("--panel-a-python", type=Path, metavar="PYTHON", help=argparse.SUPPRESS)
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
        retail = prepare_retail(work, args.recompute)
        analyses = build_tables(work)
        if args.verify_only:
            return
        rendered = draw_figures(work, analyses, retail)
        output.mkdir(parents=True, exist_ok=True)
        for source, name in FIGURES:
            for suffix in (".pdf", ".png"):
                folder = rendered if (rendered / (source + suffix)).exists() else work
                shutil.copyfile(folder / (source + suffix), output / (name + suffix))
        shutil.copyfile(work / "table-1.csv", output / "table-1.csv")
        tables = output / "supplementary-tables"
        tables.mkdir(exist_ok=True)
        # Remove superseded files from older runs if their bytes match the released tables.
        old_tables = {
            "07-classification.tex": "2067fcc61545a7ceee62f734c6ab17487d3ca35d6f7f03d7a22539a94a1dd2fb",
            "08-v1_pairing.tex": "0811d286313c635c7a80d00a0a6970b06973d4eb77a3c9373360258d4a710aec",
            "13-sys_overview.tex": "c30be62b34e32d1ecd017e35991ae561ed280cf9da9d8e06e65381d79d268a6d",
            "14-sys_groups.tex": "fc6fc0be93e571a08b7889b06d77c8decbc85822d6c26e26aefa43782f418106",
            "15-electrification.tex": "f3e4a9e8b03f02f0bbf2c13a4c5a13d29afe7cb745f7fd0abc2c52dbc7146965",
            "16-coverage.tex": "cc88cfa30032a4f506ac82a810b3c0d482fc4706d37fdc7d7596b2778d50ba02",
            "17-restatement.tex": "a7456f9f2d089ae2bebb6ce20755f6acc1e4b9069017b36461695002da6d2c69",
        }
        for name, sha in old_tables.items():
            path = tables / name
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
                path.unlink()
        for ref in sorted((REFERENCE / "tables").glob("*.tex")):
            shutil.copyfile(ref, tables / ref.name)
        shutil.copyfile(REFERENCE / "table-values.tex", tables / "table-values.tex")
    print(f"Six main figures, nine supplementary figures and twenty supplementary tables written to {output}.", flush=True)


if __name__ == "__main__":
    main()
