"""Generate Paper 1 main-text and SI risk-coverage frontier tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WRITING_ROOT = ANALYSIS_ROOT.parent / "Household Fuel Price Risk Paper"
COVERAGE_ROOT = ANALYSIS_ROOT / "outputs" / "six_area_risk_coverage_frontier_v2"
EXPECTED_RUN = "20260904_01"
SCENARIOS = ("S0", "S1", "S2", "S3", "S4")
LANDMARKS = (0.10, 0.25, 0.50, 0.75, 0.90, 1.00)
LAD_SHORT = {
    "Bristol, City of": "Bristol",
    "Manchester": "Manchester",
    "Liverpool": "Liverpool",
    "Birmingham": "Birmingham",
    "Solihull": "Solihull",
    "Westminster": "Westminster",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_run() -> tuple[dict, Path, Path]:
    pointer_path = COVERAGE_ROOT / "canonical_run.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("run_id") != EXPECTED_RUN or pointer.get("qa_status") != "PASS":
        raise RuntimeError(f"unexpected coverage-frontier canonical pointer: {pointer}")
    run_dir = COVERAGE_ROOT / pointer["relative_path"]
    manifest_path = run_dir / "qa" / "run_manifest.json"
    if sha256(manifest_path) != pointer["run_manifest_sha256"]:
        raise RuntimeError("coverage-frontier manifest differs from canonical pointer")
    validation_path = run_dir / "qa" / "independent_validation_summary.csv"
    if sha256(validation_path) != pointer["independent_validation_sha256"]:
        raise RuntimeError("coverage-frontier validation differs from canonical pointer")
    validation = pd.read_csv(validation_path)
    if not validation["status"].eq("PASS").all():
        raise RuntimeError("coverage-frontier independent validation is not PASS")
    return pointer, run_dir, manifest_path


def tex_escape(value: object) -> str:
    text = str(value)
    for source, target in (
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
    ):
        text = text.replace(source, target)
    return text


def fmt_int(value: object) -> str:
    return f"{int(round(float(value))):,}"


def fmt_pct(value: object, digits: int = 1) -> str:
    return f"{100.0 * float(value):.{digits}f}"


def fmt_range(row: pd.Series, digits: int = 1) -> str:
    return f"{fmt_pct(row['boundary_probability_min'], digits)}--{fmt_pct(row['boundary_probability_max'], digits)}"


def write_text(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_main_table(headline: pd.DataFrame, path: Path) -> None:
    ordered = headline.set_index(["scenario_id", "coverage_target"])
    count_rows = []
    threshold_rows = []
    for scenario in SCENARIOS:
        counts = [fmt_int(ordered.loc[(scenario, target), "selected_lsoa_count"]) for target in LANDMARKS]
        thresholds = [fmt_range(ordered.loc[(scenario, target)]) for target in LANDMARKS]
        count_rows.append(f"{scenario} & " + " & ".join(counts) + r" \\")
        threshold_rows.append(f"{scenario} & " + " & ".join(thresholds) + r" \\")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.3pt}",
        r"\caption{Scenario-response risk-diagnostic coverage frontier.}",
        r"\label{tab:risk-coverage-frontier}",
        r"\textit{a, Highest-intensity LSOAs required to represent the stated share of modelled high-burden risk mass.}\par\smallskip",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"State & 10\% & 25\% & 50\% & 75\% & 90\% & 100\% \\",
        r"\midrule",
        *count_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\medskip",
        r"\textit{b, Six-LAD range of the boundary LSOA mean threshold probability (\%).}\par\smallskip",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"State & 10\% & 25\% & 50\% & 75\% & 90\% & 100\% \\",
        r"\midrule",
        *threshold_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} In each deterministic state, LSOAs are ordered separately within each LAD by their mean modelled probability that required-energy burden exceeds 10\%. Risk mass is the additive sum of property-level probabilities. Panel a sums the six LAD-specific prefix counts; panel b reports the minimum and maximum probability of the final included LSOA across those six prefixes. The 100\% endpoint returns all 1,781 LSOAs by construction. Coverage is diagnostic representation of modelled risk, not programme coverage or household protection.\end{minipage}",
        r"\end{table}",
    ]
    write_text(path, lines)


def write_si_frontier(equal_lad: pd.DataFrame, path: Path) -> None:
    selected = equal_lad[np.isclose((equal_lad["coverage_target"] * 100) % 5, 0)].copy()
    selected = selected.sort_values(["coverage_target", "scenario_id"], kind="mergesort")
    rows = []
    for _, row in selected.iterrows():
        boundary = "--" if row["coverage_target"] == 0 else fmt_range(row)
        rows.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                fmt_pct(row["coverage_target"], 0),
                row["scenario_id"],
                fmt_int(row["selected_lsoa_count"]),
                fmt_pct(row["selected_lsoa_share"]),
                fmt_int(row["selected_core_property_count"]),
                fmt_pct(row["achieved_risk_coverage"]),
                boundary,
            )
        )
    lines = [
        r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}rrrrrrr@{}}",
        r"\caption{Scenario-response risk-coverage frontier at five-percentage-point intervals.}\label{tab:supp-risk-coverage-full}\\",
        r"\toprule",
        r"Target (\%) & State & LSOAs & LSOAs (\%) & Core properties & Achieved (\%) & Boundary probability range (\%) \\",
        r"\midrule",
        r"\endfirsthead",
        r"\caption[]{Scenario-response risk-coverage frontier (continued).}\\",
        r"\toprule",
        r"Target (\%) & State & LSOAs & LSOAs (\%) & Core properties & Achieved (\%) & Boundary probability range (\%) \\",
        r"\midrule",
        r"\endhead",
        *rows,
        r"\bottomrule",
        r"\multicolumn{7}{p{0.96\linewidth}}{\footnotesize\textit{Notes:} The same target is applied separately within every LAD before counts are summed. Achieved coverage can exceed the target because the boundary LSOA is indivisible. The complete one-percentage-point frontier is supplied as Source Data. The zero endpoint has no boundary threshold.}\\",
        r"\end{longtable}\endgroup",
    ]
    write_text(path, lines)


def write_si_lad(frontier_lad: pd.DataFrame, path: Path) -> None:
    selected = frontier_lad[frontier_lad["coverage_target"].isin([0.10, 0.50, 1.00])].copy()
    selected["area_order"] = selected["ladnm"].map({name: index for index, name in enumerate(LAD_SHORT)})
    selected = selected.sort_values(["coverage_target", "scenario_id", "area_order"], kind="mergesort")
    rows = []
    for _, row in selected.iterrows():
        rows.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                fmt_pct(row["coverage_target"], 0),
                row["scenario_id"],
                tex_escape(LAD_SHORT[row["ladnm"]]),
                fmt_int(row["selected_lsoa_count"]),
                fmt_int(row["total_lsoa_count"]),
                fmt_pct(row["achieved_risk_coverage"]),
                fmt_pct(row["boundary_mean_threshold_probability"]),
            )
        )
    lines = [
        r"\begingroup\scriptsize\setlength{\tabcolsep}{3.2pt}",
        r"\begin{longtable}{@{}rrlrrrr@{}}",
        r"\caption{LAD-specific coverage prefixes at the 10\%, 50\% and 100\% landmarks.}\label{tab:supp-risk-coverage-lad}\\",
        r"\toprule",
        r"Target (\%) & State & Area & Selected LSOAs & Area LSOAs & Achieved (\%) & Boundary probability (\%) \\",
        r"\midrule",
        r"\endfirsthead",
        r"\caption[]{LAD-specific coverage prefixes (continued).}\\",
        r"\toprule",
        r"Target (\%) & State & Area & Selected LSOAs & Area LSOAs & Achieved (\%) & Boundary probability (\%) \\",
        r"\midrule",
        r"\endhead",
        *rows,
        r"\bottomrule",
        r"\multicolumn{7}{p{0.96\linewidth}}{\footnotesize\textit{Notes:} LSOAs are ordered by mean threshold probability within, rather than across, LADs. The boundary is the intensity of the last LSOA needed to attain the local target. Full one-percentage-point LAD results are provided as Source Data.}\\",
        r"\end{longtable}\endgroup",
    ]
    write_text(path, lines)


def group_share(
    groups: pd.DataFrame,
    scenario: str,
    target: float,
    dimension: str,
    level: str,
) -> float:
    match = groups[
        groups["scenario_id"].eq(scenario)
        & groups["coverage_target"].eq(target)
        & groups["group_dimension"].eq(dimension)
        & groups["group_level"].eq(level)
    ]
    if len(match) != 1:
        raise RuntimeError(f"group lookup failed: {scenario}, {target}, {dimension}, {level}")
    return float(match.iloc[0]["selected_group_risk_mass_share"])


def write_si_groups(groups: pd.DataFrame, path: Path) -> None:
    rows = []
    for target in (0.10, 0.50, 1.00):
        for scenario in SCENARIOS:
            q5 = group_share(groups, scenario, target, "baseline_burden_quintile", "Q5 (highest)")
            q4 = group_share(groups, scenario, target, "baseline_burden_quintile", "Q4")
            values = [
                q5,
                q4 + q5,
                group_share(groups, scenario, target, "price_carrier", "mains_gas"),
                group_share(groups, scenario, target, "epc_band", "E-G"),
                group_share(groups, scenario, target, "property_type", "House"),
                group_share(groups, scenario, target, "property_type", "Flat"),
                group_share(groups, scenario, target, "tenure_proxy", "rented (social)"),
                group_share(groups, scenario, target, "tenure_proxy", "rented (private)"),
            ]
            rows.append(
                f"{fmt_pct(target, 0)} & {scenario} & "
                + " & ".join(fmt_pct(value) for value in values)
                + r" \\"
            )
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.6pt}",
        r"\caption{Selected group shares of risk mass inside landmark coverage sets.}",
        r"\label{tab:supp-risk-coverage-groups}",
        r"\begin{tabular}{@{}rr>{\raggedleft\arraybackslash}p{0.075\linewidth}>{\raggedleft\arraybackslash}p{0.075\linewidth}rrrrrr@{}}",
        r"\toprule",
        r"Target & State & Q5 & Q4--Q5 & Mains gas & EPC E--G & House & Flat & Social rent & Private rent \\",
        r"(\%) & & \multicolumn{8}{c}{Share of selected-set risk mass (\%)} \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} Q1--Q5 are fixed from S0 P90-burden rank and are not income quintiles. Q4--Q5 sums two mutually exclusive burden groups. Columns from different dimensions overlap and must not be added. Shares refer to modelled threshold-probability mass within selected LSOAs; they are not household prevalence or intervention eligibility. Complete group levels and all six coverage landmarks are supplied as Source Data.\end{minipage}",
        r"\end{table}",
    ]
    write_text(path, lines)


def validate(
    pointer: dict,
    equal_lad: pd.DataFrame,
    frontier_lad: pd.DataFrame,
    pooled: pd.DataFrame,
    groups: pd.DataFrame,
    table_paths: list[Path],
    source_paths: list[Path],
    qa_path: Path,
) -> pd.DataFrame:
    headline_counts = equal_lad.set_index(["scenario_id", "coverage_target"])["selected_lsoa_count"]
    checks = [
        ("canonical_pointer_pass", pointer.get("qa_status") == "PASS", pointer.get("qa_status")),
        ("canonical_run_id", pointer.get("run_id") == EXPECTED_RUN, pointer.get("run_id")),
        ("equal_lad_full_grid", len(equal_lad) == 505, len(equal_lad)),
        ("lad_full_grid", len(frontier_lad) == 3030, len(frontier_lad)),
        ("pooled_full_grid", len(pooled) == 505, len(pooled)),
        ("s0_landmark_counts", [int(headline_counts.loc[("S0", target)]) for target in (0.10, 0.50, 1.00)] == [62, 446, 1781], [int(headline_counts.loc[("S0", target)]) for target in (0.10, 0.50, 1.00)]),
        ("s3_landmark_counts", [int(headline_counts.loc[("S3", target)]) for target in (0.10, 0.50, 1.00)] == [142, 816, 1781], [int(headline_counts.loc[("S3", target)]) for target in (0.10, 0.50, 1.00)]),
        ("full_domain_endpoint", bool(equal_lad[equal_lad["coverage_target"].eq(1)]["selected_lsoa_count"].eq(1781).all()), equal_lad[equal_lad["coverage_target"].eq(1)]["selected_lsoa_count"].tolist()),
        ("group_dimensions", groups["group_dimension"].nunique() == 5, groups["group_dimension"].nunique()),
        ("no_hidden_reclassification", not any("hidden" in column.lower() for column in [*equal_lad.columns, *frontier_lad.columns, *groups.columns]), [column for column in [*equal_lad.columns, *frontier_lad.columns, *groups.columns] if "hidden" in column.lower()]),
        ("table_output_count", len(table_paths) == 4, len(table_paths)),
        ("source_output_count", len(source_paths) == 6, len(source_paths)),
        ("all_outputs_nonempty", all(path.exists() and path.stat().st_size > 0 for path in table_paths + source_paths), len(table_paths + source_paths)),
    ]
    qa = pd.DataFrame(checks, columns=["check_id", "pass", "observed"])
    qa["status"] = np.where(qa["pass"], "PASS", "FAIL")
    qa[["check_id", "status", "observed"]].to_csv(qa_path, index=False)
    if not qa["pass"].all():
        raise RuntimeError("risk-coverage table QA failed\n" + qa[~qa["pass"]].to_string(index=False))
    return qa


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writing-root", type=Path, default=DEFAULT_WRITING_ROOT)
    args = parser.parse_args()
    pointer, run_dir, manifest_path = resolve_run()
    analytical = run_dir / "analytical"
    equal_lad = pd.read_csv(analytical / "frontier_equal_lad_summary.csv")
    frontier_lad = pd.read_csv(analytical / "frontier_lad.csv")
    pooled = pd.read_csv(analytical / "frontier_pooled_sensitivity.csv")
    groups = pd.read_csv(analytical / "frontier_group_composition_landmarks.csv")
    membership = pd.read_csv(analytical / "frontier_lsoa_membership_landmarks.csv")
    headline = pd.read_csv(analytical / "headline_summary.csv")

    writing_root = args.writing_root.resolve()
    main_table = writing_root / "paper1" / "sections" / "tables" / "risk_coverage_frontier.tex"
    si_table_dir = writing_root / "paper1" / "supplementary" / "sections" / "tables"
    si_tables = [
        si_table_dir / "risk_coverage_frontier_full.tex",
        si_table_dir / "risk_coverage_frontier_lad.tex",
        si_table_dir / "risk_coverage_frontier_groups.tex",
    ]
    write_main_table(headline, main_table)
    write_si_frontier(equal_lad, si_tables[0])
    write_si_lad(frontier_lad, si_tables[1])
    write_si_groups(groups, si_tables[2])

    source_dir = writing_root / "paper1" / "supplementary" / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    source_frames = {
        "table_risk_coverage_frontier_0_100.csv": equal_lad,
        "table_risk_coverage_frontier_lad_0_100.csv": frontier_lad,
        "table_risk_coverage_frontier_pooled_sensitivity.csv": pooled,
        "table_risk_coverage_group_composition_landmarks.csv": groups,
        "table_risk_coverage_lsoa_membership_landmarks.csv": membership,
        "table_main_risk_coverage_landmarks.csv": headline,
    }
    source_paths = []
    for name, frame in source_frames.items():
        path = source_dir / name
        frame.to_csv(path, index=False, float_format="%.12g")
        source_paths.append(path)

    qa_path = writing_root / "paper1" / "supplementary" / "risk_coverage_table_qa.csv"
    table_paths = [main_table, *si_tables]
    qa = validate(pointer, equal_lad, frontier_lad, pooled, groups, table_paths, source_paths, qa_path)
    output_paths = [*table_paths, *source_paths, qa_path]
    manifest = {
        "publication_role": "Paper 1 main and SI scenario-response risk-coverage tables",
        "canonical_run_id": pointer["run_id"],
        "canonical_run_relative_path": pointer["relative_path"],
        "canonical_manifest_sha256": pointer["run_manifest_sha256"],
        "canonical_independent_validation_sha256": pointer["independent_validation_sha256"],
        "canonical_manifest_path": manifest_path.relative_to(ANALYSIS_ROOT).as_posix(),
        "table_contract": "Exact risk-diagnostic coverage counts and boundary thresholds are tabulated without changing Figure 2 or constructing scenario-specific hidden classes.",
        "outputs": {
            path.relative_to(writing_root).as_posix(): {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in output_paths
        },
        "qa": {"pass": int(qa["pass"].sum()), "fail": int((~qa["pass"]).sum())},
        "interpretation_limits": [
            "coverage denotes represented modelled threshold-probability mass, not policy coverage",
            "S0--S4 are deterministic price states rather than a longitudinal series",
            "the primary frontier applies the same target within each LAD",
            "group shares are descriptive and overlapping across dimensions",
            "no hidden-exposure class is recomputed by scenario",
        ],
    }
    manifest_out = writing_root / "paper1" / "supplementary" / "risk_coverage_table_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Generated {len(table_paths)} LaTeX tables and {len(source_paths)} Source Data files")
    print(f"Coverage table QA: {int(qa['pass'].sum())} PASS / {int((~qa['pass']).sum())} FAIL")


if __name__ == "__main__":
    main()
