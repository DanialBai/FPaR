"""Generate Paper 1 Table 1 and the Supplementary classification-agreement table.

Table 1 (``paper1/sections/tables/area_context_response.tex``) replaces the
former S0/S3-only area table with three panels: (a) the housing, tenure, fuel
and income context of each study area's core gas/electricity sample; (b) the
S0, S3 and S4 upper-tail burden response together with the locally
high-exposure and hidden-exposure LSOA counts; and (c) the number of LSOAs that
carry half of the modelled high-burden risk under S0, S3 and S4.

The agreement table
(``paper1/supplementary/sections/tables/agreement_benchmark.tex``) reports, for
each local authority, the two mirror quadrants of the within-LAD upper-quartile
classifications, the coincidence expected under independence and Cohen's kappa.

Every input is an accepted canonical output of the companion analysis
repository (``UK household risk``), resolved through its ``canonical_run.json``
pointer. Source Data CSVs, a QA ledger and a manifest with SHA-256 hashes are
written next to the tables. Run from the writing repository root::

    python scripts/generate_paper1_area_context_tables.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

WRITING_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANALYSIS_ROOT = WRITING_ROOT.parent / "UK household risk"

LAD_ORDER = [
    "Bristol, City of",
    "Manchester",
    "Liverpool",
    "Birmingham",
    "Solihull",
    "Westminster",
]
DISPLAY = {"Bristol, City of": "Bristol"}
POOLED_LABEL = "Six-area core"
CORE_TOTAL = 962_869
LSOA_TOTAL = 1_781
ASSESSABLE_TOTAL = 1_754
EXPECTED_FRONTIER_TOTALS = {"S0": 446, "S3": 816, "S4": 714}
RESPONSE_STATES = ["S0", "S3", "S4"]
NOT_ASSESSABLE = "hidden_exposure_not_assessable"

REQUIRED_LSOA_COLUMNS = [
    "lsoa21cd",
    "ladnm",
    "hidden_exposure_assessability_status",
    "high_future_risk",
    "not_high_official_fuel_poverty",
    "official_fuel_poverty_rate_2024",
    "official_fuel_poverty_households_2024",
    "official_fuel_poor_households_2024",
    "core_mean_property_baseline_burden_P90",
    "mean_property_FPaR_P90_core_eligible",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_run(root: Path, label: str) -> tuple[dict, Path]:
    pointer_path = root / "canonical_run.json"
    if not pointer_path.exists():
        raise FileNotFoundError(f"{label}: missing canonical pointer {pointer_path}")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    run_dir = root / pointer["relative_path"]
    if not run_dir.exists():
        raise FileNotFoundError(f"{label}: canonical run directory missing {run_dir}")
    return pointer, run_dir


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "yes"})


def find_frontier_lad_file(analytical_dir: Path) -> Path:
    needed = {
        "scenario_id",
        "ladcd",
        "ladnm",
        "coverage_target",
        "selected_lsoa_count",
        "total_lsoa_count",
    }
    best: tuple[int, Path] | None = None
    for candidate in sorted(analytical_dir.glob("*.csv")):
        columns = set(pd.read_csv(candidate, nrows=0).columns)
        if not needed <= columns:
            continue
        frame = pd.read_csv(candidate, usecols=["scenario_id", "ladcd", "coverage_target"])
        if frame["ladcd"].nunique() < 6 or not np.isclose(frame["coverage_target"], 0.5).any():
            continue
        if best is None or len(frame) > best[0]:
            best = (len(frame), candidate)
    if best is None:
        raise FileNotFoundError(f"no LAD-level coverage-frontier CSV found in {analytical_dir}")
    return best[1]


def display_name(lad: str) -> str:
    return DISPLAY.get(lad, lad)


def fmt_int(value: float) -> str:
    return f"{int(round(value)):,}"


def fmt_pct(value: float, decimals: int = 1) -> str:
    return f"{100 * value:.{decimals}f}"


def fmt_k(value: float) -> str:
    return f"{value / 1000:.1f}"


class QA:
    def __init__(self) -> None:
        self.rows: list[dict[str, str]] = []

    def check(self, name: str, passed: bool, detail: str) -> None:
        self.rows.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    def failed(self) -> list[dict[str, str]]:
        return [row for row in self.rows if row["status"] == "FAIL"]


def build(analysis_root: Path, writing_root: Path) -> None:
    qa = QA()
    dyn_pointer, dyn_run = resolve_run(
        analysis_root / "outputs" / "six_area_dynamic_stress_response_v2", "dynamic stress response"
    )
    hid_pointer, hid_run = resolve_run(
        analysis_root / "outputs" / "six_area_hidden_fuel_price_exposure_v2", "hidden fuel-price exposure"
    )
    fr_pointer, fr_run = resolve_run(
        analysis_root / "outputs" / "six_area_risk_coverage_frontier_v2", "risk coverage frontier"
    )
    inputs: dict[str, Path] = {
        "scenario_response": dyn_run / "analytical" / "scenario_response_by_group.csv",
        "housing_composition": hid_run / "analytical" / "lsoa_housing_composition.csv",
        "mechanism_profile": hid_run / "analytical" / "lsoa_mechanism_profile.csv",
        "lsoa_core": hid_run / "analytical" / "lsoa_hidden_exposure_core.csv",
        "lad_summary": hid_run / "analytical" / "lad_hidden_exposure_summary.csv",
        "frontier_lad": find_frontier_lad_file(fr_run / "analytical"),
    }
    for name, path in inputs.items():
        if not path.exists():
            raise FileNotFoundError(f"{name}: {path}")

    notes: list[str] = []
    lsoa = pd.read_csv(inputs["lsoa_core"])
    missing = sorted(set(REQUIRED_LSOA_COLUMNS) - set(lsoa.columns))
    if missing:
        fallback = writing_root / "paper1" / "supplementary" / "source_data" / "canonical_lsoa_diagnostics.csv"
        lsoa = pd.read_csv(fallback)
        still_missing = sorted(set(REQUIRED_LSOA_COLUMNS) - set(lsoa.columns))
        if still_missing:
            raise KeyError(f"LSOA inputs lack columns {still_missing}")
        inputs["lsoa_core"] = fallback
        notes.append(
            "lsoa_hidden_exposure_core.csv lacked " + ", ".join(missing) + "; the published canonical LSOA "
            "diagnostics Source Data file derived from the same canonical run was used instead."
        )

    scenario = pd.read_csv(inputs["scenario_response"])
    composition = pd.read_csv(inputs["housing_composition"])
    mechanism = pd.read_csv(inputs["mechanism_profile"])
    lad_summary = pd.read_csv(inputs["lad_summary"])
    frontier = pd.read_csv(inputs["frontier_lad"])

    # ------------------------------------------------------------------ panel a
    core = composition[composition["population"].eq("core")].copy()
    core["group_value"] = core["group_value"].astype(str)
    population = (
        core[core["dimension"].eq("property_type")]
        .drop_duplicates("lsoa21cd")
        .set_index("lsoa21cd")[["ladnm", "population_property_count"]]
    )
    pop_by_lad = population.groupby("ladnm")["population_property_count"].sum()
    qa.check(
        "core composition denominator equals core sample",
        int(population["population_property_count"].sum()) == CORE_TOTAL,
        f"sum={int(population['population_property_count'].sum())} expected={CORE_TOTAL}",
    )

    def share(dimension: str, group: str) -> tuple[pd.Series, float]:
        subset = core[core["dimension"].eq(dimension) & core["group_value"].eq(group)]
        by_lad = subset.groupby("ladnm")["property_count"].sum().reindex(LAD_ORDER).fillna(0) / pop_by_lad.reindex(LAD_ORDER)
        pooled = subset["property_count"].sum() / population["population_property_count"].sum()
        return by_lad, float(pooled)

    flats, flats_pooled = share("property_type", "flat")
    private_rent, private_pooled = share("tenure_proxy", "private_rented")
    social_rent, social_pooled = share("tenure_proxy", "social_rented")
    epc_eg, epc_eg_pooled = share("epc_band", "E_G")
    mains_gas, mains_gas_pooled = share("price_carrier", "mains_gas")
    electricity, electricity_pooled = share("price_carrier", "electricity")
    qa.check(
        "core price carriers partition the core sample",
        bool(np.allclose((mains_gas + electricity).to_numpy(), 1.0, atol=1e-9))
        and abs(mains_gas_pooled + electricity_pooled - 1.0) < 1e-9,
        "mains gas plus electricity equals one in every LAD",
    )

    floor = core[core["dimension"].eq("numeric_stock") & core["group_value"].eq("total_floor_area")]
    floor_weighted = floor.assign(weighted=floor["mean"] * floor["nonmissing_property_count"])
    floor_by_lad = (
        floor_weighted.groupby("ladnm")["weighted"].sum() / floor_weighted.groupby("ladnm")["nonmissing_property_count"].sum()
    ).reindex(LAD_ORDER)
    floor_pooled = float(floor_weighted["weighted"].sum() / floor_weighted["nonmissing_property_count"].sum())

    income_cols = ["income_dist_msoa_mean_mean_income", "income_dist_msoa_mean_q10"]
    income_by_lad = mechanism.groupby("ladnm")[income_cols].median().reindex(LAD_ORDER)
    income_pooled = mechanism[income_cols].median()
    qa.check(
        "income medians cover all LSOAs",
        int(mechanism[income_cols].dropna().shape[0]) == LSOA_TOTAL,
        f"LSOAs with fitted income values={int(mechanism[income_cols].dropna().shape[0])}",
    )

    fp_by_lad = (
        lsoa.groupby("ladnm")["official_fuel_poor_households_2024"].sum()
        / lsoa.groupby("ladnm")["official_fuel_poverty_households_2024"].sum()
    ).reindex(LAD_ORDER)
    fp_pooled = float(
        lsoa["official_fuel_poor_households_2024"].sum() / lsoa["official_fuel_poverty_households_2024"].sum()
    )
    qa.check(
        "official fuel-poverty rates plausible",
        bool(((fp_by_lad > 0) & (fp_by_lad < 0.5)).all()) and 0 < fp_pooled < 0.5,
        "; ".join(f"{display_name(l)}={100 * v:.1f}%" for l, v in fp_by_lad.items()),
    )

    # ------------------------------------------------------------------ panel b
    resp = scenario[
        scenario["scenario_id"].isin(RESPONSE_STATES) & scenario["group_dimension"].isin(["lad", "all_core"])
    ].copy()
    resp["area"] = np.where(resp["group_dimension"].eq("all_core"), POOLED_LABEL, resp["group_level"])
    resp = resp.set_index(["area", "scenario_id"])
    core_counts = resp.xs("S0", level="scenario_id")["property_count"]
    qa.check(
        "scenario LAD property counts sum to core sample",
        int(core_counts.reindex(LAD_ORDER).sum()) == CORE_TOTAL and int(core_counts[POOLED_LABEL]) == CORE_TOTAL,
        f"LAD sum={int(core_counts.reindex(LAD_ORDER).sum())}; all-core={int(core_counts[POOLED_LABEL])}",
    )
    monotone = True
    for area in LAD_ORDER + [POOLED_LABEL]:
        for column in ["mean_burden_p90", "share_property_p90_ge_10"]:
            s0, s3, s4 = (resp.loc[(area, state), column] for state in RESPONSE_STATES)
            monotone &= bool(s0 <= s4 <= s3)
    qa.check("S0 <= S4 <= S3 for mean burden and high-burden share", monotone, "checked for every LAD and the pooled core")

    assessable = lsoa[~lsoa["hidden_exposure_assessability_status"].eq(NOT_ASSESSABLE)].copy()
    assessable["r_high"] = truthy(assessable["high_future_risk"])
    assessable["f_high"] = ~truthy(assessable["not_high_official_fuel_poverty"])
    qa.check(
        "assessable LSOA count",
        len(assessable) == ASSESSABLE_TOTAL,
        f"assessable={len(assessable)} expected={ASSESSABLE_TOTAL}",
    )

    agreement_rows: list[dict[str, object]] = []
    for lad in LAD_ORDER:
        g = assessable[assessable["ladnm"].eq(lad)]
        n = len(g)
        r = int(g["r_high"].sum())
        h = int(g["f_high"].sum())
        both = int((g["r_high"] & g["f_high"]).sum())
        hidden = int((g["r_high"] & ~g["f_high"]).sum())
        mirror = int((~g["r_high"] & g["f_high"]).sum())
        neither = int((~g["r_high"] & ~g["f_high"]).sum())
        expected_both = r * h / n
        p_obs = (both + neither) / n
        p_exp = (r * h + (n - r) * (n - h)) / n**2
        kappa = (p_obs - p_exp) / (1 - p_exp) if p_exp < 1 else float("nan")
        lad_median_fpar = g["mean_property_FPaR_P90_core_eligible"].median()
        mirror_rows = g[~g["r_high"] & g["f_high"]]
        hidden_rows = g[g["r_high"] & ~g["f_high"]]
        agreement_rows.append(
            {
                "ladnm": lad,
                "assessable_lsoa_count": n,
                "high_exposure_lsoa_count": r,
                "high_official_fuel_poverty_lsoa_count": h,
                "both_high_lsoa_count": both,
                "hidden_exposure_lsoa_count": hidden,
                "mirror_lsoa_count": mirror,
                "neither_lsoa_count": neither,
                "expected_both_under_independence": expected_both,
                "cohen_kappa": kappa,
                "hidden_share_of_high_exposure": hidden / r if r else float("nan"),
                "mirror_baseline_p90_ge_10_count": int((mirror_rows["core_mean_property_baseline_burden_P90"] >= 0.10).sum()),
                "hidden_baseline_p90_ge_10_count": int((hidden_rows["core_mean_property_baseline_burden_P90"] >= 0.10).sum()),
                "mirror_fpar_above_lad_median_count": int(
                    (mirror_rows["mean_property_FPaR_P90_core_eligible"] > lad_median_fpar).sum()
                ),
            }
        )
    agreement = pd.DataFrame(agreement_rows)
    n_all = int(agreement["assessable_lsoa_count"].sum())
    both_all = int(agreement["both_high_lsoa_count"].sum())
    neither_all = int(agreement["neither_lsoa_count"].sum())
    p_obs_all = (both_all + neither_all) / n_all
    p_exp_all = float(
        (
            (
                agreement["high_exposure_lsoa_count"] * agreement["high_official_fuel_poverty_lsoa_count"]
                + (agreement["assessable_lsoa_count"] - agreement["high_exposure_lsoa_count"])
                * (agreement["assessable_lsoa_count"] - agreement["high_official_fuel_poverty_lsoa_count"])
            )
            / agreement["assessable_lsoa_count"]
        ).sum()
        / n_all
    )
    kappa_all = (p_obs_all - p_exp_all) / (1 - p_exp_all)
    # Within-LAD percentile of mirror-area prospective exposure.
    percentiles: list[float] = []
    for lad in LAD_ORDER:
        g = assessable[assessable["ladnm"].eq(lad)]
        reference = g["mean_property_FPaR_P90_core_eligible"].to_numpy()
        for value in g.loc[~g["r_high"] & g["f_high"], "mean_property_FPaR_P90_core_eligible"]:
            percentiles.append(float((reference < value).mean()))
    mirror_percentile_median = float(np.median(percentiles))
    pooled_row = {
        "ladnm": "All six areas",
        "assessable_lsoa_count": n_all,
        "high_exposure_lsoa_count": int(agreement["high_exposure_lsoa_count"].sum()),
        "high_official_fuel_poverty_lsoa_count": int(agreement["high_official_fuel_poverty_lsoa_count"].sum()),
        "both_high_lsoa_count": both_all,
        "hidden_exposure_lsoa_count": int(agreement["hidden_exposure_lsoa_count"].sum()),
        "mirror_lsoa_count": int(agreement["mirror_lsoa_count"].sum()),
        "neither_lsoa_count": neither_all,
        "expected_both_under_independence": float(agreement["expected_both_under_independence"].sum()),
        "cohen_kappa": kappa_all,
        "hidden_share_of_high_exposure": float(
            agreement["hidden_exposure_lsoa_count"].sum() / agreement["high_exposure_lsoa_count"].sum()
        ),
        "mirror_baseline_p90_ge_10_count": int(agreement["mirror_baseline_p90_ge_10_count"].sum()),
        "hidden_baseline_p90_ge_10_count": int(agreement["hidden_baseline_p90_ge_10_count"].sum()),
        "mirror_fpar_above_lad_median_count": int(agreement["mirror_fpar_above_lad_median_count"].sum()),
    }
    agreement_full = pd.concat([agreement, pd.DataFrame([pooled_row])], ignore_index=True)
    agreement_full["mirror_fpar_within_lad_percentile_median_pooled"] = mirror_percentile_median
    agreement_full["kappa_definition"] = (
        "within-LAD Cohen's kappa of the two upper-quartile classifications; pooled value uses within-LAD expected agreement"
    )

    qa.check(
        "high-exposure and high-fuel-poverty counts equal within every LAD",
        bool((agreement["high_exposure_lsoa_count"] == agreement["high_official_fuel_poverty_lsoa_count"]).all()),
        "; ".join(
            f"{display_name(row.ladnm)}={row.high_exposure_lsoa_count}/{row.high_official_fuel_poverty_lsoa_count}"
            for row in agreement.itertuples()
        ),
    )
    qa.check(
        "hidden and mirror totals equal 182",
        pooled_row["hidden_exposure_lsoa_count"] == 182 and pooled_row["mirror_lsoa_count"] == 182,
        f"hidden={pooled_row['hidden_exposure_lsoa_count']} mirror={pooled_row['mirror_lsoa_count']}",
    )
    qa.check(
        "high-exposure total equals 441",
        pooled_row["high_exposure_lsoa_count"] == 441,
        f"high exposure={pooled_row['high_exposure_lsoa_count']}",
    )
    broad = lad_summary.set_index("ladnm")["broad_hidden_exposure_lsoa_count"].reindex(LAD_ORDER)
    qa.check(
        "hidden counts match canonical LAD summary",
        bool((broad.to_numpy() == agreement.set_index("ladnm")["hidden_exposure_lsoa_count"].reindex(LAD_ORDER).to_numpy()).all()),
        "; ".join(f"{display_name(l)}={int(v)}" for l, v in broad.items()),
    )

    # ------------------------------------------------------------------ panel c
    fr50 = frontier[np.isclose(frontier["coverage_target"], 0.5) & frontier["scenario_id"].isin(RESPONSE_STATES)]
    fr50 = fr50.set_index(["ladnm", "scenario_id"])
    frontier_counts = {
        state: fr50.xs(state, level="scenario_id")["selected_lsoa_count"].reindex(LAD_ORDER) for state in RESPONSE_STATES
    }
    lsoa_totals = fr50.xs("S0", level="scenario_id")["total_lsoa_count"].reindex(LAD_ORDER)
    frontier_totals = {state: int(frontier_counts[state].sum()) for state in RESPONSE_STATES}
    qa.check(
        "50% frontier totals match accepted six-area sums",
        frontier_totals == EXPECTED_FRONTIER_TOTALS,
        f"computed={frontier_totals} expected={EXPECTED_FRONTIER_TOTALS}",
    )
    qa.check("LSOA totals sum to 1,781", int(lsoa_totals.sum()) == LSOA_TOTAL, f"sum={int(lsoa_totals.sum())}")

    # ------------------------------------------------------------ Source Data
    rows: list[dict[str, object]] = []
    for lad in LAD_ORDER + [POOLED_LABEL]:
        is_pooled = lad == POOLED_LABEL
        agreement_lookup = pooled_row if is_pooled else agreement.set_index("ladnm").loc[lad].to_dict()
        row: dict[str, object] = {
            "area": lad,
            "display_name": POOLED_LABEL if is_pooled else display_name(lad),
            "core_property_count": int(core_counts[lad]),
            "share_flats_core": flats_pooled if is_pooled else float(flats[lad]),
            "share_private_rent_proxy_core": private_pooled if is_pooled else float(private_rent[lad]),
            "share_social_rent_proxy_core": social_pooled if is_pooled else float(social_rent[lad]),
            "share_epc_e_to_g_core": epc_eg_pooled if is_pooled else float(epc_eg[lad]),
            "share_mains_gas_carrier_core": mains_gas_pooled if is_pooled else float(mains_gas[lad]),
            "share_electricity_carrier_core": electricity_pooled if is_pooled else float(electricity[lad]),
            "mean_total_floor_area_m2_core": floor_pooled if is_pooled else float(floor_by_lad[lad]),
            "median_lsoa_fitted_income_mean_gbp": float(
                income_pooled["income_dist_msoa_mean_mean_income"] if is_pooled else income_by_lad.loc[lad, "income_dist_msoa_mean_mean_income"]
            ),
            "median_lsoa_fitted_income_p10_gbp": float(
                income_pooled["income_dist_msoa_mean_q10"] if is_pooled else income_by_lad.loc[lad, "income_dist_msoa_mean_q10"]
            ),
            "official_fuel_poverty_rate_2024_household_weighted": fp_pooled if is_pooled else float(fp_by_lad[lad]),
            "high_exposure_lsoa_count": int(agreement_lookup["high_exposure_lsoa_count"]),
            "hidden_exposure_lsoa_count": int(agreement_lookup["hidden_exposure_lsoa_count"]),
            "hidden_share_of_high_exposure": float(agreement_lookup["hidden_share_of_high_exposure"]),
            "lsoa_count": LSOA_TOTAL if is_pooled else int(lsoa_totals[lad]),
        }
        for state in RESPONSE_STATES:
            row[f"mean_burden_p90_{state}"] = float(resp.loc[(lad, state), "mean_burden_p90"])
            row[f"share_property_p90_ge_10_{state}"] = float(resp.loc[(lad, state), "share_property_p90_ge_10"])
            row[f"frontier_50pct_lsoa_count_{state}"] = frontier_totals[state] if is_pooled else int(frontier_counts[state][lad])
        rows.append(row)
    table1 = pd.DataFrame(rows)

    # ------------------------------------------------------------------ LaTeX
    def panel_a_row(row: pd.Series) -> str:
        return (
            f"{row['display_name']} & {fmt_pct(row['share_flats_core'])} & {fmt_pct(row['share_private_rent_proxy_core'])} & "
            f"{fmt_pct(row['share_social_rent_proxy_core'])} & {fmt_pct(row['share_epc_e_to_g_core'])} & "
            f"{fmt_pct(row['share_mains_gas_carrier_core'])} & {row['mean_total_floor_area_m2_core']:.0f} & "
            f"{fmt_k(row['median_lsoa_fitted_income_mean_gbp'])} & {fmt_k(row['median_lsoa_fitted_income_p10_gbp'])} & "
            f"{fmt_pct(row['official_fuel_poverty_rate_2024_household_weighted'])} \\\\"
        )

    def panel_b_row(row: pd.Series) -> str:
        hidden_cell = f"{int(row['hidden_exposure_lsoa_count'])} ({fmt_pct(row['hidden_share_of_high_exposure'])})"
        return (
            f"{row['display_name']} & {fmt_int(row['core_property_count'])} & "
            + " & ".join(fmt_pct(row[f"mean_burden_p90_{s}"]) for s in RESPONSE_STATES)
            + " & "
            + " & ".join(fmt_pct(row[f"share_property_p90_ge_10_{s}"]) for s in RESPONSE_STATES)
            + f" & {int(row['high_exposure_lsoa_count'])} & {hidden_cell} \\\\"
        )

    def panel_c_row(row: pd.Series) -> str:
        return (
            f"{row['display_name']} & {fmt_int(row['lsoa_count'])} & "
            + " & ".join(fmt_int(row[f"frontier_50pct_lsoa_count_{s}"]) for s in RESPONSE_STATES)
            + " \\\\"
        )

    lad_rows = table1[table1["area"].isin(LAD_ORDER)]
    pooled = table1[table1["area"].eq(POOLED_LABEL)].iloc[0]
    table1_tex = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\caption{Study-area context, stress response and local divergence. S0 is the April--September 2021 baseline, S3 the unmitigated October--December 2022 underlying-cap counterfactual and S4 the buffered comparison that applies Energy Price Guarantee unit rates with S3 standing charges.}",
            r"\label{tab:central-area-results}",
            r"\textit{a, Housing, tenure, fuel and income context of the core gas/electricity sample.}\par\smallskip",
            r"\begin{tabular}{@{}lrrrrrrrrr@{}}",
            r"\toprule",
            r"Area & Flats & Private & Social & EPC & Mains & Floor & Income & Income & Official fuel \\",
            r" & (\%) & rent (\%) & rent (\%) & E--G (\%) & gas (\%) & area (m$^2$) & mean (\pounds k) & P10 (\pounds k) & poverty (\%) \\",
            r"\midrule",
            *[panel_a_row(row) for _, row in lad_rows.iterrows()],
            r"\midrule",
            panel_a_row(pooled),
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textit{b, P90 burden response and local divergence.}\par\smallskip",
            r"\begin{tabular}{@{}lrrrrrrrrr@{}}",
            r"\toprule",
            r"Area & Core & \multicolumn{3}{c}{\shortstack{Mean P90\\burden (\%)}} & \multicolumn{3}{c}{Share $\geq10\%$ (\%)} & High-exposure & Hidden LSOAs \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r" & properties & S0 & S3 & S4 & S0 & S3 & S4 & LSOAs & $n$ (\% of high) \\",
            r"\midrule",
            *[panel_b_row(row) for _, row in lad_rows.iterrows()],
            r"\midrule",
            panel_b_row(pooled),
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textit{c, Small areas carrying half of modelled high-burden risk.}\par\smallskip",
            r"\begin{tabular}{@{}lrrrr@{}}",
            r"\toprule",
            r"Area & LSOAs & S0 & S3 & S4 \\",
            r"\midrule",
            *[panel_c_row(row) for _, row in lad_rows.iterrows()],
            r"\midrule",
            panel_c_row(pooled),
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} Panel a shares are property-weighted within each area's core gas/electricity sample. Tenure proxies use the EPC tenure field, with owner-occupied and unrecorded tenure completing each row; the electricity carrier share is the complement of the mains-gas share. Floor area is the core-property mean. Income mean and P10 are medians across LSOAs of fitted income distributions calibrated at Middle layer Super Output Area (MSOA) level, in GBP thousands. Official fuel poverty is the household-weighted aggregate of the official 2024 LSOA estimates. Panel b means and high-burden shares refer to property P90 burden and are weighted over core-eligible properties; high-exposure LSOAs lie at or above the local P75 of mean property reference FPaR among the 1,754 assessable LSOAs, and hidden LSOAs are the subset below the local fuel-poverty P75. Panel c counts neighbourhoods representing at least half of each authority's modelled high-burden risk, ordered by mean high-burden probability. Every area enters at the 100\% target.\end{minipage}",
            r"\end{table}",
            "",
        ]
    )

    def agreement_row(row: pd.Series, label: str) -> str:
        return (
            f"{label} & {fmt_int(row['assessable_lsoa_count'])} & {int(row['high_exposure_lsoa_count'])} & "
            f"{int(row['both_high_lsoa_count'])} & {int(row['hidden_exposure_lsoa_count'])} & {int(row['mirror_lsoa_count'])} & "
            f"{row['expected_both_under_independence']:.1f} & {row['cohen_kappa']:.2f} & "
            f"{int(row['hidden_baseline_p90_ge_10_count'])} & {int(row['mirror_baseline_p90_ge_10_count'])} \\\\"
        )

    agreement_tex = "\n".join(
        [
            r"\begin{table}[!htbp]",
            r"\centering\small\setlength{\tabcolsep}{4pt}",
            r"\caption{Agreement between the two within-LAD upper-quartile classifications.}",
            r"\label{tab:supp-agreement-benchmark}",
            r"\begin{tabular}{@{}lrrrrrrrrr@{}}",
            r"\toprule",
            r"Area & Assessable & High & Both & Hidden & Mirror & Expected & Cohen's & \multicolumn{2}{c}{Baseline $\geq10\%$} \\",
            r"\cmidrule(lr){9-10}",
            r" & LSOAs & exposure & high & & & both & $\kappa$ & Hidden & Mirror \\",
            r"\midrule",
            *[agreement_row(row, display_name(row["ladnm"])) for _, row in agreement.iterrows()],
            r"\midrule",
            agreement_row(pd.Series(pooled_row), "All six areas"),
            r"\bottomrule",
            r"\end{tabular}",
            r"\medskip\begin{minipage}{0.96\linewidth}\footnotesize\textit{Notes:} High exposure denotes LSOAs at or above the local P75 of prospective exposure; the highest local fuel-poverty quarter uses the same rule and therefore contains the same number of LSOAs in every LAD. Both high counts LSOAs in both upper quarters, Hidden counts high-exposure LSOAs outside the fuel-poverty top quarter and Mirror counts fuel-poverty top-quarter LSOAs outside the high-exposure quarter. Expected both is $r_ah_a/n_a$ under independence of the two classifications. Cohen's $\kappa$ is computed within each LAD; the pooled value uses within-LAD expected agreement. The final columns count LSOAs in each mirror group whose mean baseline upper-tail burden is at least 10\%.\end{minipage}",
            r"\end{table}",
            "",
        ]
    )

    # ---------------------------------------------------------------- outputs
    if qa.failed():
        for row in qa.failed():
            print("FAIL:", row["check"], "|", row["detail"])
        raise RuntimeError("QA failed; no outputs written")

    figure_dir = writing_root / "paper1" / "figures"
    outputs = {
        "table1_source": figure_dir / "source_data" / "table_01_area_context_response.csv",
        "table1_tex": writing_root / "paper1" / "sections" / "tables" / "area_context_response.tex",
        "agreement_source": writing_root / "paper1" / "supplementary" / "source_data" / "table_classification_agreement_benchmark.csv",
        "agreement_tex": writing_root / "paper1" / "supplementary" / "sections" / "tables" / "agreement_benchmark.tex",
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    table1.to_csv(outputs["table1_source"], index=False)
    outputs["table1_tex"].write_text(table1_tex, encoding="utf-8")
    agreement_full.to_csv(outputs["agreement_source"], index=False)
    outputs["agreement_tex"].write_text(agreement_tex, encoding="utf-8")

    qa_path = figure_dir / "area_context_table_qa.csv"
    pd.DataFrame(qa.rows).to_csv(qa_path, index=False)
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/generate_paper1_area_context_tables.py",
        "canonical_runs": {
            "six_area_dynamic_stress_response_v2": dyn_pointer,
            "six_area_hidden_fuel_price_exposure_v2": hid_pointer,
            "six_area_risk_coverage_frontier_v2": fr_pointer,
        },
        "inputs": {name: {"path": str(path), "sha256": sha256(path)} for name, path in inputs.items()},
        "outputs": {
            name: {"path": str(path.relative_to(writing_root)).replace("\\", "/"), "sha256": sha256(path)}
            for name, path in outputs.items()
        },
        "qa": {"path": str(qa_path.relative_to(writing_root)).replace("\\", "/"), "pass": len(qa.rows), "fail": 0},
        "notes": notes
        + [
            "Table 1 panel a describes the core gas/electricity sample; tenure is an EPC proxy, not legal tenure.",
            "Official fuel poverty is the household-weighted aggregate of modelled 2024 LSOA estimates and is a comparator, not a validation target.",
            "Hidden and mirror groups are LSOA-level construct disagreements; they do not identify programme eligibility or policy exclusion.",
            "Frontier counts are diagnostic representation of modelled risk, not programme coverage or household protection.",
        ],
    }
    (figure_dir / "area_context_table_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"QA: {len(qa.rows)} PASS / 0 FAIL")
    print("Pooled kappa:", round(kappa_all, 3), "| expected both:", round(pooled_row["expected_both_under_independence"], 1))
    print("Mirror FPaR within-LAD percentile median:", round(mirror_percentile_median, 2))
    print(table1[[
        "display_name", "share_flats_core", "share_private_rent_proxy_core", "share_social_rent_proxy_core",
        "share_epc_e_to_g_core", "share_mains_gas_carrier_core", "mean_total_floor_area_m2_core",
        "median_lsoa_fitted_income_mean_gbp", "median_lsoa_fitted_income_p10_gbp",
        "official_fuel_poverty_rate_2024_household_weighted",
    ]].to_string(index=False))
    for name, path in outputs.items():
        print(f"wrote {name}: {path.relative_to(writing_root)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=DEFAULT_ANALYSIS_ROOT)
    parser.add_argument("--writing-root", type=Path, default=WRITING_ROOT)
    args = parser.parse_args()
    build(args.analysis_root.resolve(), args.writing_root.resolve())


if __name__ == "__main__":
    main()
