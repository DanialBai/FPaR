"""Reproducible hidden-class membership transition analysis for Paper 1.

Compares the fixed S1-S3 reference hidden class (182 LSOAs) with the single-state
hidden classes identified under each of the fifteen declared price states, and
profiles the retained, entering and exiting areas under the electricity-only and
gas-only threefold conditions. Consumes sealed canonical runs; never edits them.
Run with CES_env Python. Independent validation is required before the
canonical pointer is written.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/six_area_hidden_membership_transition_v1/run_20260911_01"
PRICE_SPACE = ROOT / "outputs/six_area_price_space_revision_v1"
HIDDEN = ROOT / "outputs/six_area_hidden_fuel_price_exposure_v2"
CITY = ROOT / "outputs/six_area_city_mechanisms_v1/run_20260906_01"
PLAN = ROOT / "docs/paper1-hidden-membership-transition-design-20260911.json"

CITIES = {"E06000023": "Bristol, City of", "E08000003": "Manchester", "E08000012": "Liverpool",
          "E08000025": "Birmingham", "E08000029": "Solihull", "E09000033": "Westminster"}
PROFILE_STATES = ["electricity_3x", "gas_3x"]
GROUPS = ["retained", "entering", "exiting", "comparison_remaining"]
DRAWS, SEED = 1000, 20260911
VARIABLES = {
    "electric_heating": "price_carrier__electricity",
    "mains_gas_heating": "price_carrier__mains_gas",
    "flats": "property_type__flat",
    "built_after_1990": None,  # constructed below
    "built_before_1930": "construction_age__pre_1930",
    "epc_a_c": None,
    "epc_e_g": "epc_band__E_G",
    "private_renting": "tenure_proxy__private_rented",
    "social_renting": "tenure_proxy__social_rented",
    "owner_occupied": "tenure_proxy__owner_occupied",
    "home_size": "total_floor_area",
    "average_income": "income_dist_msoa_mean_mean_income",
    "lower_income": "income_dist_msoa_mean_q10",
    "common_gas_increment": "common_gas",
    "common_electricity_increment": "common_electricity",
    "reference_fpar": "mean_property_FPaR_P90_core_eligible",
    "official_fuel_poverty_2024": "official_fuel_poverty_rate_2024",
    "mean_p90_s0": None,
    "mean_p90_state": None,
    "core_property_count": "core_risk_eligible_count",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def verified_run(layer_dir: Path) -> tuple[Path, dict]:
    pointer = json.loads((layer_dir / "canonical_run.json").read_text(encoding="utf-8"))
    run = layer_dir / pointer["relative_path"]
    manifest = run / "qa/run_manifest.json"
    if pointer.get("qa_status") != "PASS" or sha(manifest) != pointer["run_manifest_sha256"]:
        raise RuntimeError(f"Unverified canonical input: {layer_dir}")
    return run, {"run": str(run.relative_to(ROOT)), "manifest_sha256": sha(manifest), "pointer_sha256": sha(layer_dir / "canonical_run.json")}


def city_mechanism_inputs() -> dict:
    qa = pd.read_csv(CITY / "qa.csv")
    if not qa.status.eq("PASS").all():
        raise RuntimeError("City-mechanism run has failing checks")
    return {"run": str(CITY.relative_to(ROOT)), "manifest_sha256": sha(CITY / "manifest.json"), "qa_pass": int(len(qa))}


def load_frame(price_run: Path, hidden_run: Path, checks: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    def check(name, ok, observed):
        checks.append({"check_id": name, "status": "PASS" if bool(ok) else "FAIL", "observed": str(observed)})
        if not ok:
            raise AssertionError((name, observed))

    scen = pd.read_csv(price_run / "analytical/scenario_lsoa.csv")
    core = pd.read_csv(hidden_run / "analytical/lsoa_hidden_exposure_core.csv")
    profile = pd.read_csv(hidden_run / "analytical/lsoa_mechanism_profile.csv")
    housing = pd.read_csv(hidden_run / "analytical/lsoa_housing_composition.csv")
    accounting = pd.read_csv(CITY / "lsoa_price_accounting.csv")

    assessable = core[core.robust_visibility_misalignment.notna()].copy()
    assessable["reference_group"] = np.select(
        [assessable.hidden_fuel_price_exposure_broad.eq(True), assessable.high_future_risk.eq(True),
         assessable.not_high_official_fuel_poverty.eq(True)], ["hidden", "visible", "below_both"], default="mirror")
    check("reference_group_counts", assessable.reference_group.value_counts().to_dict() == {"below_both": 1131, "visible": 259, "hidden": 182, "mirror": 182},
          assessable.reference_group.value_counts().to_dict())
    s0 = scen[scen.scenario_id.eq("S0") & scen.assessable.eq(True)]
    merged = assessable.merge(s0[["lsoa21cd", "reference_group"]].rename(columns={"reference_group": "published_reference_group"}), on="lsoa21cd", validate="one_to_one")
    check("reference_groups_match_price_space_run", merged.reference_group.replace({"mirror": "other"}).eq(merged.published_reference_group).all(), len(merged))

    housing = housing[housing.population.eq("core")].copy()
    cat = housing[housing.summary_type.eq("categorical_share")].copy()
    cat["feature"] = cat.dimension + "__" + cat.group_value
    check("categorical_shares_complete", np.allclose(cat.groupby(["lsoa21cd", "dimension"]).share.sum(), 1, atol=1e-10), "shares sum to one within each dimension")
    cat = cat.pivot(index="lsoa21cd", columns="feature", values="share").fillna(0.0)
    numeric = housing[housing.summary_type.eq("numeric_stock_summary")].pivot(index="lsoa21cd", columns="group_value", values="mean")
    frame = (assessable[["lsoa21cd", "msoa21cd", "ladcd", "ladnm", "reference_group", "official_fuel_poverty_rate_2024",
                         "mean_property_FPaR_P90_core_eligible", "core_risk_eligible_count", "core_eligible_share_of_coverage"]]
             .merge(profile[["lsoa21cd", "income_dist_msoa_mean_mean_income", "income_dist_msoa_mean_q10"]], on="lsoa21cd", validate="one_to_one")
             .merge(cat, on="lsoa21cd", validate="one_to_one").merge(numeric, on="lsoa21cd", validate="one_to_one")
             .merge(accounting[["lsoa21cd", "common_gas", "common_electricity", "common_standing", "core_property_count"]], on="lsoa21cd", validate="one_to_one"))
    check("assessable_frame_complete", len(frame) == 1754 and frame.lsoa21cd.is_unique, len(frame))
    check("core_counts_consistent", frame.core_risk_eligible_count.eq(frame.core_property_count).all(), "hidden-run and city-run core counts agree")
    frame["built_after_1990"] = frame["construction_age__1991_2011"] + frame["construction_age__2012_plus"]
    frame["epc_a_c"] = frame["epc_band__A_B"] + frame["epc_band__C"]
    s0_p90 = s0.set_index("lsoa21cd").mean_p90
    frame["mean_p90_s0"] = frame.lsoa21cd.map(s0_p90)
    for name, source in VARIABLES.items():
        if source is not None and name != "mean_p90_state":
            frame[name] = frame[source]
    check("profile_variables_finite", np.isfinite(frame[[v for v in VARIABLES if v != "mean_p90_state"]]).all().all(), "all finite")
    return frame, scen


def classify(frame: pd.DataFrame, scen: pd.DataFrame, state: str) -> pd.Series:
    """Transition label of each assessable LSOA relative to the reference hidden class."""
    s = scen[scen.scenario_id.eq(state) & scen.assessable.eq(True)].set_index("lsoa21cd")
    state_hidden = frame.lsoa21cd.map(s.hidden_single_state_p90).astype(bool)
    reference_hidden = frame.reference_group.eq("hidden")
    labels = np.select(
        [reference_hidden & state_hidden, ~reference_hidden & state_hidden, reference_hidden & ~state_hidden,
         frame.reference_group.eq("below_both"), frame.reference_group.eq("visible")],
        ["retained", "entering", "exiting", "comparison_remaining", "visible_not_hidden"], default="mirror_not_hidden")
    return pd.Series(labels, index=frame.index, name="transition_group")


def transition_counts(frame: pd.DataFrame, scen: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for state in [s for s in scen.scenario_id.unique()]:
        lab = classify(frame, scen, state)
        s = scen[scen.scenario_id.eq(state) & scen.assessable.eq(True)].set_index("lsoa21cd")
        for ladcd, part in frame.groupby("ladcd"):
            g = lab.loc[part.index]
            rows.append({"scenario_id": state, "ladcd": ladcd, "ladnm": CITIES[ladcd], "reference_hidden": int(part.reference_group.eq("hidden").sum()),
                         "state_hidden": int(part.lsoa21cd.map(s.hidden_single_state_p90).astype(bool).sum()),
                         "retained": int(g.eq("retained").sum()), "entering": int(g.eq("entering").sum()), "exiting": int(g.eq("exiting").sum()),
                         "entering_from_below_both": int((g.eq("entering") & part.reference_group.eq("below_both")).sum()),
                         "exiting_to_high_visible": int((g.eq("exiting") & part.lsoa21cd.map(s.high_single_state_p90).astype(bool)).sum())})
        g = lab
        total = {"scenario_id": state, "ladcd": "ALL", "ladnm": "Six areas", "reference_hidden": int(frame.reference_group.eq("hidden").sum()),
                 "state_hidden": int(frame.lsoa21cd.map(s.hidden_single_state_p90).astype(bool).sum()), "retained": int(g.eq("retained").sum()),
                 "entering": int(g.eq("entering").sum()), "exiting": int(g.eq("exiting").sum()),
                 "entering_from_below_both": int((g.eq("entering") & frame.reference_group.eq("below_both")).sum()),
                 "exiting_to_high_visible": int((g.eq("exiting") & frame.lsoa21cd.map(s.high_single_state_p90).astype(bool)).sum())}
        rows.append(total)
    counts = pd.DataFrame(rows)
    union = counts.reference_hidden + counts.entering
    counts["jaccard_vs_reference"] = counts.retained / union
    return counts


def bootstrap_profiles(frame: pd.DataFrame, label: pd.Series, state: str, variables: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pooled six-area equal-LSOA means with stratified whole-MSOA bootstrap within each LAD."""
    rng = np.random.default_rng(SEED)
    f = frame.assign(group=label.to_numpy())
    lads = sorted(f.ladcd.unique())
    cluster_lists = {lad: sorted(f.loc[f.ladcd.eq(lad), "msoa21cd"].unique()) for lad in lads}
    draws = {lad: rng.multinomial(len(c), np.full(len(c), 1 / len(c)), size=DRAWS) for lad, c in cluster_lists.items()}
    samples = {}
    for group in GROUPS:
        numerator = np.zeros((DRAWS, len(variables)))
        denominator = np.zeros(DRAWS)
        g = f[f.group.eq(group)]
        for lad in lads:
            clusters = cluster_lists[lad]
            index = {m: i for i, m in enumerate(clusters)}
            counts = np.zeros(len(clusters))
            sums = np.zeros((len(clusters), len(variables)))
            for msoa, part in g[g.ladcd.eq(lad)].groupby("msoa21cd"):
                counts[index[msoa]] = len(part)
                sums[index[msoa]] = part[variables].sum().to_numpy()
            numerator += draws[lad] @ sums
            denominator += draws[lad] @ counts
        samples[group] = np.divide(numerator, denominator[:, None], out=np.full_like(numerator, np.nan), where=denominator[:, None] > 0)
    rows, contrasts = [], []
    for group in GROUPS:
        g = f[f.group.eq(group)]
        for j, var in enumerate(variables):
            lo, hi = np.nanquantile(samples[group][:, j], [0.025, 0.975])
            rows.append(dict(scenario_id=state, group=group, variable=var, mean=float(g[var].mean()), median=float(g[var].median()),
                             ci_low=float(lo), ci_high=float(hi), n_lsoa=int(len(g)), n_msoa=int(g.msoa21cd.nunique()), n_lad=int(g.ladcd.nunique()),
                             successful_draws=int(np.isfinite(samples[group][:, j]).sum()), bootstrap_draws=DRAWS, seed=SEED,
                             weighting="equal_LSOA_pooled_six_areas", resampling="whole MSOA within LAD, stratified by LAD"))
    for a, b in [("entering", "retained"), ("exiting", "retained"), ("entering", "comparison_remaining"), ("exiting", "comparison_remaining"), ("entering", "exiting")]:
        for j, var in enumerate(variables):
            diff = samples[a][:, j] - samples[b][:, j]
            lo, hi = np.nanquantile(diff, [0.025, 0.975])
            contrasts.append(dict(scenario_id=state, contrast=f"{a}_minus_{b}", variable=var,
                                  difference=float(f.loc[f.group.eq(a), var].mean() - f.loc[f.group.eq(b), var].mean()),
                                  ci_low=float(lo), ci_high=float(hi), successful_draws=int(np.isfinite(diff).sum())))
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def geometry(frame: pd.DataFrame, scen: pd.DataFrame, states: list[str]) -> pd.DataFrame:
    """Exposure relative to each within-LAD upper-quarter cut-off, for the reclassification geometry."""
    g = frame[["lsoa21cd", "msoa21cd", "ladcd", "ladnm", "reference_group", "official_fuel_poverty_rate_2024", "mean_property_FPaR_P90_core_eligible", "mean_p90_s0"]].copy()
    for ladcd, idx in g.groupby("ladcd").groups.items():
        g.loc[idx, "reference_fpar_cutoff"] = np.percentile(g.loc[idx, "mean_property_FPaR_P90_core_eligible"], 75)
        g.loc[idx, "official_fuel_poverty_cutoff"] = np.percentile(g.loc[idx, "official_fuel_poverty_rate_2024"], 75)
    g["reference_fpar_ratio_to_cutoff"] = g.mean_property_FPaR_P90_core_eligible / g.reference_fpar_cutoff
    g["official_below_top_quarter"] = g.official_fuel_poverty_rate_2024 < g.official_fuel_poverty_cutoff
    for state in states:
        s = scen[scen.scenario_id.eq(state) & scen.assessable.eq(True)].set_index("lsoa21cd")
        g[f"mean_p90_{state}"] = g.lsoa21cd.map(s.mean_p90)
        for ladcd, idx in g.groupby("ladcd").groups.items():
            g.loc[idx, f"{state}_cutoff"] = np.percentile(g.loc[idx, f"mean_p90_{state}"], 75)
        g[f"{state}_ratio_to_cutoff"] = g[f"mean_p90_{state}"] / g[f"{state}_cutoff"]
        g[f"{state}_transition_group"] = classify(frame, scen, state).to_numpy()
    return g


def main() -> None:
    if (OUT / "qa/run_manifest.json").exists():
        raise RuntimeError("Refusing to overwrite sealed run")
    a, q = OUT / "analytical", OUT / "qa"
    a.mkdir(parents=True, exist_ok=True)
    q.mkdir(exist_ok=True)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    checks: list[dict] = []

    def check(name, ok, observed):
        checks.append({"check_id": name, "status": "PASS" if bool(ok) else "FAIL", "observed": str(observed)})
        if not ok:
            raise AssertionError((name, observed))

    price_run, price_prov = verified_run(PRICE_SPACE)
    hidden_run, hidden_prov = verified_run(HIDDEN)
    city_prov = city_mechanism_inputs()
    frame, scen = load_frame(price_run, hidden_run, checks)
    check("fifteen_states_present", scen.scenario_id.nunique() == 15, scen.scenario_id.nunique())

    counts = transition_counts(frame, scen)
    robust = pd.read_csv(price_run / "analytical/composition_robustness.csv").set_index("scenario_id")
    totals = counts[counts.ladcd.eq("ALL")].set_index("scenario_id")
    check("state_hidden_counts_match_published", totals.state_hidden.eq(robust.loc[totals.index, "hidden_count"]).all(), totals.state_hidden.to_dict())
    check("jaccard_matches_published", np.allclose(totals.jaccard_vs_reference, robust.loc[totals.index, "hidden_jaccard_vs_reference_fpar"], atol=1e-12), totals.jaccard_vs_reference.round(3).to_dict())
    check("retained_plus_exiting_is_reference", (totals.retained + totals.exiting).eq(182).all(), "182 in every state")
    check("retained_plus_entering_is_state_hidden", (totals.retained + totals.entering).eq(totals.state_hidden).all(), "identity holds")
    e = totals.loc["electricity_3x"]
    check("electricity_3x_transition", (int(e.state_hidden), int(e.retained), int(e.entering), int(e.exiting)) == (217, 134, 83, 48), (int(e.state_hidden), int(e.retained), int(e.entering), int(e.exiting)))
    check("entering_from_below_both_only", counts.entering_from_below_both.eq(counts.entering).all(), "no entrant from mirror or visible group")
    check("exiting_leave_high_quarter", counts.exiting_to_high_visible.eq(0).all(), "no exiting area remains in the local high quarter")
    lad_sum = counts[counts.ladcd.ne("ALL")].groupby("scenario_id")[["retained", "entering", "exiting", "state_hidden"]].sum()
    check("lad_counts_sum_to_totals", lad_sum.eq(totals[["retained", "entering", "exiting", "state_hidden"]]).all().all(), "LAD rows sum to six-area rows")

    variables = [v for v in VARIABLES if v != "mean_p90_state"]
    profiles, contrasts, labels = [], [], []
    for state in PROFILE_STATES:
        lab = classify(frame, scen, state)
        f = frame.copy()
        f["mean_p90_state"] = f.lsoa21cd.map(scen[scen.scenario_id.eq(state) & scen.assessable.eq(True)].set_index("lsoa21cd").mean_p90)
        p, c = bootstrap_profiles(f, lab, state, variables + ["mean_p90_state"])
        profiles.append(p)
        contrasts.append(c)
        labels.append(pd.DataFrame({"lsoa21cd": frame.lsoa21cd, "scenario_id": state, "transition_group": lab.to_numpy()}))
    profiles = pd.concat(profiles, ignore_index=True)
    contrasts = pd.concat(contrasts, ignore_index=True)
    labels = pd.concat(labels, ignore_index=True)
    check("bootstrap_support", profiles.successful_draws.eq(DRAWS).all(), int(profiles.successful_draws.min()))
    check("means_within_intervals", (profiles.ci_low <= profiles["mean"] + 1e-12).all() and (profiles.ci_high >= profiles["mean"] - 1e-12).all(), "point means inside 95% intervals")
    pe = profiles[profiles.scenario_id.eq("electricity_3x")].set_index(["group", "variable"])
    check("electricity_3x_group_sizes", {g: int(pe.loc[(g, "flats"), "n_lsoa"]) for g in GROUPS} == {"retained": 134, "entering": 83, "exiting": 48, "comparison_remaining": 1048},
          {g: int(pe.loc[(g, "flats"), "n_lsoa"]) for g in GROUPS})
    check("share_variables_bounded", profiles[profiles.variable.isin(["electric_heating", "mains_gas_heating", "flats", "built_after_1990", "built_before_1930", "epc_a_c", "epc_e_g", "private_renting", "social_renting", "owner_occupied"])]["mean"].between(0, 1).all(), "[0,1]")
    ce = contrasts[contrasts.scenario_id.eq("electricity_3x") & contrasts.contrast.eq("entering_minus_retained")].set_index("variable")
    check("entering_more_electric_than_retained", ce.loc["electric_heating", "ci_low"] > 0, float(ce.loc["electric_heating", "difference"]))
    check("entering_more_flats_than_retained", ce.loc["flats", "ci_low"] > 0, float(ce.loc["flats", "difference"]))
    cx = contrasts[contrasts.scenario_id.eq("electricity_3x") & contrasts.contrast.eq("exiting_minus_retained")].set_index("variable")
    check("exiting_higher_lower_income_than_retained", cx.loc["lower_income", "ci_low"] > 0, float(cx.loc["lower_income", "difference"]))

    geom = geometry(frame, scen, PROFILE_STATES)
    for state in PROFILE_STATES:
        eligible = geom.official_below_top_quarter
        predicted = np.select([eligible & geom.reference_fpar_ratio_to_cutoff.ge(1) & geom[f"{state}_ratio_to_cutoff"].ge(1),
                               eligible & geom.reference_fpar_ratio_to_cutoff.lt(1) & geom[f"{state}_ratio_to_cutoff"].ge(1),
                               eligible & geom.reference_fpar_ratio_to_cutoff.ge(1) & geom[f"{state}_ratio_to_cutoff"].lt(1)],
                              ["retained", "entering", "exiting"], default="other")
        published = geom[f"{state}_transition_group"].where(geom[f"{state}_transition_group"].isin(["retained", "entering", "exiting"]), "other")
        check(f"{state}_geometry_reproduces_classes", np.array_equal(predicted, published.to_numpy()), "ratio-to-cut-off quadrants equal published transition classes")

    for name, table in [("membership_transition_counts", counts), ("transition_group_profiles", profiles), ("transition_group_contrasts", contrasts),
                        ("lsoa_transition_labels", labels), ("lsoa_reclassification_geometry", geom)]:
        table.to_csv(a / f"{name}.csv", index=False, float_format="%.15g")
    qa = pd.DataFrame(checks)
    qa.to_csv(q / "production_qa.csv", index=False)
    manifest = {"analysis": "six_area_hidden_membership_transition_v1", "run_id": "20260911_01", "purpose": plan["purpose"],
                "upstream": {"price_space": price_prov, "hidden": hidden_prov, "city_mechanisms": city_prov},
                "design_sha256": sha(PLAN), "script_sha256": sha(Path(__file__)),
                "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "whole MSOA within LAD, stratified by LAD", "weighting": "equal LSOA, pooled across six areas"},
                "files": {str(p.relative_to(OUT)): sha(p) for p in sorted(a.iterdir())},
                "qa": {"PASS": int(qa.status.eq("PASS").sum()), "FAIL": int(qa.status.eq("FAIL").sum())}, "interpretation": plan["interpretation"]}
    (q / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(counts[counts.scenario_id.isin(PROFILE_STATES)].to_string(index=False), flush=True)
    print(profiles[profiles.scenario_id.eq("electricity_3x")].pivot(index="variable", columns="group", values="mean").round(4).to_string(), flush=True)
    print(qa.to_string(index=False), flush=True)
    print("Published transition analysis; independent validation required before canonical pointer.", flush=True)


if __name__ == "__main__":
    main()
