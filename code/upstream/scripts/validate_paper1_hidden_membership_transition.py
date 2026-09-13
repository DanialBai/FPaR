"""Independent reconstruction of the hidden-class membership transition run.

Recomputes transition classes, counts, pooled profile means and reclassification
geometry from the sealed upstream inputs by a separate code path, compares them
with the published tables, and writes the canonical pointer when all checks pass.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/six_area_hidden_membership_transition_v1/run_20260911_01"


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    checks: list[dict] = []

    def check(name, ok, value):
        checks.append({"check_id": name, "status": "PASS" if bool(ok) else "FAIL", "observed": str(value)})

    manifest = json.loads((OUT / "qa/run_manifest.json").read_text(encoding="utf-8"))
    check("published_file_hashes", all(digest(OUT / p) == h for p, h in manifest["files"].items()), len(manifest["files"]))
    price_run = ROOT / manifest["upstream"]["price_space"]["run"]
    hidden_run = ROOT / manifest["upstream"]["hidden"]["run"]
    city_run = ROOT / manifest["upstream"]["city_mechanisms"]["run"]
    check("upstream_manifests_unchanged", digest(price_run / "qa/run_manifest.json") == manifest["upstream"]["price_space"]["manifest_sha256"]
          and digest(hidden_run / "qa/run_manifest.json") == manifest["upstream"]["hidden"]["manifest_sha256"]
          and digest(city_run / "manifest.json") == manifest["upstream"]["city_mechanisms"]["manifest_sha256"], "three upstream manifests")

    scen = pd.read_csv(price_run / "analytical/scenario_lsoa.csv")
    core = pd.read_csv(hidden_run / "analytical/lsoa_hidden_exposure_core.csv").set_index("lsoa21cd")
    counts = pd.read_csv(OUT / "analytical/membership_transition_counts.csv")
    labels = pd.read_csv(OUT / "analytical/lsoa_transition_labels.csv")
    profiles = pd.read_csv(OUT / "analytical/transition_group_profiles.csv")
    contrasts = pd.read_csv(OUT / "analytical/transition_group_contrasts.csv")
    geom = pd.read_csv(OUT / "analytical/lsoa_reclassification_geometry.csv")

    # Independent transition classes from flags alone (set algebra rather than np.select).
    reference_hidden = set(core.index[core.hidden_fuel_price_exposure_broad.eq(True)])
    check("reference_hidden_182", len(reference_hidden) == 182, len(reference_hidden))
    below_both = set(core.index[core.robust_visibility_misalignment.notna() & core.high_future_risk.eq(False) & core.not_high_official_fuel_poverty.eq(True)])
    all_ok = True
    for state, s in scen[scen.assessable.eq(True)].groupby("scenario_id"):
        state_hidden = set(s.lsoa21cd[s.hidden_single_state_p90.astype(bool)])
        state_high = set(s.lsoa21cd[s.high_single_state_p90.astype(bool)])
        retained, entering, exiting = reference_hidden & state_hidden, state_hidden - reference_hidden, reference_hidden - state_hidden
        row = counts[counts.scenario_id.eq(state) & counts.ladcd.eq("ALL")].iloc[0]
        ok = (len(retained), len(entering), len(exiting), len(state_hidden)) == (row.retained, row.entering, row.exiting, row.state_hidden)
        ok &= abs(len(retained) / len(reference_hidden | state_hidden) - row.jaccard_vs_reference) < 1e-12
        ok &= entering <= below_both and not (exiting & state_high)
        lad = core.ladcd
        for ladcd, part in counts[counts.scenario_id.eq(state) & counts.ladcd.ne("ALL")].set_index("ladcd").iterrows():
            ok &= (sum(lad[x] == ladcd for x in retained), sum(lad[x] == ladcd for x in entering), sum(lad[x] == ladcd for x in exiting)) == (part.retained, part.entering, part.exiting)
        if state in labels.scenario_id.unique():
            lab = labels[labels.scenario_id.eq(state)].set_index("lsoa21cd").transition_group
            ok &= set(lab.index[lab.eq("retained")]) == retained and set(lab.index[lab.eq("entering")]) == entering and set(lab.index[lab.eq("exiting")]) == exiting
            ok &= set(lab.index[lab.eq("comparison_remaining")]) == below_both - entering
        all_ok &= bool(ok)
    check("independent_transition_counts_all_states", all_ok, int(scen.scenario_id.nunique()))
    e = counts[counts.scenario_id.eq("electricity_3x") & counts.ladcd.eq("ALL")].iloc[0]
    check("electricity_3x_headline", (int(e.state_hidden), int(e.retained), int(e.entering), int(e.exiting)) == (217, 134, 83, 48), (int(e.state_hidden), int(e.retained), int(e.entering), int(e.exiting)))

    # Independent profile means from the long-format housing table and upstream LSOA facts.
    housing = pd.read_csv(hidden_run / "analytical/lsoa_housing_composition.csv")
    housing = housing[housing.population.eq("core")]
    profile = pd.read_csv(hidden_run / "analytical/lsoa_mechanism_profile.csv").set_index("lsoa21cd")
    accounting = pd.read_csv(city_run / "lsoa_price_accounting.csv").set_index("lsoa21cd")

    def share(dimension, values):
        t = housing[housing.dimension.eq(dimension) & housing.group_value.isin(values)].groupby("lsoa21cd").share.sum()
        return t.reindex(core.index).fillna(0.0)

    facts = pd.DataFrame({
        "electric_heating": share("price_carrier", ["electricity"]), "mains_gas_heating": share("price_carrier", ["mains_gas"]),
        "flats": share("property_type", ["flat"]), "built_after_1990": share("construction_age", ["1991_2011", "2012_plus"]),
        "built_before_1930": share("construction_age", ["pre_1930"]), "epc_a_c": share("epc_band", ["A_B", "C"]), "epc_e_g": share("epc_band", ["E_G"]),
        "private_renting": share("tenure_proxy", ["private_rented"]), "social_renting": share("tenure_proxy", ["social_rented"]), "owner_occupied": share("tenure_proxy", ["owner_occupied"]),
        "home_size": housing[housing.summary_type.eq("numeric_stock_summary") & housing.group_value.eq("total_floor_area")].set_index("lsoa21cd")["mean"].reindex(core.index),
        "average_income": profile.income_dist_msoa_mean_mean_income.reindex(core.index), "lower_income": profile.income_dist_msoa_mean_q10.reindex(core.index),
        "common_gas_increment": accounting.common_gas.reindex(core.index), "common_electricity_increment": accounting.common_electricity.reindex(core.index),
        "reference_fpar": core.mean_property_FPaR_P90_core_eligible, "official_fuel_poverty_2024": core.official_fuel_poverty_rate_2024,
        "mean_p90_s0": scen[scen.scenario_id.eq("S0")].set_index("lsoa21cd").mean_p90.reindex(core.index), "core_property_count": core.core_risk_eligible_count.astype(float)})
    max_err = 0.0
    for state in labels.scenario_id.unique():
        lab = labels[labels.scenario_id.eq(state)].set_index("lsoa21cd").transition_group
        facts_state = facts.assign(mean_p90_state=scen[scen.scenario_id.eq(state)].set_index("lsoa21cd").mean_p90.reindex(core.index))
        for group in ["retained", "entering", "exiting", "comparison_remaining"]:
            members = lab.index[lab.eq(group)]
            pub = profiles[profiles.scenario_id.eq(state) & profiles.group.eq(group)].set_index("variable")
            for var in pub.index:
                max_err = max(max_err, abs(facts_state.loc[members, var].mean() - pub.loc[var, "mean"]))
                if pub.loc[var, "n_lsoa"] != len(members):
                    max_err = np.inf
            for c in contrasts[contrasts.scenario_id.eq(state) & contrasts.contrast.str.startswith(group + "_minus_")].itertuples():
                other = lab.index[lab.eq(c.contrast.split("_minus_")[1])]
                max_err = max(max_err, abs(facts_state.loc[members, c.variable].mean() - facts_state.loc[other, c.variable].mean() - c.difference))
    check("independent_profile_means_and_differences", max_err < 1e-9, max_err)
    check("intervals_bracket_means", (profiles.ci_low <= profiles["mean"] + 1e-12).all() and (profiles.ci_high >= profiles["mean"] - 1e-12).all(), "all rows")
    check("bootstrap_draw_support", profiles.successful_draws.eq(profiles.bootstrap_draws).all() and contrasts.successful_draws.eq(1000).all(), int(profiles.successful_draws.min()))
    pe = profiles[profiles.scenario_id.eq("electricity_3x")].pivot(index="variable", columns="group", values="mean")
    check("entering_profile_direction", pe.loc["electric_heating", "entering"] > pe.loc["electric_heating", "retained"] > pe.loc["electric_heating", "exiting"]
          and pe.loc["flats", "entering"] > pe.loc["flats", "retained"] and pe.loc["common_gas_increment", "entering"] < pe.loc["common_gas_increment", "retained"],
          pe.loc[["electric_heating", "flats", "common_gas_increment"]].round(3).to_dict())

    # Independent geometry: quadrants of exposure relative to each within-LAD upper-quarter cut-off.
    ok = True
    for state in ["electricity_3x", "gas_3x"]:
        s = scen[scen.scenario_id.eq(state) & scen.assessable.eq(True)].set_index("lsoa21cd")
        g = geom.set_index("lsoa21cd")
        for ladcd, part in g.groupby("ladcd"):
            ref_cut = np.percentile(part.mean_property_FPaR_P90_core_eligible, 75)
            state_cut = np.percentile(s.mean_p90.reindex(part.index), 75)
            fp_cut = np.percentile(part.official_fuel_poverty_rate_2024, 75)
            ok &= np.allclose(part.reference_fpar_ratio_to_cutoff, part.mean_property_FPaR_P90_core_eligible / ref_cut)
            ok &= np.allclose(part[f"{state}_ratio_to_cutoff"], s.mean_p90.reindex(part.index) / state_cut)
            eligible = part.official_fuel_poverty_rate_2024 < fp_cut
            hidden_state = eligible & (s.mean_p90.reindex(part.index) >= state_cut)
            ok &= hidden_state.eq(s.hidden_single_state_p90.reindex(part.index).astype(bool)).all()
            lab = part[f"{state}_transition_group"]
            ok &= lab.eq("entering").eq(hidden_state & (part.mean_property_FPaR_P90_core_eligible < ref_cut) & ~part.index.isin(list(reference_hidden))).all()
        all_lab = geom[f"{state}_transition_group"]
        ok &= (all_lab.eq("entering").sum(), all_lab.eq("exiting").sum(), all_lab.eq("retained").sum()) == tuple(counts[counts.scenario_id.eq(state) & counts.ladcd.eq("ALL")].iloc[0][["entering", "exiting", "retained"]])
    check("independent_geometry_and_cutoffs", ok, "within-LAD 75th percentile rule reproduces states and labels")
    check("geometry_covers_assessable", len(geom) == 1754 and geom.lsoa21cd.is_unique, len(geom))

    table = pd.DataFrame(checks)
    table.to_csv(OUT / "qa/independent_validation.csv", index=False)
    print(table.to_string(index=False), flush=True)
    if table.status.eq("FAIL").any():
        raise RuntimeError("Independent validation failed")
    manifest["independent_validation"] = {"script_sha256": digest(Path(__file__)), "PASS": int(len(table)), "FAIL": 0, "report_sha256": digest(OUT / "qa/independent_validation.csv")}
    (OUT / "qa/run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pointer = {"run_id": "20260911_01", "relative_path": OUT.name, "qa_status": "PASS", "run_manifest_sha256": digest(OUT / "qa/run_manifest.json"),
               "scope": "hidden-class membership transition across the fifteen declared price states; profiles of retained, entering and exiting areas"}
    (OUT.parent / "canonical_run.json").write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
    print("Independent validation passed; canonical pointer written.", flush=True)


if __name__ == "__main__":
    main()
