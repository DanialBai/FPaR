"""Reproducible city profiles and income-free price accounting for Figure 5.

Consumes accepted canonical inputs; never changes their pointers or classifications.
Run with CES_env. The analytical extension is separate from the canonical risk run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
WRITING = ROOT.parent / "Household Fuel Price Risk Paper"
RUN = ROOT / "outputs/six_area_city_mechanisms_v1/run_20260906_01"
CITIES = ["Bristol, City of", "Manchester", "Liverpool", "Birmingham", "Solihull", "Westminster"]
SHORT = {x: x.replace(", City of", "") for x in CITIES}
GROUPS = ["hidden", "visible", "comparison"]
COLOURS = {"hidden": "#E69F00", "visible": "#0072B2", "comparison": "#777777"}
MARKERS = {"hidden": "o", "visible": "s", "comparison": "D"}
LABELS = {"hidden": "Hidden", "visible": "Visible", "comparison": "Comparison"}
FEATURES = {
    "average_income": ("Average income", "£ thousands / year", .001),
    "lower_income": ("Lower-end income", "£ thousands / year", .001),
    "home_size": ("Home size", "m²", 1.),
    "low_efficiency": ("Low efficiency", "% of homes", 100.),
    "private_renting": ("Private renting", "% of homes", 100.),
}
COSTS = {
    "common_gas": ("Gas", "£ / year", 1.),
    "common_electricity": ("Electricity", "£ / year", 1.),
    "common_standing": ("Standing charges", "£ / year", 1.),
}
EXTRAS = ["flats", "social_renting", "efficiency_gate", "income_spread", "risk", "regional_difference"]
PLOT_COSTS = {k: v for k, v in COSTS.items() if k != "common_standing"}
PLOT_COSTS["regional_difference"] = ("Regional price effect", "£ / year", 1.)
DRAWS, SEED = 1000, 20260906


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def check(rows: list, name: str, passed: bool, observed: object) -> None:
    rows.append(dict(check_id=name, status="PASS" if bool(passed) else "FAIL", observed=str(observed)))
    if not passed:
        raise RuntimeError(f"{name}: {observed}")


def inputs() -> tuple[dict[str, Path], dict]:
    paths, provenance = {}, {}
    layers = {
        "hidden": "six_area_hidden_fuel_price_exposure_v2",
        "cost": "six_area_required_cost_scenarios_v1",
        "price": "six_area_price_spine_v1",
    }
    for key, layer in layers.items():
        pointer = ROOT / "outputs" / layer / "canonical_run.json"
        record = json.loads(pointer.read_text(encoding="utf-8"))
        run = pointer.parent / record["relative_path"]
        manifest = run / "qa/run_manifest.json"
        if record.get("qa_status") != "PASS" or sha(manifest) != record["run_manifest_sha256"]:
            raise RuntimeError(f"Unverified canonical input: {layer}")
        provenance[key] = {"pointer_sha256": sha(pointer), "manifest_sha256": sha(manifest), "run": str(run.relative_to(ROOT))}
        paths[key + "_run"] = run
    h, c, p = [paths[x + "_run"] / "analytical" for x in ("hidden", "cost", "price")]
    paths.update(core=h/"lsoa_hidden_exposure_core.csv", profile=h/"lsoa_mechanism_profile.csv",
                 housing=h/"lsoa_housing_composition.csv", association=h/"mechanism_association_results.csv",
                 baseline=c/"property_required_cost_baseline.parquet", weights=c/"property_service_fuel_weights.parquet",
                 scenarios=c/"property_core_scenario_costs.parquet", common=p/"six_lad_common_price_spine.parquet",
                 regional=p/"regional_price_spine.parquet", region_bridge=p/"property_price_region_bridge.parquet")
    return paths, provenance


def group_data(paths: dict, qa: list) -> pd.DataFrame:
    core = pd.read_csv(paths["core"])
    profile = pd.read_csv(paths["profile"])
    housing = pd.read_csv(paths["housing"])
    core = core[core.robust_visibility_misalignment.notna()].copy()
    core["group"] = np.select(
        [core.hidden_fuel_price_exposure_broad.eq(True), core.high_future_risk.eq(True), core.not_high_official_fuel_poverty.eq(True)],
        ["hidden", "visible", "comparison"], default="mirror")
    check(qa, "fixed_class_counts", core.group.value_counts().to_dict() == {"comparison": 1131, "visible": 259, "hidden": 182, "mirror": 182}, core.group.value_counts().to_dict())
    profile = profile[["lsoa21cd", "income_dist_msoa_mean_mean_income", "income_dist_msoa_mean_q10",
                       "income_dist_msoa_mean_q90", "income_dist_msoa_mean_variance_constraint_binding_any"]]
    frame = core.merge(profile, on="lsoa21cd", validate="one_to_one")
    housing = housing[housing.population.eq("core")].copy()
    cat = housing[housing.summary_type.eq("categorical_share")].copy()
    cat["feature"] = cat.dimension + "__" + cat.group_value
    check(qa, "categorical_shares_complete", np.allclose(cat.groupby(["lsoa21cd", "dimension"]).share.sum(), 1, atol=1e-10), "absent categories have zero share")
    cat = cat.pivot(index="lsoa21cd", columns="feature", values="share").fillna(0.)
    numeric = housing[housing.summary_type.eq("numeric_stock_summary")].pivot(index="lsoa21cd", columns="group_value", values="mean")
    frame = frame.merge(cat, on="lsoa21cd", validate="one_to_one").merge(numeric, on="lsoa21cd", validate="one_to_one")
    mapping = {"average_income": "income_dist_msoa_mean_mean_income", "lower_income": "income_dist_msoa_mean_q10",
               "home_size": "total_floor_area", "low_efficiency": "epc_band__E_G", "private_renting": "tenure_proxy__private_rented",
               "flats": "property_type__flat", "social_renting": "tenure_proxy__social_rented", "risk": "mean_property_FPaR_P90_core_eligible"}
    for dest, source in mapping.items():
        frame[dest] = frame[source]
    frame["efficiency_gate"] = 1 - frame["epc_band__A_B"] - frame["epc_band__C"]
    frame["income_spread"] = np.log(frame.income_dist_msoa_mean_q90 / frame.lower_income)
    frame["income_boundary"] = frame.income_dist_msoa_mean_variance_constraint_binding_any.astype(bool)
    check(qa, "complete_assessable_profile", len(frame) == 1754 and np.isfinite(frame[list(FEATURES)]).all().all(), len(frame))
    check(qa, "group_identity_unique", frame.lsoa21cd.is_unique, frame.lsoa21cd.nunique())
    check(qa, "efficiency_gate_bounds", frame.efficiency_gate.between(-1e-10, 1+1e-10).all(), [frame.efficiency_gate.min(), frame.efficiency_gate.max()])
    return frame


def price_accounting(paths: dict, qa: list) -> pd.DataFrame:
    """Independent reconstruction from structural baselines, service weights and rates."""
    b = pd.read_parquet(paths["baseline"], columns=["property_id", "lsoa21cd", "core_scenario_eligible", "structural_required_cost_index_s0"])
    b = b[b.core_scenario_eligible.eq(True)].copy()
    w = pd.read_parquet(paths["weights"], columns=["property_id", "weight_mains_gas", "weight_electricity", "electricity_meter_exposure_flag", "gas_meter_exposure_flag"])
    r = pd.read_parquet(paths["region_bridge"], columns=["property_id", "ofgem_region"])
    b = b.merge(w, on="property_id", validate="one_to_one").merge(r, on="property_id", validate="one_to_one")
    check(qa, "core_cost_population", len(b) == 962869 and b.property_id.is_unique, len(b))
    check(qa, "service_weight_identity", np.allclose(b.weight_mains_gas+b.weight_electricity, 1, atol=1e-10), float(abs(b.weight_mains_gas+b.weight_electricity-1).max()))
    common = pd.read_parquet(paths["common"])
    common = common[common.row_role.eq("common_reference") & common.payment_method.eq("Direct Debit") & common.scenario_id.isin(["S0", "S1", "S2", "S3"]) & common.fuel.isin(["gas", "electricity"])]
    regional = pd.read_parquet(paths["regional"])
    regional = regional[regional.payment_method.eq("Direct Debit") & regional.scenario_id.isin(["S0", "S1", "S2", "S3"]) & regional.fuel.isin(["gas", "electricity"])]
    rate_cols = ["unit_rate_p_per_kwh_inc_vat", "standing_p_per_day_inc_vat"]
    check(qa, "common_price_rows", len(common) == 8 and not common.duplicated(["scenario_id", "fuel"]).any(), len(common))
    check(qa, "regional_price_keys", not regional.duplicated(["ofgem_region", "scenario_id", "fuel"]).any(), len(regional))
    lookup_c = common.set_index(["scenario_id", "fuel"])
    lookup_r = regional.set_index(["ofgem_region", "scenario_id", "fuel"])
    cost = b.structural_required_cost_index_s0.to_numpy()
    pieces = []
    for track in ["common", "actual"]:
        def rates(state, fuel, col):
            if track == "common":
                return float(lookup_c.loc[(state, fuel), col])
            return b.ofgem_region.map(lookup_r.xs((state, fuel), level=(1, 2))[col]).to_numpy(float)
        totals = {k: np.zeros(len(b)) for k in ["gas", "electricity", "standing", "floor"]}
        for state in ["S1", "S2", "S3"]:
            g = cost*b.weight_mains_gas.to_numpy()*(rates(state, "gas", rate_cols[0])/rates("S0", "gas", rate_cols[0])-1)
            e = cost*b.weight_electricity.to_numpy()*(rates(state, "electricity", rate_cols[0])/rates("S0", "electricity", rate_cols[0])-1)
            standing = sum(3.65*b[f"{fuel}_meter_exposure_flag"].to_numpy(float)*(rates(state, fuel, rate_cols[1])-rates("S0", fuel, rate_cols[1])) for fuel in ["gas", "electricity"])
            floor = np.maximum(0, -(cost+g+e+standing))
            for k, arr in zip(totals, [g, e, standing, floor]):
                totals[k] += arr/3
        t = pd.DataFrame({"lsoa21cd": b.lsoa21cd, **{f"{track}_{k}": v for k, v in totals.items()}})
        t[f"{track}_total"] = t[[f"{track}_{k}" for k in totals]].sum(axis=1)
        pieces.append(t.groupby("lsoa21cd", sort=True).mean())
    result = pieces[0].join(pieces[1])
    result["core_property_count"] = b.groupby("lsoa21cd").size()
    result["regional_difference"] = result.actual_total-result.common_total
    result["baseline_cost"] = b.groupby("lsoa21cd").structural_required_cost_index_s0.mean()
    check(qa, "common_cost_component_identity", np.allclose(result.common_total, result[["common_gas", "common_electricity", "common_standing", "common_floor"]].sum(axis=1), atol=1e-8), float(result.common_floor.max()))
    print("Checking reconstructed costs against accepted scenario facts...", flush=True)
    columns = ["lsoa21cd", "price_geography", "delta_unit_gas", "delta_unit_electricity", "delta_standing_total", "zero_floor_adjustment", "scenario_absolute_change"]
    filt = ds.field("payment_method")=="Direct Debit"
    filt = filt & ds.field("scenario_id").isin(["S1", "S2", "S3"])
    scanner = ds.dataset(paths["scenarios"], format="parquet").scanner(columns=columns, filter=filt, batch_size=262144)
    partials = []
    for batch in scanner.to_batches():
        v = batch.to_pandas()
        v["fact_count"] = 1
        partials.append(v.groupby(["lsoa21cd", "price_geography"], sort=False)[columns[2:]+["fact_count"]].sum())
    reference = pd.concat(partials).groupby(level=[0, 1]).sum()
    counts = reference.pop("fact_count")
    reference = reference.div(counts, axis=0)
    check(qa, "accepted_fact_count", int(counts.sum()) == 962869*6, int(counts.sum()))
    for track, geography in [("common", "six_lad_common_reference"), ("actual", "actual_region")]:
        ref = reference.xs(geography, level=1).reindex(result.index)
        cols = [f"{track}_{x}" for x in ["gas", "electricity", "standing", "floor", "total"]]
        error = np.max(abs(ref.to_numpy()-result[cols].to_numpy()))
        check(qa, f"independent_{track}_cost_reconstruction", np.isfinite(error) and error < 1e-7, error)
        check(qa, f"{track}_lsoa_property_counts", np.array_equal(counts.xs(geography, level=1).reindex(result.index).to_numpy(), 3*result.core_property_count.to_numpy()), len(result))
    return result.reset_index()


def bootstrap_profiles(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    variables = list(FEATURES)+list(COSTS)+EXTRAS
    rows, contrasts = [], []
    rng = np.random.default_rng(SEED)
    for city in CITIES:
        c = frame[frame.ladnm.eq(city)].copy()
        clusters = sorted(c.msoa21cd.unique())
        cluster_index = {x: i for i, x in enumerate(clusters)}
        draws = rng.multinomial(len(clusters), np.full(len(clusters), 1/len(clusters)), size=DRAWS)
        samples = {}
        for group in GROUPS:
            g = c[c.group.eq(group)]
            counts = np.zeros(len(clusters)); sums = np.zeros((len(clusters), len(variables)))
            for msoa, part in g.groupby("msoa21cd"):
                idx = cluster_index[msoa]; counts[idx] = len(part); sums[idx] = part[variables].sum().to_numpy()
            numerator = draws@sums
            denominator = draws@counts
            simulated = np.divide(numerator, denominator[:, None], out=np.full_like(numerator, np.nan), where=denominator[:, None]>0)
            samples[group] = simulated
            for j, var in enumerate(variables):
                low, high = np.nanquantile(simulated[:, j], [.025, .975])
                rows.append(dict(ladnm=city, group=group, variable=var, mean=g[var].mean(), median=g[var].median(),
                                 ci_low=low, ci_high=high, n_lsoa=len(g), n_msoa=g.msoa21cd.nunique(),
                                 successful_draws=int(np.isfinite(simulated[:, j]).sum()), bootstrap_draws=DRAWS,
                                 seed=SEED, weighting="equal_LSOA_within_city_group"))
        for comparator in ["comparison", "visible"]:
            for j, var in enumerate(variables):
                simulated = samples["hidden"][:, j]-samples[comparator][:, j]
                low, high = np.nanquantile(simulated, [.025, .975])
                contrasts.append(dict(ladnm=city, contrast="hidden_minus_"+comparator, variable=var,
                                      difference=c.loc[c.group.eq("hidden"),var].mean()-c.loc[c.group.eq(comparator),var].mean(),
                                      ci_low=low, ci_high=high, successful_draws=int(np.isfinite(simulated).sum())))
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def sensitivities(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed-label support checks and a pooled, risk-conditioned H--V comparison."""
    rows, conditional = [], []
    samples = {"all_assessable": frame, "high_support": frame[frame.core_eligible_share_of_coverage.ge(.8)],
               "income_boundary_excluded": frame[~frame.income_boundary], "without_westminster": frame[frame.ladnm.ne("Westminster")]}
    for name, data in samples.items():
        for (city, group), part in data[data.group.isin(GROUPS)].groupby(["ladnm", "group"]):
            for var in list(FEATURES)+["flats", "efficiency_gate", "income_spread", "risk"]:
                rows.append(dict(sensitivity=name, ladnm=city, group=group, variable=var, mean=part[var].mean(), n_lsoa=len(part), n_msoa=part.msoa21cd.nunique(), boundary_count=int(part.income_boundary.sum())))
        high = data[data.group.isin(["hidden", "visible"])].copy()
        # The pooled contrast conditions on log exposure, city-specific slopes and
        # fixed effects; it is descriptive and does not identify causal effects.
        high = high.groupby("ladnm").filter(lambda g: g.group.nunique()==2)
        city = pd.get_dummies(high.ladnm, dtype=float)
        risk = np.log(high.risk)
        risk = risk-high.assign(_r=risk).groupby("ladnm")._r.transform("mean")
        design = pd.concat([city, city.mul(risk, axis=0).add_prefix("risk__"), high.group.eq("hidden").astype(float).rename("hidden")], axis=1)
        for var in list(FEATURES)+["efficiency_gate", "flats"]:
            fit = sm.OLS(high[var].astype(float), design.astype(float)).fit(cov_type="cluster", cov_kwds={"groups": high.msoa21cd, "use_correction": True}, use_t=True)
            ci = fit.conf_int().loc["hidden"]
            conditional.append(dict(sensitivity=name, variable=var, difference=fit.params["hidden"], ci_low=ci.iloc[0], ci_high=ci.iloc[1],
                                    n_lsoa=len(high), n_msoa=high.msoa21cd.nunique(), n_cities=high.ladnm.nunique(), design_rank=np.linalg.matrix_rank(design), design_columns=design.shape[1]))
    return pd.DataFrame(rows), pd.DataFrame(conditional)


def analyse(run: Path) -> dict:
    run.mkdir(parents=True, exist_ok=True)
    paths, provenance = inputs()
    qa = []
    print("Preparing fixed city groups...", flush=True)
    frame = group_data(paths, qa)
    costs = price_accounting(paths, qa)
    frame = frame.merge(costs, on="lsoa21cd", validate="one_to_one")
    check(qa, "complete_price_profile_join", len(frame)==1754 and frame[list(COSTS)].notna().all().all(), len(frame))
    print("Bootstrapping city profiles...", flush=True)
    profiles, contrasts = bootstrap_profiles(frame)
    check(qa, "city_group_profile_count", len(profiles)==6*3*(len(FEATURES)+len(COSTS)+len(EXTRAS)), len(profiles))
    check(qa, "profile_intervals_finite", np.isfinite(profiles[["mean", "ci_low", "ci_high"]]).all().all(), int(profiles.successful_draws.min()))
    check(qa, "bootstrap_support", profiles.successful_draws.ge(850).all(), int(profiles.successful_draws.min()))
    old = pd.read_csv(paths["association"], low_memory=False)
    old = old[old.profile_scope.eq("broad_not_high_official_fp") & old.profile_level.eq("lad")]
    mapping = {"average_income": "income_dist_msoa_mean_mean_income", "lower_income": "income_dist_msoa_mean_q10", "home_size": "stock__total_floor_area__mean", "low_efficiency": "epc_band__E_G", "private_renting": "tenure_proxy__private_rented"}
    errors = []
    for var, legacy in mapping.items():
        o = old[old.profile_variable.eq(legacy)].set_index("profile_ladnm")
        for group, value in [("hidden", "member_mean"), ("comparison", "comparator_mean")]:
            now = profiles[profiles.variable.eq(var) & profiles.group.eq(group)].set_index("ladnm")
            errors.extend(abs(now.loc[CITIES,"mean"].to_numpy()-o.loc[CITIES,value].to_numpy()))
    check(qa, "accepted_profile_means_reproduced", max(errors)<1e-8, max(errors))
    sens, conditional = sensitivities(frame)
    check(qa, "conditional_design_full_rank", conditional.design_rank.eq(conditional.design_columns).all(), conditional.design_rank.unique().tolist())
    check(qa, "conditional_estimates_finite", np.isfinite(conditional[["difference", "ci_low", "ci_high"]]).all().all(), len(conditional))
    block = pd.read_csv(paths["association"], low_memory=False)
    block = block[block.model_role.eq("order_invariant_cv_r2_contribution")].copy()
    block["share"] = block.coefficient/block.full_minus_control_cv_r2
    check(qa, "accepted_block_shares", len(block)==4 and abs(block.share.sum()-1)<1e-10, block.share.sum())
    # Compute risk-range overlap without claiming the H--V groups are matched.
    overlap = []
    for city in CITIES:
        h = frame[frame.ladnm.eq(city)&frame.group.eq("hidden")].risk
        v = frame[frame.ladnm.eq(city)&frame.group.eq("visible")].risk
        lo, hi = max(h.min(),v.min()), min(h.max(),v.max())
        overlap.append(dict(ladnm=city, hidden_n=len(h), visible_n=len(v), hidden_mean=h.mean(), visible_mean=v.mean(), overlap_low=lo, overlap_high=hi,
                            hidden_in_overlap=int(h.between(lo,hi).sum()), visible_in_overlap=int(v.between(lo,hi).sum())))
    frame_cols = ["lsoa21cd", "msoa21cd", "ladnm", "group", "core_eligible_share_of_coverage", "income_boundary", *FEATURES, *COSTS, *EXTRAS, "common_floor", "common_total", "actual_total", "core_property_count"]
    tables = {"lsoa_city_mechanisms.csv": frame[frame_cols], "city_group_profiles.csv": profiles, "city_group_contrasts.csv": contrasts,
              "city_profile_sensitivities.csv": sens, "risk_conditioned_hidden_visible.csv": conditional,
              "high_exposure_overlap.csv": pd.DataFrame(overlap), "lsoa_price_accounting.csv": costs,
              "block_contributions.csv": block[["term", "coefficient", "share", "control_cv_r2", "full_cv_r2", "full_minus_control_cv_r2", "ordering_count"]],
              "qa.csv": pd.DataFrame(qa)}
    for name, data in tables.items():
        data.to_csv(run/name, index=False, float_format="%.15g")
    record = {"analysis": "six_area_city_mechanisms_v1", "run_id": "20260906_01", "upstream": provenance,
              "script_sha256": sha(Path(__file__)), "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "whole MSOA within LAD", "empty_group_draws": "excluded per group/contrast; successful counts published"},
              "price_design": "Equal-weight S1--S3 common-reference Direct Debit cost increments relative to S0, without income division",
              "inputs": {k: {"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for k,p in paths.items() if p.is_file()},
              "tables": {name: sha(run/name) for name in tables}, "qa": {"pass": len(qa), "fail": 0}}
    (run/"manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Analytical QA: {len(qa)} PASS / 0 FAIL", flush=True)
    return record


def load_verified(run: Path) -> dict:
    record = json.loads((run/"manifest.json").read_text(encoding="utf-8"))
    for name, digest in record["tables"].items():
        if sha(run/name) != digest:
            raise RuntimeError(f"Analysis table hash mismatch: {name}")
    for name, entry in record["inputs"].items():
        if sha(ROOT/entry["path"]) != entry["sha256"]:
            raise RuntimeError(f"Analysis input changed: {name}")
    if record["qa"]["fail"]:
        raise RuntimeError("Analysis QA is not PASS")
    return record


def style():
    mpl.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.6,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": .55})


def draw_profile_axes(fig, profiles, variables, box):
    left, bottom, width, height = box
    gap = .035 if len(variables)>3 else .065
    panel_width = (width-gap*(len(variables)-1))/len(variables)
    axes=[]
    for j,(var,(title,unit,scale)) in enumerate(variables.items()):
        ax=fig.add_axes([left+j*(panel_width+gap),bottom,panel_width,height]); axes.append(ax)
        for i,city in enumerate(CITIES):
            ax.axhline(5-i, color="#E8E8E8",lw=.6,zorder=0)
            for k,group in enumerate(GROUPS):
                row=profiles[(profiles.ladnm==city)&(profiles.group==group)&(profiles.variable==var)].iloc[0]
                y=5-i+.20*(1-k); lo,hi,mean=np.array([row.ci_low,row.ci_high,row["mean"]])*scale
                ax.plot([lo,hi],[y,y],color=COLOURS[group],lw=.8,alpha=.85,zorder=2)
                ax.scatter([mean],[y],s=14 if group=="hidden" else 11,marker=MARKERS[group],color=COLOURS[group],edgecolor="white",linewidth=.3,zorder=3)
        ax.set_ylim(-.6,5.6)
        ax.set_yticks(np.arange(6),[SHORT[x] for x in CITIES[::-1]] if j==0 else [])
        ax.tick_params(axis="y",length=0,pad=5)
        ax.set_title(title,pad=7,fontweight="bold")
        ax.set_xlabel(unit,labelpad=4)
        for side in ["top","right","left"]: ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#888888")
        subset=profiles[profiles.variable==var]
        low=min(0,float(subset.ci_low.min()*scale)); high=float(subset.ci_high.max()*scale)
        ax.set_xlim(low,high*1.07)
        ticks = mpl.ticker.MaxNLocator(3,min_n_ticks=3).tick_values(low,high*1.07)
        ax.set_xticks(ticks[(ticks>=low)&(ticks<=high*1.07)])
        if low < 0: ax.axvline(0,color="#AAAAAA",lw=.55,zorder=0)
        ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    return axes


def render(run: Path, candidate: Path) -> list[Path]:
    style(); candidate.mkdir(parents=True,exist_ok=True)
    profiles=pd.read_csv(run/"city_group_profiles.csv")
    block=pd.read_csv(run/"block_contributions.csv").sort_values("share",ascending=False)
    fig=plt.figure(figsize=(7.2,7.35),facecolor="white")
    ax=fig.add_axes([.16,.827,.77,.127])
    names={"income_tail":"Income", "housing_need_fabric":"Housing", "fuel_price_transmission":"Fuel exposure", "tenure_limited_control_proxy":"Tenure"}
    colors={"income_tail":"#E69F00", "housing_need_fabric":"#009E73", "fuel_price_transmission":"#0072B2", "tenure_limited_control_proxy":"#CC79A7"}
    ax.barh(np.arange(4),block.share.to_numpy()*100,color=block.term.map(colors),height=.57)
    ax.set_yticks(np.arange(4),block.term.map(names)); ax.invert_yaxis(); ax.set_xlim(0,70)
    ax.set_xticks([0,20,40,60],["0%","20%","40%","60%"])
    ax.set_xlabel("Share of added predictive information",labelpad=2)
    for i,row in enumerate(block.itertuples()): ax.text(100*row.share+.8,i,f"{100*row.share:.1f}%",va="center",fontsize=7)
    for side in ["top","right","left"]:ax.spines[side].set_visible(False)
    ax.tick_params(axis="y",length=0)
    fig.text(.025,.98,"a",fontsize=10,fontweight="bold",va="top")
    fig.text(.16,.98,"Factors associated with the visibility gap",fontsize=8,fontweight="bold",va="top")
    fig.text(.025,.748,"b",fontsize=10,fontweight="bold",va="top")
    fig.text(.16,.748,"Income and housing within each city",fontsize=8,fontweight="bold",va="top")
    handles=[Line2D([],[],marker=MARKERS[g],ls="",color=COLOURS[g],markersize=4,label=f"{LABELS[g]} ({n})") for g,n in zip(GROUPS,[182,259,1131])]
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.987,.775),ncol=3,frameon=False,handletextpad=.3,columnspacing=1.2)
    axes_b=draw_profile_axes(fig,profiles,FEATURES,[.16,.432,.815,.249])
    fig.text(.025,.342,"c",fontsize=10,fontweight="bold",va="top")
    fig.text(.16,.342,"Fuel costs and regional prices",fontsize=8,fontweight="bold",va="top")
    axes_c=draw_profile_axes(fig,profiles,PLOT_COSTS,[.16,.073,.815,.215])
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    # Ensure every annotation lies inside the figure. Adjacent panels have
    # separately labelled axes and identical city order; no statistic is clipped.
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text() and text.get_transform()!=mpl.transforms.IdentityTransform():
            bb=text.get_window_extent(renderer)
            if bb.x0 < -2 or bb.x1 > fig.bbox.x1+2 or bb.y0 < -2 or bb.y1 > fig.bbox.y1+2:
                raise RuntimeError(f"Out-of-bounds figure text: {text.get_text()}")
    files=[]
    for suffix in ["png","pdf","svg","tiff"]:
        target=candidate/f"fig_05_associative_structure.{suffix}"
        kwargs={"dpi":600 if suffix=="tiff" else 300}
        if suffix=="tiff":kwargs["pil_kwargs"]={"compression":"tiff_lzw"}
        fig.savefig(target,**kwargs);files.append(target)
    plt.close(fig)
    svg=(candidate/"fig_05_associative_structure.svg").read_text(encoding="utf-8")
    if "P90" in svg or "P10" in svg or "Standardised" in svg:
        raise RuntimeError("Technical parameter labels entered Figure 5")
    return files


def latex_table(run: Path, candidate: Path) -> Path:
    profiles=pd.read_csv(run/"city_group_profiles.csv")
    lines=[r"\begin{table}[p]",r"\centering",r"\caption{City-specific income and housing profiles of the fixed exposure groups.}",r"\label{tab:supp-city-mechanisms}",r"\small\setlength{\tabcolsep}{4pt}",r"\begin{tabular}{llrrrrrr}",r"\toprule",r"Area & Group & Areas & Mean income & Lower income & Size & E--G & Private rent\\",r" & & $n$ & \pounds1,000/yr & \pounds1,000/yr & m$^2$ & \% & \%\\",r"\midrule"]
    for city in CITIES:
        for group in GROUPS:
            s=profiles[(profiles.ladnm==city)&(profiles.group==group)].set_index("variable")
            vals=[f"{s.loc[var,'mean']*scale:.1f}" for var,(_,_,scale) in FEATURES.items()]
            lines.append(" & ".join([SHORT[city] if group=="hidden" else "",LABELS[group],str(int(s.iloc[0].n_lsoa)),*vals])+r"\\")
        if city!=CITIES[-1]:lines.append(r"\addlinespace")
    lines += [r"\bottomrule",r"\end{tabular}",r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} Each entry is an unweighted mean of LSOA summaries. Hidden areas have high prospective exposure outside the highest local official fuel-poverty quarter; Visible areas are high on both diagnostics; Comparison areas lie below both local upper-quarter cut-offs. Mean and lower income refer to the fitted after-housing-cost mean and tenth percentile; size is the mean area of core properties. E--G denotes EPC bands E--G; private rent uses the EPC tenure proxy. Group membership is fixed. Confidence intervals, contrasts, fuel-cost accounting and sensitivities are provided in the associated Source Data.\end{minipage}",r"\end{table}"]
    p=candidate/"city_mechanism_profiles.tex";p.write_text("\n".join(lines)+"\n",encoding="utf-8");return p


def supplementary_tables(run: Path, candidate: Path) -> list[Path]:
    profiles=pd.read_csv(run/"city_group_profiles.csv")
    lines=[r"\begin{table}[p]",r"\centering",r"\caption{Fuel-cost increments and the contribution of regional prices.}",r"\label{tab:supp-city-price-transmission}",r"\small\setlength{\tabcolsep}{7pt}",r"\begin{tabular}{llrrrr}",r"\toprule",r"Area & Group & Gas & Electricity & Standing & Regional effect\\",r" & & \multicolumn{4}{c}{\pounds/year}\\",r"\midrule"]
    for city in CITIES:
        for group in GROUPS:
            part=profiles[(profiles.ladnm==city)&(profiles.group==group)].set_index("variable")
            values=[f"{part.loc[v,'mean']:.1f}" for v in ["common_gas","common_electricity","common_standing","regional_difference"]]
            lines.append(" & ".join([SHORT[city] if group=="hidden" else "",LABELS[group],*values])+r"\\")
        if city!=CITIES[-1]:lines.append(r"\addlinespace")
    lines += [r"\bottomrule",r"\end{tabular}",r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} Equal-weight S1--S3 increments relative to S0, first averaged across core properties within each LSOA and then equally across LSOAs in each city/group. Gas, electricity and standing charges use the common-reference Direct Debit prices. Regional effect is the paired actual-region minus common-reference total increment. The values are structural-cost-index increments without an income denominator. Fixed class definitions and counts are given in Table~\ref{tab:supp-city-mechanisms}. Component and group intervals, including the zero-cost-floor reconciliation term, are retained in Source Data.\end{minipage}",r"\end{table}"]
    price=candidate/"city_price_transmission.tex";price.write_text("\n".join(lines)+"\n",encoding="utf-8")
    conditional=pd.read_csv(run/"risk_conditioned_hidden_visible.csv")
    names={**{v: t[0] for v,t in FEATURES.items()},"efficiency_gate":"EPC D--G share","flats":"Flat share"}
    lines=[r"\begin{table}[p]",r"\centering",r"\caption{Hidden--visible differences conditional on prospective exposure within cities.}",r"\label{tab:supp-city-risk-conditioned}",r"\small\setlength{\tabcolsep}{5pt}",r"\begin{tabular}{llrr}",r"\toprule",r"Measure & Sample & Difference & 95\% interval\\",r"\midrule"]
    for var,name in names.items():
        scale=.001 if "income" in var else (100. if var in ["low_efficiency","private_renting","efficiency_gate","flats"] else 1.)
        unit=r" (\pounds1,000)" if "income" in var else (r" (pp)" if scale==100 else r" (m$^2$)")
        for k,(spec,label) in enumerate([("all_assessable","All assessable"),("high_support","High support"),("without_westminster","Without Westminster")]):
            row=conditional[(conditional.variable==var)&(conditional.sensitivity==spec)].iloc[0]
            lines.append(" & ".join([name+unit if k==0 else "",label,f"{row.difference*scale:.2f}",f"[{row.ci_low*scale:.2f}, {row.ci_high*scale:.2f}]"])+r"\\")
        if var!=list(names)[-1]:lines.append(r"\addlinespace")
    lines += [r"\bottomrule",r"\end{tabular}",r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} For each measure, the coefficient on hidden-group membership comes from a separate pooled linear model containing local-authority fixed effects and city-specific slopes in log prospective exposure. Positive values denote higher values in hidden areas. Intervals use MSOA-clustered standard errors and a cluster-based $t$ reference. The samples contain 441 LSOAs in 167 MSOAs, 408 in 160 and 415 in 156, respectively. These are conditional descriptive contrasts, with equal LSOA observation weights. pp, percentage points. The income-boundary exclusion leaves no visible Westminster area; after requiring both groups within each retained city its pooled fit is identical to the without-Westminster fit.\end{minipage}",r"\end{table}"]
    cond=candidate/"city_risk_conditioned.tex";cond.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return [price,cond]


def publish(run: Path, writing: Path, *, promote: bool=True, verify_non_target: bool=True) -> list[Path]:
    record=load_verified(run)
    candidate=run/"publication_candidate"
    exports=render(run,candidate)
    table=latex_table(run,candidate)
    extra_tables=supplementary_tables(run,candidate)
    if not promote:return exports
    output=writing/"paper1/figures"; source=output/"source_data"; si=writing/"paper1/supplementary/source_data"
    old_manifest=output/"wp6_figure_manifest.json"
    manifest=json.loads(old_manifest.read_text(encoding="utf-8")) if old_manifest.exists() else None
    # Existing non-target figure assets are verified and preserved.
    if manifest and verify_non_target:
        for name,item in manifest["outputs"].items():
            if not name.startswith("fig_05_associative_structure") and sha(output/name)!=item["sha256"]:
                raise RuntimeError(f"Non-target figure changed before publication: {name}")
    for path in exports:shutil.copy2(path,output/path.name)
    copies={"fig_05a_block_contributions.csv":"block_contributions.csv", "fig_05b_city_housing_income.csv":"city_group_profiles.csv", "fig_05c_common_price_costs.csv":"city_group_profiles.csv"}
    for dest,origin in copies.items():
        t=pd.read_csv(run/origin)
        if dest.startswith("fig_05b"):t=t[t.variable.isin(FEATURES)]
        if dest.startswith("fig_05c"):t=t[t.variable.isin(PLOT_COSTS)]
        t.to_csv(source/dest,index=False,float_format="%.15g")
    for name in ["city_group_profiles.csv","city_group_contrasts.csv","city_profile_sensitivities.csv","risk_conditioned_hidden_visible.csv","high_exposure_overlap.csv","lsoa_price_accounting.csv","lsoa_city_mechanisms.csv"]:
        shutil.copy2(run/name,si/("figure5_"+name))
    for item in [table,*extra_tables]:
        shutil.copy2(item,writing/"paper1/supplementary/sections/tables"/item.name)
    shutil.copy2(run/"qa.csv",output/"figure5_city_mechanism_qa.csv")
    publication={"analysis":record,"analysis_manifest_sha256":sha(run/"manifest.json"),"generator":"scripts/generate_paper1_city_mechanisms.py","generator_sha256":sha(Path(__file__)),
                 "exports":{p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in exports},
                 "source_data":{name:sha(source/name) for name in copies},
                 "supplementary_source_data":{p.name:sha(p) for p in sorted(si.glob("figure5_*.csv"))},
                 "latex_tables":{p.name:sha(p) for p in [table,*extra_tables]},"labels":"Plain-language labels; quantiles are defined in the caption and Methods"}
    pub_path=output/"figure5_city_mechanism_manifest.json"
    pub_path.write_text(json.dumps(publication,indent=2),encoding="utf-8")
    if manifest:
        for p in exports:manifest["outputs"][p.name]={"sha256":sha(output/p.name),"bytes":(output/p.name).stat().st_size}
        for name in ["fig_05b_equal_lad_class_profiles.csv","fig_05c_lad_class_profiles.csv"]:manifest["source_data"].pop(name,None)
        for name in copies:manifest["source_data"][name]={"sha256":sha(source/name),"bytes":(source/name).stat().st_size}
        manifest["city_mechanism_extension"]={"manifest":"figure5_city_mechanism_manifest.json","sha256":sha(pub_path),"qa":record["qa"]}
        old_manifest.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Figure 5 and city-mechanism Source Data published",flush=True)
    return [output/p.name for p in exports]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writing-root",type=Path,default=WRITING)
    parser.add_argument("--run-dir",type=Path,default=RUN)
    parser.add_argument("--analysis-only",action="store_true")
    parser.add_argument("--render-only",action="store_true")
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    if not args.render_only:analyse(args.run_dir)
    if not args.analysis_only:publish(args.run_dir,args.writing_root,promote=not args.preview)


if __name__=="__main__":main()
