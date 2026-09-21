"""Reproduce Paper 1 from public aggregates, without any sibling repository."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/upstream/scripts"))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def local(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Input escapes the bundle: {relative}")
    return path

def group(registry, name):
    import pandas as pd
    return {key: pd.read_csv(local(value)) for key, value in registry[name].items()}

def verify(registry):
    """Audit checksums, public schemas and independently evaluated identities."""
    import ast
    import numpy as np
    import pandas as pd
    checks = []
    def check(name, ok, detail=""):
        checks.append(dict(check=name, status="PASS" if bool(ok) else "FAIL", detail=str(detail)))
        if not ok:
            raise AssertionError(f"{name}: {detail}")
    manifest = json.loads((ROOT/"metadata/checksums.json").read_text(encoding="utf-8-sig"))
    bad = [p for p, h in manifest.items() if not local(p).is_file() or digest(local(p)) != h]
    check("file checksums", not bad, f"{len(manifest)} files; mismatches={bad}")
    check("portable input registry", all(local(p).is_file() for g in registry.values() for p in g.values()))
    unsafe = []
    forbidden = {"property_id", "property_key", "uprn", "lmk_key", "postcode", "address", "address1", "address2", "address3", "certificate_number", "certificate_key", "latitude", "longitude"}
    for p in (ROOT/"data").rglob("*.csv"):
        found = set(pd.read_csv(p, nrows=0).columns.str.lower()) & forbidden
        if found:
            unsafe.append((p.relative_to(ROOT).as_posix(), sorted(found)))
    check("no direct property identifiers in public data", not unsafe, unsafe)
    sources = list((ROOT/"code").rglob("*.py")) + [Path(__file__)]
    for p in sources:
        ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))
    check("Python source syntax", True, len(sources))
    check("ordinary Git file sizes", all(local(p).stat().st_size < 50*1024**2 for p in manifest))
    s = group(registry, "price_space")
    summary = s["scenario_summary"].query("scope_dimension == 'all_core'").set_index("scenario_id")
    check("fifteen deterministic states", len(summary)==15)
    count_column = next(c for c in ("property_count","n_properties","core_property_count") if c in summary)
    check("fixed core denominator", summary[count_column].eq(962869).all())
    for state, expected in [("S0",18.1),("S3",93.3),("S6c",70.5),("gas_3x",73.4),("electricity_3x",36.9),("standing_100",29.2),("current_gas_150",82.3),("current_electricity_150",76.9),("current_common_150",87.5)]:
        observed = 100*float(summary.loc[state,"share_property_p90_ge_10"])
        check(f"{state} high-burden percentage", abs(observed-expected)<0.051, observed)
    lsoa = s["scenario_lsoa"]
    check("complete scenario-by-LSOA panel", len(lsoa)==15*1781 and not lsoa.duplicated(["scenario_id","lsoa21cd"]).any())
    robust = s["composition_robustness"].set_index("scenario_id")
    check("electricity-x3 Jaccard", abs(robust.loc["electricity_3x","hidden_jaccard_vs_reference_fpar"]-0.506)<0.00051)
    check("electricity-x3 rank correlation", abs(robust.loc["electricity_3x","lsoa_spearman_vs_reference_fpar"]-0.764)<0.00051)
    m = group(registry,"membership")
    counts=m["membership_transition_counts"]
    totals=counts[counts.ladcd.eq("ALL")].set_index("scenario_id")
    check("retained plus exiting equals reference", (totals.retained+totals.exiting).eq(182).all())
    check("retained plus entering equals state hidden", (totals.retained+totals.entering).eq(totals.state_hidden).all())
    for state, expected in [("electricity_3x",(217,134,83,48)),("gas_3x",(181,171,10,11))]:
        got=tuple(int(totals.loc[state,c]) for c in ["state_hidden","retained","entering","exiting"])
        check(state+" transitions",got==expected,got)
    check("entrants originate in comparison group",counts.entering.eq(counts.entering_from_below_both).all())
    check("exits leave high quarter",counts.exiting_to_high_visible.eq(0).all())
    check("membership reconciles scenario classification",totals.state_hidden.eq(robust.loc[totals.index,"hidden_count"]).all())
    profiles=m["transition_group_profiles"]
    enter=profiles.query("scenario_id == 'electricity_3x' and group == 'entering'").set_index("variable")
    for variable,expected in [("electric_heating",55.1),("flats",71.4),("built_after_1990",45.5)]:
        got=100*enter.loc[variable,"mean"]
        check("entering "+variable,abs(got-expected)<0.051,got)
    check("bootstrap draw count",profiles.successful_draws.eq(1000).all())
    d=group(registry,"dynamic")
    check("first-crossing partition",int(d["first"].query("group_dimension == 'all_core'").property_count.sum())==962869)
    check("baseline quintile partition",int(d["quintile_definitions"].property_count.sum())==962869)
    frontier=group(registry,"coverage")["frontier_lad"]
    target=next(c for c in ["coverage_target","target_coverage","target_coverage_share","coverage_target_share","target_share","target_fraction"] if c in frontier)
    count=next(c for c in ["selected_lsoa_count","lsoa_count","minimum_lsoa_count","n_lsoa_selected","prefix_lsoa_count","selected_count"] if c in frontier)
    for state,expected in [("S0",446),("S3",816),("S4",714)]:
        f=frontier[frontier.scenario_id.eq(state)&np.isclose(frontier[target],0.5)]
        got=int(f[count].sum())
        check(state+" within-LAD 50% risk coverage",got==expected,got)
    bench=group(registry,"parametric")["benchmark"]
    cols=[c for c in bench if c.startswith("difference_vs_accepted_dynamic_")]
    check("proportional identity",bool(cols) and bench[cols].abs().max().max()<5e-11)
    diag=group(registry,"diagnostic")["core"]
    check("LSOA universe",len(diag)==1781 and diag.lsoa21cd.is_unique)
    check("reference hidden count",diag.hidden_fuel_price_exposure_broad.eq(True).sum()==182)
    import geopandas as gpd
    geo=gpd.read_file(local(registry["geography"]["study_lsoa"]),layer="study_lsoa")
    check("complete valid map geometry",len(geo)==1781 and set(geo.LSOA21CD)==set(diag.lsoa21cd) and geo.geometry.is_valid.all())
    from income_benchmark import verify_income_benchmark
    verify_income_benchmark(registry, local, check)
    return checks

def materialize(registry,name,destination,analytical=False):
    folder=destination/"analytical" if analytical else destination
    folder.mkdir(parents=True,exist_ok=True)
    for key,relative in registry[name].items():
        shutil.copyfile(local(relative),folder/f"{key}.csv")
    return destination

def reproduce(registry,out,figures=True,recompute=False):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import generate_paper1_wp6_figures as wp
    import generate_paper1_wp6_supplementary as si
    import generate_paper1_dynamic_response_figures as dy
    import generate_paper1_parametric_price_response_figures as pa
    import generate_paper1_price_space_revision as ps
    import generate_paper1_hidden_membership_transition as hm
    import generate_paper1_city_mechanisms as city
    import generate_paper1_residual_income_fuel_poverty_comparison as residual
    import generate_paper1_risk_coverage_tables as coverage

    figure_dir=out/"paper1/figures"
    main_source=figure_dir/"source_data"
    si_source=out/"paper1/supplementary/source_data"
    tables=out/"paper1/supplementary/sections/tables"
    for p in [figure_dir,main_source,si_source,tables,out/"paper1/sections/tables",out/"reference_tables"]:
        p.mkdir(parents=True,exist_ok=True)
    for p in (ROOT/"reference/tables").glob("*.tex"):
        shutil.copyfile(p,out/"reference_tables"/p.name)
    param=group(registry,"parametric")
    dynamic=group(registry,"dynamic")
    dynamic.update(dy.prepare_price_context(dynamic))
    diagnostic=group(registry,"diagnostic")
    diagnostic.update(wp.derive_hidden_dynamics(diagnostic))
    geo={"geometry":local(registry["geography"]["study_lsoa"]),"england_outline":local(registry["geography"]["england_outline"])}
    wp.GEOMETRY_LAYER="study_lsoa"
    memrun=materialize(registry,"membership",out/"work/membership",True)
    cityrun=materialize(registry,"city",out/"work/city")
    hm.WRITING=out
    hm.TABLES=tables
    r=group(registry,"residual")
    r_lsoa=r["lsoa_residual_income_fuel_poverty_comparison"]
    r_models=r["association_model_summary"]
    if figures:
        print("Rendering main Figures 1-6 and Supplementary Figures S1-S11...",flush=True)
        matplotlib.rcdefaults()
        pa.configure_style()
        pa.make_main_figure(param,figure_dir,main_source)
        pa.make_si_figure(param,figure_dir,si_source)
        matplotlib.rcdefaults()
        dy.configure_style()
        dy.make_main_figure(dynamic,figure_dir,main_source)
        dy.make_supplementary_figure(dynamic,figure_dir,si_source)
        dy.make_price_context_figure(dynamic,figure_dir,si_source)
        matplotlib.rcdefaults()
        wp.configure_style()
        wp.make_figure_2(diagnostic,figure_dir,main_source)  # current Figure S4
        wp.make_figure_3(diagnostic,figure_dir,main_source)
        wp.make_figure_4_spatial(diagnostic,geo,figure_dir,main_source)
        wp.make_figure_4_spatial(diagnostic,geo,figure_dir,si_source,continuous=True)
        matplotlib.rcdefaults()
        wp.configure_style()  # S7 retains its original WP6 publication typography.
        wp.make_figure_s7_visibility_entry(diagnostic,geo,figure_dir,si_source)
        matplotlib.rcdefaults()
        hm.render(memrun,figure_dir)
        matplotlib.rcdefaults()
        wp.configure_style()  # Original city figure is published by the WP6 wrapper.
        city.render(cityrun,figure_dir)
        matplotlib.rcdefaults()
        residual.configure_style()
        residual.make_figure(r_lsoa,r_models,figure_dir)
        ps.F=figure_dir
        matplotlib.rcdefaults()
        pa.configure_style()
        space=group(registry,"price_space")
        ps.supplementary(space["scenario_summary"],space["composition_robustness"],space["fixed_reference_group_response"])
        plt.close("all")
    print("Regenerating numerical tables...",flush=True)
    from publication_tables import write_price_space_tables
    price_data=group(registry,"price_space")
    write_price_space_tables(price_data["scenario_summary"],price_data["composition_robustness"],out,tables)
    pa.write_tables(param,tables)
    dy.write_latex_tables(dynamic,tables)
    wp.write_hidden_visibility_table(diagnostic,tables,si_source)
    hm.latex_tables(memrun)
    hm.tex_values(memrun)
    city.latex_table(cityrun,tables)
    city.supplementary_tables(cityrun,tables)
    residual.write_latex_table(r_models,tables)
    cov=group(registry,"coverage")
    coverage.write_si_frontier(cov["frontier_equal_lad_summary"],tables/"risk_coverage_frontier_full.tex")
    coverage.write_si_lad(cov["frontier_lad"],tables/"risk_coverage_frontier_lad.tex")
    coverage.write_si_groups(cov["frontier_group_composition_landmarks"],tables/"risk_coverage_frontier_groups.tex")
    s=group(registry,"supplementary")
    derived={"lad_risk":si.build_lad_risk(s["lsoa_risk"]),"lad_oil":si.build_lad_oil(s["lsoa_oil"]),
             "pooled_scenario":si.build_pooled_scenario(s["scenario"]),
             "hidden_summary":si.build_hidden_summary(s["hidden_lad"],s["hidden_lsoa"]),
             "blocks":si.build_blocks(s["association"]),"sensitivity":si.build_sensitivity(s["sensitivity"]),
             "lsoa_source":si.build_lsoa_source(s["lsoa_risk"],s["hidden_lsoa"]),"qa_ledger":s["qa_ledger"]}
    derived["complete_profiles"],derived["selected_profiles"]=si.build_profiles(s["association"])
    si.write_tables(tables,s,derived)
    si.write_source_data(si_source,s,derived)
    if figures:
        matplotlib.rcdefaults()
        si.configure_style()
        si.figure_s1(s["risk_eligibility"],s["hidden_lad"],s["method_versions"],figure_dir)
        si.figure_s2(s["scenario"],figure_dir)
        si.figure_s3(derived["sensitivity"],figure_dir)
    # Execute the original Table 1 computations on a disposable public input view.
    import generate_paper1_area_context_tables as area
    view=out/"work/area"
    aliases={
        "six_area_dynamic_stress_response_v2":{"scenario_response_by_group":registry["dynamic"]["scenario"]},
        "six_area_hidden_fuel_price_exposure_v2":{
            "lsoa_housing_composition":registry["area"]["housing_composition"],
            "lsoa_mechanism_profile":registry["diagnostic"]["mechanism"],
            "lsoa_hidden_exposure_core":registry["diagnostic"]["core"],
            "lad_hidden_exposure_summary":registry["diagnostic"]["lad"]},
        "six_area_risk_coverage_frontier_v2":{"frontier_lad":registry["coverage"]["frontier_lad"]}}
    ledger=json.loads((ROOT/"metadata/canonical_runs.json").read_text(encoding="utf-8-sig"))
    ledger_keys=dict(zip(aliases,["dynamic","hidden","coverage"]))
    for layer,items in aliases.items():
        for name,relative in items.items():
            p=view/"outputs"/layer/"analytical"/f"{name}.csv"
            p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(local(relative),p)
    def resolve_public(root,label):
        record=ledger[ledger_keys[root.name]]
        return ({"run_id":record["path"].split("/")[-1].removeprefix("run_"),
                 "run_manifest_sha256":record["manifest_sha256"],"source":"verified public aggregate bundle"},root)
    area.resolve_run=resolve_public
    shutil.copyfile(ROOT/"data/source_data/supplementary/canonical_lsoa_diagnostics.csv",si_source/"canonical_lsoa_diagnostics.csv")
    log=io.StringIO()
    with contextlib.redirect_stdout(log):
        area.build(view,out)
    (out/"table1_reproduction.txt").write_text(log.getvalue(),encoding="utf-8")
    print("Table 1: 13 original QA checks passed.",flush=True)

    from income_benchmark import reproduce_income_benchmark
    income_report = reproduce_income_benchmark(registry, ROOT, out)
    from publication_tables import synchronize_table_notes
    table_report = synchronize_table_notes(ROOT / "reference/tables", out)
    print(f"Manuscript table agreement: {len(table_report)} PASS / 0 FAIL", flush=True)

    audit=[]
    if recompute:
        print("Recomputing membership, bootstrap profiles and residual-income associations...",flush=True)
        import build_paper1_hidden_membership_transition as model
        price_view=out/"work/recompute_price"
        hidden_view=out/"work/recompute_hidden"
        for folder,items in [(price_view,{"scenario_lsoa":registry["price_space"]["scenario_lsoa"]}),
                             (hidden_view,{"lsoa_hidden_exposure_core":registry["diagnostic"]["core"],
                                           "lsoa_mechanism_profile":registry["diagnostic"]["mechanism"],
                                           "lsoa_housing_composition":registry["area"]["housing_composition"]})]:
            for name,rel in items.items():
                p=folder/"analytical"/f"{name}.csv"
                p.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(local(rel),p)
        model.CITY=cityrun
        frame,scenarios=model.load_frame(price_view,hidden_view,audit)
        result=model.transition_counts(frame,scenarios)
        expected=group(registry,"membership")["membership_transition_counts"]
        pd.testing.assert_frame_equal(result,expected,check_dtype=False,rtol=1e-11,atol=1e-10)
        audit.append(dict(check_id="all fifteen membership states recomputed",status="PASS",observed=len(result)))
        profiles=[]
        for state in model.PROFILE_STATES:
            labels=model.classify(frame,scenarios,state)
            f=frame.copy()
            f["mean_p90_state"]=f.lsoa21cd.map(scenarios[scenarios.scenario_id.eq(state)&scenarios.assessable.eq(True)].set_index("lsoa21cd").mean_p90)
            p,c=model.bootstrap_profiles(f,labels,state,[v for v in model.VARIABLES if v != "mean_p90_state"] + ["mean_p90_state"])
            profiles.append(p)
        profiles=pd.concat(profiles,ignore_index=True)
        pd.testing.assert_frame_equal(profiles,group(registry,"membership")["transition_group_profiles"],check_dtype=False,rtol=1e-10,atol=1e-8)
        audit.append(dict(check_id="all membership bootstrap profiles recomputed",status="PASS",observed=len(profiles)))
        models=residual.fit_association_models(r_lsoa)
        expected_models=r_models.copy()
        for column in models.select_dtypes(include="object").columns:
            models[column]=models[column].fillna("")
            expected_models[column]=expected_models[column].fillna("")
        pd.testing.assert_frame_equal(models,expected_models,check_dtype=False,rtol=1e-8,atol=1e-9)
        audit.append(dict(check_id="all residual-income association models refitted",status="PASS",observed=len(models)))
    if figures:
        index=json.loads((ROOT/"metadata/figure_index.json").read_text(encoding="utf-8-sig"))
        missing=[r["asset_stem"] for r in index if not (figure_dir/(r["asset_stem"]+".pdf")).is_file()]
        if missing:
            raise AssertionError(f"Missing figure exports: {missing}")
        print(f"{len(index)} figures reproduced.",flush=True)
    outputs={p.relative_to(out).as_posix():digest(p) for p in out.rglob("*") if p.is_file() and "work" not in p.relative_to(out).parts and p.name!="reproduction_report.json"}
    report=dict(scope="public aggregates to figures and numerical tables; property-level pipeline not rerun",
                figures_rendered=figures, income_benchmark=income_report,
                manuscript_tables=table_report, additional_recomputation=audit, outputs=outputs)
    (out/"reproduction_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--tables-only",action="store_true")
    parser.add_argument("--recompute",action="store_true",help="also rerun aggregate membership bootstraps and association fits")
    args=parser.parse_args()
    registry=json.loads((ROOT/"metadata/reproduction_inputs.json").read_text(encoding="utf-8-sig"))
    checks=verify(registry)
    out=ROOT/"outputs/reproduced"
    out.mkdir(parents=True,exist_ok=True)
    (out/"verification.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")
    print(f"Bundle verification: {len(checks)} PASS / 0 FAIL",flush=True)
    if not args.verify_only:
        reproduce(registry,out,figures=not args.tables_only,recompute=args.recompute)
        print("Outputs: "+str(out),flush=True)

if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()

