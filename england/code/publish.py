"""Publish only neighbourhood, authority and national aggregates from complete Slurm panels."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from maps import draw as draw_map
from profiles import profiles
from risk import STATES
from validate import validate

SIX = {"E06000023", "E08000003", "E08000012", "E08000025", "E08000029", "E09000033"}
PROFILE = ("S0", "S1", "S2", "S3", "gas_3x", "electricity_3x")


def local_tables(frame):
    lhs, fixed, spread = [], [], []
    for lad, p in frame.groupby("ladcd", sort=True):
        use = p.assessable
        considered = p.loc[use].copy()
        active = p[p.core_properties.gt(0)].copy()
        base = {"ladcd": lad, "ladnm": p.ladnm.iloc[0], "original_six": lad in SIX}
        row = {**base, "lsoas": len(p), "assessable": int(use.sum()),
               "coverage_properties": int(p.coverage_properties.sum()), "core_properties": int(p.core_properties.sum())}
        if len(considered):
            official = considered.official_fuel_poverty_rate
            threshold = official.quantile(.75)
            below = official.lt(threshold)
            high = considered.fpar90.ge(considered.fpar90.quantile(.75))
            hidden = high & below
            frame.loc[considered.index, "reference_high"] = high
            frame.loc[considered.index, "reference_hidden"] = hidden
            row.update({"high": int(high.sum()), "hidden": int(hidden.sum()),
                        "electric_share_iqr": considered.electricity_share_s0.quantile(.75) - considered.electricity_share_s0.quantile(.25)})
            for state in ("gas_3x", "electricity_3x"):
                value = considered["p90_" + state]
                stress = value.ge(value.quantile(.75)) & below
                entering = stress & ~hidden
                frame.loc[considered.index, state + "_hidden"] = stress
                frame.loc[considered.index, state + "_entering"] = entering
                row[state + "_hidden"] = int(stress.sum())
                row[state + "_entering"] = int(entering.sum())
                row[state + "_entering_share"] = entering.sum() / stress.sum() if stress.any() else np.nan
            k = int(math.ceil(len(considered) / 4))
            # Same number of neighbourhoods in every comparison, including ties.
            for state in PROFILE:
                mass = considered["mass_" + state]
                for policy, score in {"official_rate": official, "crisis_reference_fpar": considered.fpar90,
                                      "state_informed_mass_upper_bound": mass}.items():
                    shortlist = considered.assign(score=score).sort_values(["score", "lsoa21cd"],
                                                                         ascending=[False, True]).index[:k]
                    selected_mass = float(mass.loc[shortlist].sum())
                    fixed.append({**base, "state": state, "list": policy, "eligible": len(considered), "places": k,
                                  "selected_mass": selected_mass, "total_mass": float(mass.sum()),
                                  "covered_fraction": selected_mass / mass.sum() if mass.sum() > 0 else np.nan})
        paired = active[["p90_S0", "p90_S3"]].dropna()
        row["baseline_crisis_rank_correlation"] = (spearmanr(paired.p90_S0, paired.p90_S3).statistic
            if len(paired) >= 3 and paired.nunique().gt(1).all() else np.nan)
        for state in PROFILE:
            mass = active["mass_" + state]
            total = mass.sum()
            if not (len(active) and total > 0):
                continue
            rank = active.assign(intensity=mass / active.core_properties).sort_values(
                ["intensity", "lsoa21cd"], ascending=[False, True])
            cum = rank["mass_" + state].cumsum().to_numpy()
            spread.append({**base, "state": state, "with_core": len(active),
                           "neighbourhoods_for_half_local_mass": int(np.searchsorted(cum, .5 * total) + 1),
                           "total_mass": float(total)})
        lhs.append(row)
    return pd.DataFrame(lhs), pd.DataFrame(fixed), pd.DataFrame(spread)


def subset_summary(data, name):
    high = int(data.reference_high.fillna(False).sum())
    hidden = int(data.reference_hidden.fillna(False).sum())
    result = {"scope": name, "authorities": data.ladcd.nunique(), "official_lsoas": len(data),
              "coverage_properties": int(data.coverage_properties.sum()),
              "core_properties": int(data.core_properties.sum()), "coverage_floor_pass": int(data.coverage_floor_pass.sum()),
              "assessable": int(data.assessable.sum()),
              "reference_high": high, "reference_hidden": hidden, "hidden_fraction_of_high": hidden/high if high else np.nan}
    result["cost_eligible_properties"] = int(data.cost_eligible_properties.sum())
    result["cost_eligible_with_original_labels"] = int(data.cost_eligible_original_labels.sum())
    for category in ("mains_gas", "electricity", "heating_oil", "heat_network_or_community", "missing_tariff_region"):
        result["coverage_" + category] = int(data["coverage_" + category].sum())
    denom = result["core_properties"]
    for state in STATES:
        result["lower_income_high_burden_share_" + state] = data["above10_" + state].sum() / denom if denom else np.nan
        result["modelled_exceedance_share_" + state] = data["mass_" + state].sum() / denom if denom else np.nan
    for state in ("gas_3x", "electricity_3x"):
        entrants = int(data[state + "_entering"].fillna(False).sum())
        stress_hidden = int(data[state + "_hidden"].fillna(False).sum())
        result.update({state + "_hidden": stress_hidden, state + "_entering": entrants,
                       state + "_entrant_fraction_of_stress_hidden": entrants / stress_hidden if stress_hidden else np.nan})
    return result


def read_window(inter, layer, lads, ruc):
    frame = pd.concat([pd.read_parquet(inter / layer / lad / "lsoas.parquet") for lad in lads], ignore_index=True)
    frame = frame.merge(ruc[["lsoa21cd", "rural_urban", "ruc_detail"]], on="lsoa21cd", how="left", validate="one_to_one")
    if len(frame) != 33755 or len(set(lads)) != 296 or not set(lads) == set(frame.ladcd) or frame.rural_urban.isna().any():
        raise ValueError("Final outputs lack the full official England frame")
    for state in ("gas_3x", "electricity_3x"):
        for classification in ("hidden", "entering"):
            frame[state + "_" + classification] = pd.array([pd.NA] * len(frame), dtype="boolean")
    for classification in ("reference_hidden", "reference_high"):
        frame[classification] = pd.array([pd.NA] * len(frame), dtype="boolean")
    frame["electricity_share_s0"] = frame.electricity_burden_s0.div(frame.p90_S0.where(frame.p90_S0.gt(0)))
    frame["original_six"] = frame.ladcd.isin(SIX)
    frame["coverage_floor_pass"] = frame.assessable
    supported = frame[frame.coverage_floor_pass].groupby("ladcd")[["fpar90", "official_fuel_poverty_rate"]]
    iqr = supported.quantile(.75) - supported.quantile(.25)
    informative = iqr.index[iqr.gt(0).all(axis=1)]
    frame["assessable"] = frame.coverage_floor_pass & frame.ladcd.isin(informative)
    return frame


def support_sensitivity(frame):
    results = []
    for floor in (.30, .50, .70):
        report = frame.copy()
        supported = report.core_share_of_coverage.ge(floor) & report.fpar90.notna()
        sub = report.loc[supported]
        variables = ["fpar90", "official_fuel_poverty_rate"]
        g = sub.groupby("ladcd")[variables]
        usable = (g.quantile(.75) - g.quantile(.25)).gt(0).all(axis=1)
        report["coverage_floor_pass"] = supported
        report["assessable"] = supported & report.ladcd.isin(usable.index[usable])
        active = report.loc[report.assessable]
        grouping = active.groupby("ladcd")
        upper = grouping[["fpar90","official_fuel_poverty_rate","p90_gas_3x","p90_electricity_3x"]].transform("quantile", q=.75)
        below = active.official_fuel_poverty_rate.lt(upper.official_fuel_poverty_rate)
        high = active.fpar90.ge(upper.fpar90)
        labels = {"reference_high": high, "reference_hidden": high & below}
        for state in ["gas_3x", "electricity_3x"]:
            inside = below & active["p90_" + state].ge(upper["p90_" + state])
            labels[state + "_hidden"] = inside
            labels[state + "_entering"] = inside & ~(high & below)
        for name, flags in labels.items():
            report[name] = flags.reindex(report.index).astype("boolean")
            if floor == .50 and not report[name].equals(frame[name]):
                raise ValueError("Independent support-threshold reconstruction differs for " + name)
        for scope, group in [("England",report), ("original six",report[report.original_six]),
                             ("other authorities",report[~report.original_six]), ("Urban",report[report.rural_urban.eq("Urban")]),
                             ("Rural",report[report.rural_urban.eq("Rural")])]:
            results.append({"minimum_core_share": floor, **subset_summary(group, scope)})
    return pd.DataFrame(results)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def publish(root):
    inter = root / "intermediate"
    final = root / "results/england-20260630"
    if (final / "manifest.json").is_file():
        return
    out = Path(tempfile.mkdtemp(prefix=".england-", dir=final.parent))
    lads = (inter / "geography/lads.txt").read_text().splitlines()
    ruc = pd.read_csv(root / "raw/context/ons-rural-urban-lsoa21.csv").rename(
        columns={"LSOA21CD": "lsoa21cd", "Urban_rural_flag": "rural_urban", "RUC21NM": "ruc_detail"})
    frame = read_window(inter, "risk", lads, ruc)
    archive = read_window(inter, "risk-archive", lads, ruc)
    lad, fixed, spread = local_tables(frame)
    archive_lad, archive_fixed, _ = local_tables(archive)
    if not frame.loc[frame.assessable, "reference_hidden"].notna().all() or frame.loc[~frame.assessable, "reference_hidden"].notna().any():
        raise ValueError("Assessment labels disagree with the support floor")
    summaries = [subset_summary(frame, "England"), subset_summary(frame[frame.original_six], "original six"),
                 subset_summary(frame[~frame.original_six], "other authorities")]
    for value, g in frame.groupby("rural_urban"):
        summaries.append(subset_summary(g, value))
    for value, g in frame.groupby("fuel_poverty_region"):
        summaries.append(subset_summary(g, value))
    pd.DataFrame(summaries).to_csv(out / "population-summary.csv", index=False)
    comparisons = []
    for window, area_frame in [("2012-04-01", frame), ("2008 archive", archive)]:
        for name, group in [("England", area_frame), ("original six", area_frame[area_frame.original_six]),
                            ("other authorities", area_frame[~area_frame.original_six]),
                            ("Urban", area_frame[area_frame.rural_urban.eq("Urban")]), ("Rural", area_frame[area_frame.rural_urban.eq("Rural")])]:
            comparisons.append({"start_window": window, **subset_summary(group, name)})
    pd.DataFrame(comparisons).to_csv(out / "history-window-sensitivity.csv", index=False)
    lad.to_csv(out / "authorities.csv", index=False)
    support_sensitivity(frame).to_csv(out / "support-threshold-sensitivity.csv", index=False)
    housing_profiles, price_grid = profiles(root, frame)
    housing_profiles.to_csv(out / "fuel-specific-housing-profiles.csv", index=False)
    price_grid.to_csv(out / "price-space-summary.csv", index=False)
    boundary_receipt = draw_map(root, out)
    fixed.to_csv(out / "fixed-capacity-by-authority.csv", index=False)
    spread.to_csv(out / "half-risk-by-authority.csv", index=False)
    fixed_results, frontier_results, validation = [], [], []
    for name, flag in [("England", None), ("original six", True), ("other authorities", False)]:
        fr = fixed if flag is None else fixed[fixed.original_six.eq(flag)]
        sp = spread if flag is None else spread[spread.original_six.eq(flag)]
        tab = fr.groupby(["state", "list"], as_index=False)[["places", "selected_mass", "total_mass"]].sum()
        tab["scope"], tab["fraction"] = name, tab.selected_mass / tab.total_mass
        fixed_results.append(tab)
        frontier_results.append(sp.groupby("state", as_index=False)[["with_core", "neighbourhoods_for_half_local_mass"]].sum().assign(scope=name))
        g = lad if flag is None else lad[lad.original_six.eq(flag)]
        correlations = g.baseline_crisis_rank_correlation.dropna()
        g = g.dropna(subset=["electric_share_iqr", "electricity_3x_entering_share", "gas_3x_entering_share"])
        delta = g.electricity_3x_entering_share - g.gas_3x_entering_share
        valid = len(g) >= 3 and delta.nunique() > 1 and g.electric_share_iqr.nunique() > 1
        validation.append({"scope": name, "authorities_with_both_rates": len(g),
                           "baseline_crisis_rank_defined": len(correlations),
                           "baseline_crisis_rank_median": correlations.median(),
                           "baseline_crisis_rank_q25": correlations.quantile(.25),
                           "baseline_crisis_rank_q75": correlations.quantile(.75),
                           "electricity_more_entry": int(delta.gt(0).sum()), "equal_entry": int(delta.eq(0).sum()),
                           "gas_more_entry": int(delta.lt(0).sum()), "median_entry_fraction_difference": delta.median(),
                           "spearman_electric_share_iqr_vs_entry_fraction_difference": (
                               spearmanr(g.electric_share_iqr, delta).statistic if valid else np.nan)})
    pd.concat(fixed_results).to_csv(out / "fixed-capacity-summary.csv", index=False)
    pd.concat(frontier_results).to_csv(out / "half-risk-summary.csv", index=False)
    pd.DataFrame(validation).to_csv(out / "authority-validation.csv", index=False)
    bench = pd.read_csv(root / "raw/context/published-six-lsoa.csv")
    original = frame[frame.original_six].merge(bench, on=["lsoa21cd", "ladcd"], validate="one_to_one", suffixes=("", "_published"))
    if len(original) != len(bench) or len(bench) != 1781:
        raise ValueError("The original six-authority geography did not align")
    audits = []
    for ladcode, g in [("pooled six", original), *original.groupby("ladcd")]:
        common = g[g.assessable & g.high_future_risk.notna()]
        audits.append({"ladcd": ladcode, "lsoas": len(g), "published_coverage": int(g.coverage_property_count.sum()),
                       "rerun_coverage": int(g.coverage_properties.sum()), "published_core": int(g.core_risk_eligible_count.sum()),
                       "rerun_core": int(g.core_properties.sum()), "published_hidden": int(g.hidden_fuel_price_exposure_broad.sum()),
                       "rerun_hidden": int(g.reference_hidden.sum()), "both_assessable": len(common),
                       "hidden_label_agreement": float(common.reference_hidden.eq(common.hidden_fuel_price_exposure_broad).mean()),
                       "reference_burden_rank_correlation": spearmanr(common.fpar90, common.mean_property_FPaR_P90_core_eligible).statistic})
    pd.DataFrame(audits).to_csv(out / "six-area-reproduction.csv", index=False)
    core_cols = ["lsoa21cd", "ladcd", "ladnm", "rural_urban", "ruc_detail", "income_status", "income_p10", "official_fuel_poverty_rate",
                 "coverage_properties", "coverage_mains_gas", "coverage_electricity", "coverage_heating_oil",
                 "coverage_heat_network_or_community", "coverage_missing_tariff_region", "cost_eligible_properties",
                 "core_properties", "core_share_of_coverage", "coverage_floor_pass", "assessable",
                 "fpar90", "reference_high", "reference_hidden", "gas_3x_hidden", "electricity_3x_hidden", "gas_3x_entering",
                 "electricity_3x_entering", "electricity_share_s0", "electric_heating_share", "flat_share"] + [
                    prefix + state for prefix in ["p90_", "mass_", "above10_"] for state in STATES]
    archived = archive[["lsoa21cd", "core_properties", "fpar90", "reference_hidden", "electricity_3x_entering", "gas_3x_entering"]]
    export = frame[core_cols].merge(archived, on="lsoa21cd", suffixes=("", "_full_archive"), validate="one_to_one")
    export.to_parquet(out / "neighbourhood-aggregates.parquet", index=False, compression="zstd")
    receipts = {name: json.loads((inter / name / "inventory.json").read_text()) for name in ("geography", "calibrated")}
    receipts["certificate_years"] = [json.loads((inter / "certificates" / str(y) / "inventory.json").read_text()) for y in range(2008, 2027)]
    receipts["validation"] = validate(root, frame, fixed, lad, receipts["certificate_years"])
    receipts["archive_validation"] = validate(root, archive, archive_fixed, archive_lad, receipts["certificate_years"])
    counts = [json.loads((inter / "housing-windows" / c / "inventory.json").read_text()) for c in lads]
    receipts["cohort_accounting"] = {k: sum(c[k] for c in counts) for k in (
        "primary_selected", "primary_coverage_properties", "primary_cost_eligible",
        "archive_selected", "archive_coverage_properties", "archive_cost_eligible")}
    for key, analysis in [("primary", frame), ("archive", archive)]:
        if (receipts["cohort_accounting"][key + "_coverage_properties"] != analysis.coverage_properties.sum()
                or receipts["cohort_accounting"][key + "_cost_eligible"] != analysis.cost_eligible_properties.sum()):
            raise ValueError("Housing and risk-stage denominators differ in " + key)
    receipts["common_window_source_certificates"] = sum(c["common_window_certificate_histories"] for c in counts)
    receipts["common_window_source_certificates_original_six"] = sum(c["common_window_certificate_histories"] for c in counts if c["lad"] in SIX)
    receipts["source_sha256"] = (root / "raw/domestic-csv.zip.sha256").read_text().strip().split()[0]
    receipts["cohort_windows"] = {"primary_start": "2012-04-01", "sensitivity_source_files_start_year": 2008,
                                  "inclusive_end": "2026-06-30", "epc_bulk_release": "November 2026",
                                  "scope": "England, local-authority geography of the official fuel-poverty benchmark"}
    source_dir = root / "code"
    active_scripts = [p for p in source_dir.iterdir() if p.is_file() and p.suffix in (".py", ".sh")]
    active_scripts.extend((source_dir / "vendor").rglob("*.py"))
    receipts["code_sha256"] = {str(p.relative_to(source_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(active_scripts)}
    receipts["public_lookups"] = json.loads((root / "logs/public-inputs.json").read_text())
    receipts["cartography"] = boundary_receipt
    context = root / "raw/context"
    receipts["context_sha256"] = {str(p.relative_to(context)): file_hash(p) for p in sorted(context.rglob("*")) if p.is_file()}
    jobs = root / "logs/production-jobs.tsv"
    if jobs.is_file():
        receipts["slurm_jobs"] = dict(line.split() for line in jobs.read_text().splitlines() if line.strip())
    receipts["file_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir()) if f.is_file()}
    (out / "manifest.json").write_text(json.dumps(receipts, indent=2))
    out.rename(final)
    print(pd.DataFrame(summaries).head(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    publish(p.parse_args().root)
