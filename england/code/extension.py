"""Mechanism, response and price-surface aggregates for the England manuscript, computed on CREATE.

The primary run (housing.py, risk.py, publish.py) is left untouched. This module rereads the
validated dwelling panels and adds the neighbourhood descriptors and national tabulations that the
six-authority article reported: fabric, tenure and method composition, fuel-specific cost
increments under actual and common tariffs, weighted reference ensembles, first-crossing and
burden-band movements, baseline-fifth responses and the regional two-fuel price surfaces.

Stages
    reference   one job: national tariff weights, baseline boundaries and property rank agreement
    lad         one job per authority: neighbourhood aggregates and authority tabulations
    publish     one job: reconciliation with the primary aggregates, national tables, manifest

Only neighbourhood, authority and national aggregates are written to the results directory.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

from risk import STATES, costs, energy_fixed, fpar90, income_cdf

TAU = .10
CRISIS = ("S1", "S2", "S3")
PATH = ("S0", "S1", "S2", "S3")
# Complete tariffs published after the primary run (tariff_update.py) and stresses built on the latest of them.
SUPPLEMENT = ("S6d", "S7")
EXTRA = ("common_3x", "fixed_100", "S6c_gas_150", "S6c_electricity_150", "S6c_both_150", "S6d", "S7",
         "S7_gas_150", "S7_electricity_150", "S7_both_150")
TAG = "extension-v2"
ALL_STATES = (*STATES, *EXTRA)
# Analytical design weights for the S1-S3 reference ensemble (sensitivity schemes).
WEIGHTS = {"S1S2": (.5, .5, 0), "S1S3": (.5, 0, .5), "S2S3": (0, .5, .5),
           "S1_heavy": (.8, .1, .1), "S2_heavy": (.1, .8, .1), "S3_heavy": (.1, .1, .8)}
BANDS = np.array([.05, .10, .20])
BAND_LABELS = ("lt5", "5to10", "10to20", "ge20")
GAS_GRID = np.round(np.arange(1.0, 4.5001, .25), 2)
ELECTRIC_GRID = np.round(np.arange(1.0, 3.0001, .20), 2)
QUANTILES = (.10, .25, .50, .75, .90)
UNIT = "unit_rate_p_per_kwh_inc_vat"
STANDING = "standing_p_per_day_inc_vat"
EXTRA_SOURCE = ["certificate_number", "built_form", "walls_energy_eff", "roof_energy_eff", "windows_energy_eff",
                "floor_energy_eff", "report_type", "current_energy_efficiency", "energy_consumption_current",
                "mainheat_description", "transaction_type"]
FABRIC = {"very good": "good", "good": "good", "average": "average", "poor": "poor", "very poor": "poor"}
BUILT_FORM = {"detached": "detached", "semi-detached": "semi_detached", "mid-terrace": "terrace",
              "end-terrace": "terrace", "enclosed mid-terrace": "enclosed_terrace",
              "enclosed end-terrace": "enclosed_terrace"}
PROPERTY_TYPE = {"house": "house", "flat": "flat", "maisonette": "maisonette", "bungalow": "bungalow",
                 "park home": "park_home"}
TENURE = {"owner-occupied": "owner_occupied", "owner occupied": "owner_occupied",
          "rented (private)": "private_rented", "rental (private)": "private_rented",
          "rented (social)": "social_rented", "rental (social)": "social_rented"}


def clean(series):
    return series.astype("string").str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()


def tariffs(root):
    """Accepted regional Direct Debit spine (for the primary states) plus the later complete tariffs."""
    columns = ["scenario_id", "fuel", "ofgem_region", "payment_method", UNIT, STANDING]
    table = pd.read_csv(root / "raw/context/regional_price_spine.csv", usecols=columns)
    extra = pd.read_csv(root / "raw/context/regional_price_spine_supplement.csv", usecols=columns)
    if set(extra.scenario_id) != set(SUPPLEMENT) or set(extra.scenario_id) & set(table.scenario_id):
        raise ValueError("Unexpected supplementary tariff states")
    table = pd.concat([table, extra], ignore_index=True)
    return table[table.payment_method.eq("Direct Debit") & table.fuel.isin(["gas", "electricity"])].set_index(
        ["scenario_id", "fuel", "ofgem_region"]).sort_index()


def lad_list(root):
    return (root / "intermediate/geography/lads.txt").read_text().splitlines()


def core_panel(root, lad, columns=None):
    path = root / "intermediate/housing-windows" / lad / "properties.parquet"
    data = pd.read_parquet(path, columns=columns)
    return data.loc[data.primary_property_id.notna() & data.core_scenario_eligible].reset_index(drop=True)


def price_terms(core, prices):
    """Unit-rate ratios and annual standing-charge increments for every complete tariff."""
    regions = core.ofgem_region.to_numpy()

    def rate(state, fuel, column):
        return prices.loc[(state, fuel), column].reindex(regions).to_numpy(float)

    gm = core.gas_meter_exposure_flag.to_numpy(bool)
    em = core.electricity_meter_exposure_flag.to_numpy(bool)
    u0g, u0e = rate("S0", "gas", UNIT), rate("S0", "electricity", UNIT)
    s0g, s0e = rate("S0", "gas", STANDING), rate("S0", "electricity", STANDING)
    terms = {}
    for state in (*STATES[1:-2], *SUPPLEMENT):
        terms[state] = (rate(state, "gas", UNIT) / u0g, rate(state, "electricity", UNIT) / u0e,
                        3.65 * (gm * (rate(state, "gas", STANDING) - s0g) + em * (rate(state, "electricity", STANDING) - s0e)))
    return terms


def reference_terms(core, reference):
    """The same quantities under one England reference tariff applied to every dwelling."""
    gm = core.gas_meter_exposure_flag.to_numpy(float)
    em = core.electricity_meter_exposure_flag.to_numpy(float)
    ref = reference.set_index(["scenario_id", "fuel"])
    terms = {}
    for state in (*STATES[1:-2], *SUPPLEMENT):
        g = ref.at[(state, "gas"), UNIT] / ref.at[("S0", "gas"), UNIT]
        e = ref.at[(state, "electricity"), UNIT] / ref.at[("S0", "electricity"), UNIT]
        fees = 3.65 * (gm * (ref.at[(state, "gas"), STANDING] - ref.at[("S0", "gas"), STANDING])
                       + em * (ref.at[(state, "electricity"), STANDING] - ref.at[("S0", "electricity"), STANDING]))
        terms[state] = (g, e, fees)
    return terms


def extra_costs(core, terms):
    c0, fixed = energy_fixed(core)
    gas = core.weight_mains_gas.to_numpy(float)
    elec = core.weight_electricity.to_numpy(float)
    meters = core.gas_meter_exposure_flag.to_numpy(float) + core.electricity_meter_exposure_flag.to_numpy(float)
    values = {"common_3x": 3 * c0 + fixed, "fixed_100": c0 + fixed + 100 * meters}
    for state in SUPPLEMENT:
        g, e, fees = terms[state]
        values[state] = np.maximum(0, c0 * (gas * g + elec * e) + fixed + fees)
    for base in ("S6c", "S7"):
        g, e, fees = terms[base]
        values[base + "_gas_150"] = np.maximum(0, c0 * (gas * g * 1.5 + elec * e) + fixed + fees)
        values[base + "_electricity_150"] = np.maximum(0, c0 * (gas * g + elec * e * 1.5) + fixed + fees)
        values[base + "_both_150"] = np.maximum(0, c0 * 1.5 * (gas * g + elec * e) + fixed + fees)
    return np.column_stack([values[s] for s in EXTRA])


def weighted_fpar(crisis, q10, components, weights):
    """90th percentile of burden over fitted incomes and an unequally weighted S1-S3 ensemble."""
    w = np.asarray(weights, float)
    used = crisis[:, w > 0]
    low, high = used.min(axis=1) / q10, used.max(axis=1) / q10
    if not np.any(high > low):
        return low
    for _ in range(40):
        point = .5 * (low + high)
        with np.errstate(divide="ignore", invalid="ignore"):
            threshold = np.divide(crisis, point[:, None], out=np.zeros_like(crisis), where=point[:, None] > 0)
        exceed = income_cdf(threshold, components) @ w
        higher = exceed > .1
        low = np.where(higher, point, low)
        high = np.where(higher, high, point)
    return .5 * (low + high)


def income_quantile(q, components, start):
    low, high = start * 1e-3, start * 1e3
    for _ in range(200):
        mid = np.sqrt(low * high)
        if income_cdf(mid, components) < q:
            low = mid
        else:
            high = mid
        if high / low < 1 + 1e-13:
            break
    return float(np.sqrt(low * high))


def component_map(root, lsoas):
    comps = pd.read_parquet(root / "intermediate/calibrated/components.parquet",
                            filters=[("lsoa21cd", "in", list(lsoas))])
    return {key: [(r.component_weight, r.param_a, r.param_p, np.log(r.b_ahc)) for r in rows.itertuples()]
            for key, rows in comps.groupby("lsoa21cd")}


def rural_lookup(root):
    return pd.read_csv(root / "raw/context/ons-rural-urban-lsoa21.csv").rename(
        columns={"LSOA21CD": "lsoa21cd", "Urban_rural_flag": "rural_urban"}).set_index("lsoa21cd").rural_urban


# ---------------------------------------------------------------------------------------------
# Stage 1: national reference quantities
# ---------------------------------------------------------------------------------------------

def reference(root):
    final = root / "intermediate" / TAG / "reference"
    if (final / "inventory.json").is_file():
        return
    final.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=".reference-", dir=final.parent))
    prices = tariffs(root)
    scope = pd.read_parquet(root / "intermediate/calibrated/lsoas.parquet").set_index("lsoa21cd")
    usable = set(scope.index[scope.income_status.eq("calibrated")])
    columns = ["lsoa21cd", "primary_property_id", "core_scenario_eligible", "structural_required_cost_index_s0",
               "weight_mains_gas", "weight_electricity", "gas_meter_exposure_flag", "electricity_meter_exposure_flag",
               "ofgem_region", "energy_cost_s0", "fixed_cost_s0"]
    b0, b3, regions = [], [], []
    for lad in lad_list(root):
        core = core_panel(root, lad, columns)
        core = core[core.lsoa21cd.isin(usable)].reset_index(drop=True)
        if core.empty:
            continue
        q10 = core.lsoa21cd.map(scope.income_p10).to_numpy(float)
        v = costs(core, prices)
        b0.append(v[:, 0] / q10)
        b3.append(v[:, 3] / q10)
        regions.append(core.ofgem_region.value_counts())
    b0, b3 = np.concatenate(b0), np.concatenate(b3)
    weights = pd.concat(regions).groupby(level=0).sum().rename("core_properties")
    weights = (weights / weights.sum()).rename("weight")
    table = prices.reset_index()
    table = table[table.ofgem_region.isin(weights.index)]
    table["weight"] = table.ofgem_region.map(weights)
    # One England reference tariff: core-property-weighted mean of the regional Direct Debit components.
    ref = table.groupby(["scenario_id", "fuel"]).apply(
        lambda g: pd.Series({UNIT: np.average(g[UNIT], weights=g.weight),
                             STANDING: np.average(g[STANDING], weights=g.weight)})).reset_index()
    ref.to_csv(out / "england-reference-tariff.csv", index=False)
    weights.reset_index().rename(columns={"index": "ofgem_region"}).to_csv(out / "tariff-region-weights.csv", index=False)
    probabilities = [.2, .4, .6, .8, .9]
    cuts = {"S0": np.quantile(b0, probabilities).tolist(), "S3": np.quantile(b3, probabilities).tolist()}
    r0, r3 = rankdata(b0), rankdata(b3)
    rho = float(np.corrcoef(r0, r3)[0, 1])
    top5_0, top5_3 = b0 > cuts["S0"][3], b3 > cuts["S3"][3]
    top10_0, top10_3 = b0 > cuts["S0"][4], b3 > cuts["S3"][4]
    info = {"core_properties": int(len(b0)), "baseline_cut_probabilities": probabilities, "cuts": cuts,
            "property_rank_correlation_S0_S3": rho,
            "top_fifth_retention": float((top5_0 & top5_3).sum() / top5_0.sum()),
            "top_tenth_retention": float((top10_0 & top10_3).sum() / top10_0.sum()),
            "share_below_at_S0": float((b0 < TAU).mean()),
            "share_of_below_at_S0_reaching_by_S3": float(((b0 < TAU) & (b3 >= TAU)).sum() / (b0 < TAU).sum())}
    (out / "inventory.json").write_text(json.dumps(info, indent=2))
    out.rename(final)
    print(json.dumps(info))


# ---------------------------------------------------------------------------------------------
# Stage 2: one authority
# ---------------------------------------------------------------------------------------------

def certificate_extras(root, lad):
    from housing import identity_history  # deterministic re-selection of the latest certificates
    from six_area_required_cost.sap import infer_method_versions, load_method_registry
    work = root / "intermediate"
    aliases = json.loads((work / "geography/source-lads.json").read_text())[lad]
    files = sorted(path for code in aliases for path in (work / "certificates").glob(
        "[0-9][0-9][0-9][0-9]/local_authority=" + code + "/*.parquet"))
    selected, _ = identity_history(files, lad)
    selected = selected[selected.primary_property_id.notna()]
    parts = []
    for path in files:
        data = pq.ParquetFile(path).read(columns=EXTRA_SOURCE).to_pandas()
        data["certificate_number"] = data.certificate_number.str.strip()
        parts.append(data[data.certificate_number.isin(selected.index)])
    extras = pd.concat(parts, ignore_index=True).join(selected[["primary_property_id", "effective_lodgement_date"]],
                                                     on="certificate_number", validate="one_to_one")
    registry = load_method_registry(root / "raw/context/required_cost_method_registry.csv")
    extras[["method", "transition_flag"]] = infer_method_versions(extras, registry).to_numpy()
    return extras.drop(columns="certificate_number")


def classify(core, age_registry):
    """Harmonised categorical descriptors; unknown or unregistered labels stay visible."""
    heat = clean(core.mainheat_description).fillna("")
    electric = core.canonical_price_carrier.eq("electricity")
    system = np.select([~electric, heat.str.contains("heat pump|pwmp gwres"), heat.str.contains("storage")],
                       ["not_electric", "heat_pump", "storage"], default="direct_or_other")
    return pd.DataFrame({
        "property_type": clean(core.property_type).map(PROPERTY_TYPE).fillna("unknown"),
        "built_form": clean(core.built_form).map(BUILT_FORM).fillna("unknown"),
        "epc_band": core.current_energy_rating.astype("string").str.strip().str.upper().where(
            lambda s: s.isin(list("ABCDEFG")), "unknown"),
        "construction_age": clean(core.construction_age_band).map(age_registry).fillna("unknown"),
        "wall_efficiency": clean(core.walls_energy_eff).map(FABRIC).fillna("missing_or_not_applicable"),
        "roof_efficiency": clean(core.roof_energy_eff).map(FABRIC).fillna("missing_or_not_applicable"),
        "window_efficiency": clean(core.windows_energy_eff).map(FABRIC).fillna("missing_or_not_applicable"),
        "floor_efficiency": clean(core.floor_energy_eff).map(FABRIC).fillna("missing_or_not_applicable"),
        "price_carrier": core.canonical_price_carrier.astype("string"),
        "tenure_proxy": clean(core.tenure).map(TENURE).fillna("unknown"),
        "method": core.method.astype("string"),
        "transition_flag": core.transition_flag.astype(bool).map({True: "True", False: "False"}),
        "electric_system": system}, index=core.index).astype("string")


def grid_counts(gas_burden, electric_burden, fixed, labels, n_labels):
    """Homes at or above the threshold for every gas/electricity multiplier, by integer label."""
    width = len(ELECTRIC_GRID) + 1
    out = np.zeros((n_labels, len(GAS_GRID), len(ELECTRIC_GRID)), dtype=np.int64)
    for row, mg in enumerate(GAS_GRID):
        remainder = TAU - fixed - gas_burden * mg
        threshold = np.divide(remainder, electric_burden, out=np.full(len(remainder), np.inf), where=electric_burden > 0)
        threshold[(electric_burden == 0) & (remainder <= 0)] = -np.inf
        index = np.searchsorted(ELECTRIC_GRID, threshold, side="left")
        bins = np.bincount(labels * width + index, minlength=n_labels * width).reshape(n_labels, width)
        out[:, row, :] = bins[:, :-1].cumsum(axis=1)
    return out


def analyse(root, lad):
    final = root / "intermediate" / TAG / "lads" / lad
    if (final / "inventory.json").is_file():
        return
    final.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="." + lad + "-", dir=final.parent))
    ref_dir = root / "intermediate" / TAG / "reference"
    national = json.loads((ref_dir / "inventory.json").read_text())
    reference_tariff = pd.read_csv(ref_dir / "england-reference-tariff.csv")
    prices = tariffs(root)
    scope = pd.read_parquet(root / "intermediate/calibrated/lsoas.parquet", filters=[("ladcd", "=", lad)]).set_index("lsoa21cd")
    groups = component_map(root, scope.index)
    rural = rural_lookup(root)
    age_registry = pd.read_csv(root / "raw/context/construction_age_registry.csv").set_index(
        "source_value_normalized").target_group
    panel = core_panel(root, lad)
    core = panel[panel.lsoa21cd.isin(groups)].reset_index(drop=True)
    info = {"lad": lad, "official_lsoas": len(scope), "core": len(core)}
    if core.empty:
        scope.reset_index()[["lsoa21cd"]].assign(core_properties=0).to_parquet(out / "lsoas.parquet", index=False)
        (out / "inventory.json").write_text(json.dumps(info))
        out.rename(final)
        return
    extras = certificate_extras(root, lad)
    core = core.merge(extras, on="primary_property_id", how="left", validate="one_to_one")
    if core.method.isna().any() or not core.method.isin(
            ["rdsap_2012_inferred", "rdsap_10_inferred", "sap_2012_inferred", "sap_10_inferred"]).all():
        raise ValueError("Certificate descriptors did not rejoin every core dwelling in " + lad)
    classes = classify(core, age_registry)
    for column in ("current_energy_efficiency", "energy_consumption_current", "total_floor_area"):
        core[column] = pd.to_numeric(core[column], errors="coerce").astype(float)

    c0 = core.structural_required_cost_index_s0.to_numpy(float)
    energy, fixed = energy_fixed(core)
    gas = core.weight_mains_gas.to_numpy(float)
    elec = core.weight_electricity.to_numpy(float)
    q10 = core.lsoa21cd.map(scope.income_p10).to_numpy(float)
    actual = price_terms(core, prices)
    common = reference_terms(core, reference_tariff)
    v = costs(core, prices)
    g6, e6, f6 = actual["S6c"]
    if not np.allclose(v[:, STATES.index("S6c")], np.maximum(0, energy * (gas * g6 + elec * e6) + fixed + f6), rtol=1e-12, atol=1e-9):
        raise ValueError("Tariff terms do not reproduce the primary repricing")
    vx = extra_costs(core, actual)
    values = np.column_stack([v, vx])
    v_common = np.column_stack([np.maximum(0, energy * (gas * common[s][0] + elec * common[s][1]) + fixed + common[s][2])
                                for s in CRISIS])
    burden = values / q10[:, None]
    path_cols = [ALL_STATES.index(s) for s in PATH]
    monotone_violations = int((np.diff(burden[:, path_cols], axis=1) < -1e-12).any(axis=1).sum())

    def increments(terms):
        g = np.mean([np.broadcast_to(terms[s][0], c0.shape) for s in CRISIS], axis=0)
        e = np.mean([np.broadcast_to(terms[s][1], c0.shape) for s in CRISIS], axis=0)
        fees = np.mean([terms[s][2] for s in CRISIS], axis=0)
        return energy * gas * (g - 1), energy * elec * (e - 1), fees

    inc_actual, inc_common = increments(actual), increments(common)
    probability = np.empty_like(values)
    ref = np.empty(len(core))
    ref_common = np.empty(len(core))
    alt = {name: np.empty(len(core)) for name in WEIGHTS}
    rows = []
    quantile_rows = {}
    for key, indices in core.groupby("lsoa21cd", sort=False).indices.items():
        component = groups[key]
        probability[indices] = income_cdf(values[indices] / TAU, component)
        ref[indices] = fpar90(v[indices][:, 1:4], q10[indices][0], component)
        ref_common[indices] = fpar90(v_common[indices], q10[indices][0], component)
        for name, w in WEIGHTS.items():
            alt[name][indices] = weighted_fpar(v[indices][:, 1:4], q10[indices][0], component, w)
        quantile_rows[key] = [income_quantile(q, component, q10[indices][0]) for q in QUANTILES]
    for key in scope.index.difference(quantile_rows.keys()):
        if key in groups:
            quantile_rows[key] = [income_quantile(q, groups[key], scope.at[key, "income_p10"]) for q in QUANTILES]

    first = np.full(len(core), len(PATH))
    for position in range(len(PATH) - 1, -1, -1):
        first[burden[:, path_cols[position]] >= TAU] = position
    cuts0, cuts3 = np.array(national["cuts"]["S0"]), np.array(national["cuts"]["S3"])
    fifth = np.searchsorted(cuts0[:4], burden[:, 0], side="left")
    band0 = np.searchsorted(BANDS, burden[:, 0], side="right")
    band3 = np.searchsorted(BANDS, burden[:, 3], side="right")
    band6 = np.searchsorted(BANDS, burden[:, STATES.index("S6c")], side="right")
    band7 = np.searchsorted(BANDS, burden[:, ALL_STATES.index("S7")], side="right")

    frame = pd.DataFrame({"lsoa21cd": core.lsoa21cd.to_numpy(), "n": 1, "c0": c0, "c0_gas": energy * gas, "c0_electricity": energy * elec, "c0_fixed": fixed,
                          "weight_gas": gas, "weight_electricity": elec,
                          "gas_meter": core.gas_meter_exposure_flag.to_numpy(float),
                          "electricity_meter": core.electricity_meter_exposure_flag.to_numpy(float),
                          "floor_area": core.total_floor_area.to_numpy(float),
                          "energy_efficiency_score": core.current_energy_efficiency.to_numpy(float),
                          "energy_consumption": core.energy_consumption_current.to_numpy(float),
                          "burden_gas_s0": energy * gas / q10, "burden_electricity_s0": energy * elec / q10, "burden_fixed_s0": fixed / q10,
                          "fpar90": ref, "fpar90_common": ref_common,
                          "increment_gas_actual": inc_actual[0], "increment_electricity_actual": inc_actual[1],
                          "increment_standing_actual": inc_actual[2],
                          "increment_gas_common": inc_common[0], "increment_electricity_common": inc_common[1],
                          "increment_standing_common": inc_common[2],
                          "burden_increment_gas": inc_actual[0] / q10, "burden_increment_electricity": inc_actual[1] / q10,
                          "burden_increment_standing": inc_actual[2] / q10})
    for name in WEIGHTS:
        frame["fpar90_" + name] = alt[name]
    for j, state in enumerate(ALL_STATES):
        frame["p90_" + state] = burden[:, j]
        frame["mass_" + state] = probability[:, j]
        frame["above10_" + state] = burden[:, j] >= TAU
        frame["above20_" + state] = burden[:, j] >= .20
    for position, state in enumerate(PATH):
        frame["first_" + state] = first == position
    frame["first_never"] = first == len(PATH)
    sums = ["n", *[c for c in frame.columns if c.startswith(("mass_", "above10_", "above20_", "first_"))]]
    means = [c for c in frame.columns if c not in sums and c != "lsoa21cd"]
    grouped = frame.groupby("lsoa21cd")
    lsoa = grouped[sums].sum().rename(columns={"n": "core_properties"}).join(grouped[means].mean())
    lsoa["energy_consumption_nonmissing"] = grouped.energy_consumption.count()
    # Reference exposure recomputed over certificate-validity and strict-UPRN subsamples.
    for flag in ("sample_valid10", "sample_strict_uprn"):
        mask = core[flag].fillna(False).to_numpy(bool)
        subset = pd.DataFrame({"lsoa21cd": core.lsoa21cd.to_numpy()[mask], "value": ref[mask]}).groupby("lsoa21cd").value
        lsoa["fpar90_" + flag] = subset.mean()
        lsoa["count_" + flag] = subset.size()
        lsoa["count_" + flag] = lsoa["count_" + flag].fillna(0).astype(int)
    for dimension in classes.columns:
        table = pd.crosstab(core.lsoa21cd, classes[dimension])
        table.columns = [f"n__{dimension}__{value}" for value in table.columns]
        lsoa = lsoa.join(table)
    count_columns = [c for c in lsoa.columns if c.startswith("n__")]
    lsoa[count_columns] = lsoa[count_columns].fillna(0).astype(int)
    region_counts = pd.crosstab(core.lsoa21cd, core.ofgem_region)
    lsoa["tariff_region"] = region_counts.idxmax(axis=1)
    lsoa["tariff_region_share"] = region_counts.max(axis=1) / region_counts.sum(axis=1)
    result = scope[["msoa21cd", "ladcd", "ladnm", "fuel_poverty_region", "fuel_poverty_households",
                    "fuel_poverty_households_in_fuel_poverty", "official_fuel_poverty_rate", "income_status",
                    "income_mean", "income_p10", "msoa_income_mean", "msoa_income_upper", "msoa_income_lower"]].join(lsoa, how="left")
    result["core_properties"] = result.core_properties.fillna(0).astype(int)
    quantiles = pd.DataFrame.from_dict(quantile_rows, orient="index", columns=[f"income_q{int(100*q):02d}" for q in QUANTILES])
    result = result.join(quantiles)
    fitted = result.income_q10.notna()
    quantile_gap = float((result.loc[fitted, "income_q10"] / result.loc[fitted, "income_p10"] - 1).abs().max()) if fitted.any() else 0.0
    if quantile_gap > 1e-4:
        raise ValueError("Fitted income quantiles disagree with the calibrated tenth percentile")
    info["income_q10_max_relative_gap"] = quantile_gap
    primary = pd.read_parquet(root / "intermediate/risk" / lad / "lsoas.parquet").set_index("lsoa21cd")
    both = result.index[result.core_properties.gt(0)]
    if (not result.core_properties.equals(primary.core_properties.reindex(result.index).fillna(0).astype(int))
            or not np.allclose(result.loc[both, "fpar90"], primary.loc[both, "fpar90"], rtol=1e-10, atol=1e-12)
            or any(not np.allclose(result.loc[both, p + s], primary.loc[both, p + s], rtol=1e-9, atol=1e-9)
                   for p in ("p90_", "mass_", "above10_") for s in STATES)):
        raise ValueError("Extended aggregates do not reproduce the primary risk stage in " + lad)
    result.reset_index().to_parquet(out / "lsoas.parquet", index=False)

    # Authority tabulations, split by rural/urban neighbourhood class.
    ru = core.lsoa21cd.map(rural).to_numpy()
    if pd.isna(ru).any():
        raise ValueError("Neighbourhood without a rural/urban class in " + lad)
    is_rural = (ru == "Rural").astype(np.int64)
    tab = []
    for code, name in enumerate(("Urban", "Rural")):
        use = is_rural == code
        if not use.any():
            continue
        for q in range(5):
            m = use & (fifth == q)
            tab.append({"table": "baseline_fifth", "rural_urban": name, "row": f"Q{q+1}", "column": "properties", "value": int(m.sum())})
            for j, state in enumerate(ALL_STATES):
                tab.append({"table": "baseline_fifth", "rural_urban": name, "row": f"Q{q+1}", "column": "mass_" + state,
                            "value": float(probability[m, j].sum())})
                tab.append({"table": "baseline_fifth", "rural_urban": name, "row": f"Q{q+1}", "column": "above10_" + state,
                            "value": int((burden[m, j] >= TAU).sum())})
        for target, band in (("S3", band3), ("S6c", band6), ("S7", band7)):
            matrix = np.bincount(band0[use] * 4 + band[use], minlength=16).reshape(4, 4)
            for i, a in enumerate(BAND_LABELS):
                for j, b in enumerate(BAND_LABELS):
                    tab.append({"table": "band_transition_S0_" + target, "rural_urban": name, "row": a, "column": b,
                                "value": int(matrix[i, j])})
        top5 = (burden[:, 0] > cuts0[3]) & use
        top10 = (burden[:, 0] > cuts0[4]) & use
        tab += [{"table": "retention", "rural_urban": name, "row": "top_fifth", "column": "at_S0", "value": int(top5.sum())},
                {"table": "retention", "rural_urban": name, "row": "top_fifth", "column": "retained_S3",
                 "value": int((top5 & (burden[:, 3] > cuts3[3])).sum())},
                {"table": "retention", "rural_urban": name, "row": "top_tenth", "column": "at_S0", "value": int(top10.sum())},
                {"table": "retention", "rural_urban": name, "row": "top_tenth", "column": "retained_S3",
                 "value": int((top10 & (burden[:, 3] > cuts3[4])).sum())}]
        for dimension in classes.columns:
            for value, idx in classes.loc[use].groupby(dimension).indices.items():
                rows_ = np.flatnonzero(use)[idx]
                record = {"properties": len(rows_), "fpar90_sum": float(ref[rows_].sum()),
                          "floor_area_sum": float(np.nansum(core.total_floor_area.to_numpy(float)[rows_])),
                          "c0_sum": float(c0[rows_].sum())}
                for state in ("S0", "S3", "S6c", "S7", "gas_3x", "electricity_3x"):
                    j = ALL_STATES.index(state)
                    record["above10_" + state] = int((burden[rows_, j] >= TAU).sum())
                    record["mass_" + state] = float(probability[rows_, j].sum())
                for column, number in record.items():
                    tab.append({"table": "category__" + dimension, "rural_urban": name, "row": value, "column": column, "value": number})
        for region, count in core.ofgem_region[use].value_counts().items():
            tab.append({"table": "tariff_region", "rural_urban": name, "row": region, "column": "properties", "value": int(count)})
    pd.DataFrame(tab).assign(ladcd=lad).to_parquet(out / "tabulations.parquet", index=False)
    gas_b, elec_b = energy * gas / q10, energy * elec / q10
    meters = core.gas_meter_exposure_flag.to_numpy(float) + core.electricity_meter_exposure_flag.to_numpy(float)
    surfaces = np.stack([grid_counts(gas_b, elec_b, fixed / q10, is_rural, 2),
                         grid_counts(gas_b, elec_b, fixed / q10 + 100 * meters / q10, is_rural, 2)])
    np.save(out / "price-surface.npy", surfaces)
    # The surface and the single-state counts use different floating-point routes to the same
    # inequality, so an exact tie can fall on either side. Record the gaps; reject real drift.
    gaps = {"S0": int(surfaces[0, :, 0, 0].sum()) - int((burden[:, 0] >= TAU).sum()),
            "gas_3x": int(surfaces[0, :, int(np.searchsorted(GAS_GRID, 3.0)), 0].sum()) - int(
                (burden[:, STATES.index("gas_3x")] >= TAU).sum()),
            "electricity_3x": int(surfaces[0, :, 0, int(np.searchsorted(ELECTRIC_GRID, 3.0))].sum()) - int(
                (burden[:, STATES.index("electricity_3x")] >= TAU).sum()),
            "fixed_100": int(surfaces[1, :, 0, 0].sum()) - int((burden[:, ALL_STATES.index("fixed_100")] >= TAU).sum())}
    if max(abs(g) for g in gaps.values()) > 3:
        raise ValueError("Price surface does not reconcile with single-state counts in " + lad)
    info.update({"rural_core": int(is_rural.sum()), "monotone_path_violations": monotone_violations,
                 "price_surface_tie_gaps": gaps,
                 "unregistered_age_labels": int(classes.construction_age.eq("unknown").sum()),
                 "electric_heat_pump": int(classes.electric_system.eq("heat_pump").sum())})
    (out / "inventory.json").write_text(json.dumps(info))
    out.rename(final)
    print(json.dumps(info))


# ---------------------------------------------------------------------------------------------
# Stage 3: publish
# ---------------------------------------------------------------------------------------------

def publish(root, expected_lsoas=33755, expected_lads=296):
    final = root / ("results/england-20260630-" + TAG)
    if (final / "manifest.json").is_file():
        return
    out = Path(tempfile.mkdtemp(prefix=".extension-", dir=final.parent))
    base = root / "intermediate" / TAG
    lads = lad_list(root)
    inventories = [json.loads((base / "lads" / lad / "inventory.json").read_text()) for lad in lads]
    lsoa = pd.concat([pd.read_parquet(base / "lads" / lad / "lsoas.parquet") for lad in lads], ignore_index=True)
    count_columns = [c for c in lsoa.columns if c.startswith("n__")]
    lsoa[count_columns] = lsoa[count_columns].fillna(0).astype(int)
    rural = rural_lookup(root)
    lsoa["rural_urban"] = lsoa.lsoa21cd.map(rural)
    published = pd.read_parquet(root / "results/england-20260630/neighbourhood-aggregates.parquet").set_index("lsoa21cd")
    aligned = lsoa.set_index("lsoa21cd")
    checks = {"complete official neighbourhood frame": len(lsoa) == expected_lsoas and lsoa.lsoa21cd.is_unique
              and set(lsoa.lsoa21cd) == set(published.index),
              "core dwelling counts equal the published aggregates":
                  aligned.core_properties.reindex(published.index).fillna(0).astype(int).equals(published.core_properties.astype(int)),
              "every authority processed": len(inventories) == expected_lads}
    both = published.index[published.core_properties.gt(0)]
    for column in ["fpar90", *[p + s for p in ("p90_", "mass_", "above10_") for s in STATES]]:
        checks["published " + column + " reproduced"] = bool(np.allclose(
            aligned.loc[both, column].to_numpy(float), published.loc[both, column].to_numpy(float), rtol=1e-9, atol=1e-9))
    shares = aligned.loc[both, count_columns]
    for dimension in sorted({c.split("__")[1] for c in count_columns}):
        selected = [c for c in count_columns if c.split("__")[1] == dimension]
        checks["composition of " + dimension + " sums to the core"] = bool(
            shares[selected].sum(axis=1).eq(aligned.loc[both, "core_properties"]).all())
    if not all(checks.values()):
        raise ValueError("Extension validation failed: " + ", ".join(k for k, v in checks.items() if not v))
    lsoa.to_parquet(out / "neighbourhood-extension.parquet", index=False, compression="zstd")
    tabs = pd.concat([pd.read_parquet(base / "lads" / lad / "tabulations.parquet") for lad in lads
                      if (base / "lads" / lad / "tabulations.parquet").is_file()], ignore_index=True)
    region = lsoa.drop_duplicates("ladcd").set_index("ladcd").fuel_poverty_region
    tabs["region"] = tabs.ladcd.map(region)
    tabs.groupby(["table", "region", "rural_urban", "row", "column"], as_index=False).value.sum().to_csv(
        out / "regional-tabulations.csv", index=False)
    rows = []
    for lad in lads:
        path = base / "lads" / lad / "price-surface.npy"
        if not path.is_file():
            continue
        surface = np.load(path)
        for slice_index, increment in enumerate((0, 100)):
            for code, name in enumerate(("Urban", "Rural")):
                counts = surface[slice_index, code]
                if not counts.any():
                    continue
                grid = pd.DataFrame(counts, index=GAS_GRID, columns=ELECTRIC_GRID).rename_axis(
                    "gas_multiplier").reset_index().melt("gas_multiplier", var_name="electricity_multiplier",
                                                         value_name="high_burden_properties")
                rows.append(grid.assign(ladcd=lad, rural_urban=name, standing_increment=increment))
    surfaces = pd.concat(rows, ignore_index=True)
    surfaces["region"] = surfaces.ladcd.map(region)
    surfaces.groupby(["standing_increment", "region", "rural_urban", "gas_multiplier", "electricity_multiplier"],
                     as_index=False).high_burden_properties.sum().to_csv(out / "price-surface-by-region.csv", index=False)
    six = ["E06000023", "E08000003", "E08000012", "E08000025", "E08000029", "E09000033"]
    surfaces[surfaces.ladcd.isin(six)].groupby(
        ["standing_increment", "ladcd", "gas_multiplier", "electricity_multiplier"],
        as_index=False).high_burden_properties.sum().to_csv(out / "price-surface-original-six.csv", index=False)
    for name in ("england-reference-tariff.csv", "tariff-region-weights.csv"):
        (out / name).write_bytes((base / "reference" / name).read_bytes())
    receipts = {"checks": checks, "reference": json.loads((base / "reference/inventory.json").read_text()),
                "authorities": len(inventories), "core_properties": int(sum(i["core"] for i in inventories)),
                "monotone_path_violations": int(sum(i.get("monotone_path_violations", 0) for i in inventories)),
                "electric_heat_pump_homes": int(sum(i.get("electric_heat_pump", 0) for i in inventories)),
                "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted((root / "code").glob("*.py"))},
                "primary_manifest_sha256": hashlib.sha256(
                    (root / "results/england-20260630/manifest.json").read_bytes()).hexdigest()}
    receipts["file_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir()) if f.is_file()}
    (out / "manifest.json").write_text(json.dumps(receipts, indent=2))
    out.rename(final)
    print(json.dumps({k: receipts[k] for k in ("authorities", "core_properties", "monotone_path_violations")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["reference", "lad", "publish"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=int)
    parser.add_argument("--lad")
    args = parser.parse_args()
    if args.stage == "reference":
        reference(args.root)
    elif args.stage == "lad":
        analyse(args.root, args.lad or lad_list(args.root)[args.index])
    else:
        publish(args.root)
