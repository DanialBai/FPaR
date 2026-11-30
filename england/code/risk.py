"""Calculate the primary EES risk measures from restricted property panels on CREATE."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_expit

STATES = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c", "gas_3x", "electricity_3x")


def energy_fixed(data):
    """Energy part of the S0 cost, which scales with unit rates, and the fixed standing charges (restated basis)."""
    c0 = data.structural_required_cost_index_s0.to_numpy(float)
    if "energy_cost_s0" in data:
        return data.energy_cost_s0.to_numpy(float), data.fixed_cost_s0.to_numpy(float)
    return c0, np.zeros(len(c0))


def costs(data, tariffs):
    c0, fixed = energy_fixed(data)
    gas = data.weight_mains_gas.to_numpy(float)
    elec = data.weight_electricity.to_numpy(float)
    if not np.allclose(gas + elec, 1, atol=1e-12, rtol=0):
        raise ValueError("Core dwelling has unsupported service costs")
    regions = data.ofgem_region.to_numpy()
    def rate(s, f, col):
        return tariffs.loc[(s, f), col].reindex(regions).to_numpy(float)
    unit = "unit_rate_p_per_kwh_inc_vat"
    standing = "standing_p_per_day_inc_vat"
    u0g, u0e = rate("S0", "gas", unit), rate("S0", "electricity", unit)
    s0g, s0e = rate("S0", "gas", standing), rate("S0", "electricity", standing)
    gm = data.gas_meter_exposure_flag.to_numpy(bool)
    em = data.electricity_meter_exposure_flag.to_numpy(bool)
    result = {"S0": c0 + fixed, "gas_3x": c0 * (1 + 2 * gas) + fixed, "electricity_3x": c0 * (1 + 2 * elec) + fixed}
    for state in STATES[1:-2]:
        g = rate(state, "gas", unit) / u0g
        e = rate(state, "electricity", unit) / u0e
        fees = 3.65 * (gm * (rate(state, "gas", standing) - s0g) + em * (rate(state, "electricity", standing) - s0e))
        result[state] = np.maximum(0, c0 * (gas * g + elec * e) + fixed + fees)
    values = np.column_stack([result[s] for s in STATES])
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid repricing")
    return values


def income_cdf(x, components):
    income = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        log_income = np.log(income)
    result = np.zeros_like(log_income)
    for w, a, p, log_b in components:
        result += w * np.exp(p * log_expit(a * (log_income - log_b)))
    return result


def fpar90(crisis, q10, components):
    low, high = np.min(crisis, axis=1) / q10, np.max(crisis, axis=1) / q10
    if not np.any(high > low):
        return low
    # At the 90th percentile of burden the probability of exceeding it is 0.10.
    for _ in range(40):
        point = .5 * (low + high)
        with np.errstate(divide="ignore", invalid="ignore"):
            threshold = np.divide(crisis, point[:, None], out=np.zeros_like(crisis), where=point[:, None] > 0)
        exceed = income_cdf(threshold, components).mean(axis=1)
        higher = exceed > .1
        low = np.where(higher, point, low)
        high = np.where(higher, high, point)
    return .5 * (low + high)


def analyse(root, lad, window):
    inter = root / "intermediate"
    parent = inter / ("risk" if window == "primary" else "risk-archive")
    parent.mkdir(exist_ok=True)
    final = parent / lad
    if (final / "inventory.json").exists():
        return
    out = Path(tempfile.mkdtemp(prefix="." + lad + "-", dir=parent))
    data = pd.read_parquet(inter / "housing-windows" / lad / "properties.parquet")
    key = window + "_property_id"
    data = data.loc[data[key].notna()].rename(columns={key: "property_id"}).reset_index(drop=True)
    scope = pd.read_parquet(inter / "calibrated/lsoas.parquet", filters=[("ladcd", "=", lad)]).set_index("lsoa21cd")
    comps = pd.read_parquet(inter / "calibrated/components.parquet", filters=[("lsoa21cd", "in", scope.index.tolist())])
    groups = {}
    for key, rows in comps.groupby("lsoa21cd"):
        groups[key] = [(r.component_weight, r.param_a, r.param_p, np.log(r.b_ahc)) for r in rows.itertuples()]
    fp = pd.read_csv(root / "raw/context/regional_price_spine.csv")
    prices = fp[fp.payment_method.eq("Direct Debit") & fp.fuel.isin(["gas", "electricity"])].set_index(
        ["scenario_id", "fuel", "ofgem_region"]).sort_index()
    core = data[data.core_scenario_eligible & data.lsoa21cd.isin(groups)].reset_index(drop=True)
    if not set(data.lsoa21cd).issubset(scope.index):
        raise ValueError("Covered neighbourhood absent from the official frame")
    counts = data.groupby("lsoa21cd").agg(coverage_properties=("property_id", "size"),
                                           cost_eligible_properties=("core_scenario_eligible", "sum"))
    for category in ("mains_gas", "electricity", "heating_oil", "heat_network_or_community"):
        counts["coverage_" + category] = data.canonical_price_carrier.eq(category).groupby(data.lsoa21cd).sum()
    counts["cost_eligible_original_labels"] = (data.core_scenario_eligible & data.exact_source_labels).groupby(data.lsoa21cd).sum()
    counts["coverage_missing_tariff_region"] = data.ofgem_region.isna().groupby(data.lsoa21cd).sum()
    scope = scope.join(counts, how="left")
    count_names = list(counts.columns)
    scope[count_names] = scope[count_names].fillna(0).astype(int)
    rows = []
    if len(core):
        priced = costs(core, prices)
        for key, indices in core.groupby("lsoa21cd", sort=False).indices.items():
            group, v = core.iloc[indices], priced[indices]
            component = groups[key]
            q10 = scope.at[key, "income_p10"]
            if abs(income_cdf(q10, component) - .1) > 1e-7:
                raise ValueError("Fitted income P10 failed CDF check at " + key)
            mass = income_cdf(v / .1, component).sum(axis=0)
            ref = fpar90(v[:, 1:4], q10, component)
            gas = group.weight_mains_gas.to_numpy(float)
            e = group.weight_electricity.to_numpy(float)
            energy, fixed = energy_fixed(group)
            b0 = energy / q10
            row = {"lsoa21cd": key, "core_properties": len(group), "fpar90": ref.mean(),
                   "mean_electricity_cost_share": e.mean(), "gas_burden_s0": np.mean(b0 * gas),
                   "electricity_burden_s0": np.mean(b0 * e), "fixed_burden_s0": np.mean(fixed / q10),
                   "electric_heating_share": group.canonical_price_carrier.eq("electricity").mean(),
                   "flat_share": group.property_type.str.lower().eq("flat").mean(),
                   "epc_ac_share": group.current_energy_rating.str.upper().isin(["A", "B", "C"]).mean(),
                   "mean_floor_area": group.total_floor_area.mean()}
            for j, s in enumerate(STATES):
                row["p90_" + s] = np.mean(v[:, j] / q10)
                row["mass_" + s] = mass[j]
                row["above10_" + s] = int(np.count_nonzero(v[:, j] / q10 >= .1))
            if mass.min() < 0 or mass.max() > len(group) * (1 + 1e-12):
                raise ValueError("Invalid expected exceedance count")
            rows.append(row)
    results = pd.DataFrame(rows)
    if len(results):
        scope = scope.join(results.set_index("lsoa21cd"), how="left")
    else:
        for col in ["core_properties", "fpar90", "mean_electricity_cost_share", "gas_burden_s0", "electricity_burden_s0", "fixed_burden_s0",
                    *["mass_" + s for s in STATES], *["p90_" + s for s in STATES], *["above10_" + s for s in STATES]]:
            scope[col] = np.nan
    scope["core_properties"] = scope.core_properties.fillna(0).astype(int)
    scope["core_share_of_coverage"] = scope.core_properties.div(scope.coverage_properties.where(scope.coverage_properties.gt(0)))
    scope["assessable"] = scope.core_share_of_coverage.ge(.5) & scope.fpar90.notna()
    if scope.core_properties.sum() != len(core) or scope.coverage_properties.sum() != len(data):
        raise ValueError("Risk counts do not reconcile")
    scope.reset_index().to_parquet(out / "lsoas.parquet", index=False)
    info = {"lad": lad, "official_lsoas": len(scope), "coverage": len(data), "core": len(core),
            "assessable": int(scope.assessable.sum())}
    (out / "inventory.json").write_text(json.dumps(info))
    out.rename(final)
    print(json.dumps(info))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    a = p.parse_args()
    lad = (a.root / "intermediate/geography/lads.txt").read_text().splitlines()[a.index]
    for window in ("primary", "archive"):
        analyse(a.root, lad, window)
