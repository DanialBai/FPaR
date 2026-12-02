"""Heat-pump conversion of gas-heated houses on the restated England baseline.

Runs on King's CREATE next to the England pipeline, one authority per call ('lad') and one national collation
('publish'). It reads the original project's panels and certificates through restate.restate() and writes to
intermediate/v1-electrification-houses and results/england-20260630-v1-electrification. Only neighbourhood and national
aggregates leave CREATE.

Counterfactual. A gas-heated house or bungalow that converts keeps its heat demand. The gas it needs for space and
water heating (restated S0 gas cost over the regional S0 gas unit rate) is multiplied by the boiler efficiency ETA and
divided by the seasonal performance of the heat pump, and the electricity is priced at the regional single-rate tariff:

    E' = E + G * (p_e0 / p_g0) * ETA / SPF,    G' = 0,    F' = F - gas standing charge.

Flats, maisonettes and park homes keep their gas heating. Fabric, other electricity use, incomes and tariffs are
unchanged. Within each authority every gas-heated house is equally likely to convert, and the draws are nested across
conversion shares.

Price states: the dated tariffs and stresses of the restated run, and a threefold gas unit price with the electricity
unit price rising by a fraction b of the gas rise (m_e = 1 + 2b), b = 0, 0.1, ..., 1, at 2021 standing charges.

    python electrify.py lad --root $FUEL_RISK_ROOT --index 0..295
    python electrify.py publish --root $FUEL_RISK_ROOT
"""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from extension import PROPERTY_TYPE, TENURE, clean, component_map, lad_list, tariffs
from restate import STANDING, TAU, UNIT, certificate_fields, restate
from risk import income_cdf

TAG = "v1-electrification-houses"
RESULT = "results/england-20260630-v1-electrification"
ETA = .90
CENTRAL = 2.8
SPFS = (2.5, 2.8, 3.5)
SHARES = (.10, .25, .50, .75, 1.0)
DATED = ("S1", "S2", "S3", "S4", "S6a", "S6b", "S6c", "S6d", "S7")
PASS = tuple(range(1, 10))  # electricity rise as tenths of the gas rise; 0 is gas_3x and 10 is common_3x
STATES = ("S0", *DATED, "gas_3x", "electricity_3x", "common_3x", "S7_gas_150", "S7_electricity_150",
          "gas_S0_electricity_S7", *[f"gas_3x_pass_{k}" for k in PASS])
PUBLISHED = ("S0", *DATED, "gas_3x", "electricity_3x")  # states of the restated run, used for the baseline check
SCENARIOS = ([(0.0, CENTRAL)] + [(s, CENTRAL) for s in SHARES] + [(s, k) for k in (2.5, 3.5) for s in (.50, 1.0)])
GROUPS = ("house_gas", "house_heat_pump", "flat_gas", "direct_or_other_electric", "storage", "heat_pump_existing")
CONVERTIBLE = ("house", "bungalow")


def name(share, spf):
    return f"{share:.2f}|{spf:.1f}"


def state_terms(core, prices):
    regions = core.ofgem_region.to_numpy()

    def rate(state, fuel, column):
        return prices.loc[(state, fuel), column].reindex(regions).to_numpy(float)

    u0g, u0e = rate("S0", "gas", UNIT), rate("S0", "electricity", UNIT)
    s0g, s0e = rate("S0", "gas", STANDING), rate("S0", "electricity", STANDING)
    terms = {s: (rate(s, "gas", UNIT) / u0g, rate(s, "electricity", UNIT) / u0e,
                 3.65 * (rate(s, "gas", STANDING) - s0g), 3.65 * (rate(s, "electricity", STANDING) - s0e)) for s in DATED}
    return terms, u0g, u0e, s0g


def cost_matrix(g, e, f, gm, em, terms):
    out = np.empty((len(g), len(STATES)))
    mg7, me7, dg7, de7 = terms["S7"]
    for j, s in enumerate(STATES):
        if s == "S0":
            v = g + e + f
        elif s == "gas_3x":
            v = 3 * g + e + f
        elif s == "electricity_3x":
            v = g + 3 * e + f
        elif s == "common_3x":
            v = 3 * g + 3 * e + f
        elif s.startswith("gas_3x_pass_"):
            v = 3 * g + (1 + .2 * int(s.rsplit("_", 1)[1])) * e + f
        elif s == "S7_gas_150":
            v = 1.5 * mg7 * g + me7 * e + f + gm * dg7 + em * de7
        elif s == "S7_electricity_150":
            v = mg7 * g + 1.5 * me7 * e + f + gm * dg7 + em * de7
        elif s == "gas_S0_electricity_S7":
            v = g + me7 * e + f
        else:
            mg, me, dg, de = terms[s]
            v = mg * g + me * e + f + gm * dg + em * de
        out[:, j] = np.maximum(0.0, v)
    return out


def analyse(root, lad):
    final = root / "intermediate" / TAG / "lads" / lad
    if (final / "inventory.json").is_file():
        return
    final.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="." + lad + "-", dir=final.parent))
    start = time.time()
    prices = tariffs(root)
    multi = pd.read_csv(Path(__file__).resolve().parents[1] / "data/tariffs/s0_multiregister.csv")
    scope = pd.read_parquet(root / "intermediate/calibrated/lsoas.parquet", filters=[("ladcd", "=", lad)]).set_index("lsoa21cd")
    groups = component_map(root, scope.index)
    panel = pd.read_parquet(root / "intermediate/housing-windows" / lad / "properties.parquet")
    coverage = panel.loc[panel.primary_property_id.notna() & panel.lsoa21cd.isin(groups)]
    core = coverage.loc[coverage.core_scenario_eligible].reset_index(drop=True)
    info = {"lad": lad, "core": len(core)}
    lsoa_rows, tabs, effects, stock = [], [], [], []
    if len(core):
        fields = certificate_fields(root, lad)
        core = core.merge(fields, on="primary_property_id", how="left", validate="one_to_one")
        core = core.sort_values("lsoa21cd", kind="stable").reset_index(drop=True)
        bases, pinfo, _, _ = restate(core, prices, multi)
        g0, e0, f0 = (np.asarray(a, float) for a in bases["restated"])
        n = len(core)
        terms, u0g, u0e, s0g = state_terms(core, prices)
        gm0 = core.gas_meter_exposure_flag.to_numpy(bool)
        em = core.electricity_meter_exposure_flag.to_numpy(bool)
        q10 = core.lsoa21cd.map(scope.income_p10).to_numpy(float)
        codes = core.lsoa21cd.to_numpy()
        starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
        ends = np.r_[starts[1:], n]
        keys = codes[starts]
        size = (ends - starts).astype(float)

        carrier = pinfo.carrier.to_numpy()
        desc = clean(core.mainheat_description).fillna("")
        system = np.where(carrier == "electricity",
                          np.where(desc.str.contains("heat pump|pwmp gwres"), "heat_pump_existing",
                                   np.where(desc.str.contains("storage"), "storage", "direct_or_other_electric")), "gas")
        tenure = clean(core.tenure).map(TENURE).fillna("unknown").to_numpy()
        ptype = clean(core.property_type).map(PROPERTY_TYPE).fillna("other").to_numpy()
        gas_heated = carrier == "mains_gas"
        eligible = gas_heated & (g0 > 0) & np.isin(ptype, CONVERTIBLE)
        n_e = int(eligible.sum())
        info.update({"gas_heated": int(gas_heated.sum()), "eligible": n_e,
                     "gas_kwh_sum": float((g0[eligible] * 100 / u0g[eligible]).sum()),
                     "gas_cost_sum": float(g0[eligible].sum()), "gas_standing_sum": float((3.65 * s0g * gm0)[eligible].sum())})

        # Baseline and converted costs and exceedance probabilities for every home.
        cost_b = cost_matrix(g0, e0, f0, gm0, em, terms)
        prob_b = np.empty_like(cost_b)
        for a, b, key in zip(starts, ends, keys):
            prob_b[a:b] = income_cdf(cost_b[a:b] / TAU, groups[key])
        conv = {}
        for spf in SPFS:
            g1 = np.where(eligible, 0.0, g0)
            e1 = np.where(eligible, e0 + g0 * (u0e / u0g) * ETA / spf, e0)
            f1 = np.where(eligible, f0 - 3.65 * s0g * gm0, f0)
            gm1 = gm0 & ~eligible
            cost_c = cost_matrix(g1, e1, f1, gm1, em, terms)
            prob_c = prob_b.copy()
            for a, b, key in zip(starts, ends, keys):
                rows = a + np.flatnonzero(eligible[a:b])
                if len(rows):
                    prob_c[rows] = income_cdf(cost_c[rows] / TAU, groups[key])
            conv[spf] = (g1, e1, f1, cost_c, prob_c)

        # The baseline must reproduce the restated run.
        published = pd.read_parquet(root / "intermediate/v1-restated/lads" / lad / "lsoas.parquet").set_index("lsoa21cd")
        published = published.reindex(keys)
        burden_b = cost_b / q10[:, None]
        gap = 0.0
        for s in PUBLISHED:
            j = STATES.index(s)
            mine = np.add.reduceat(burden_b[:, j], starts) / size
            ref = published["restated__p90_" + s].to_numpy(float)
            gap = max(gap, float(np.max(np.abs(mine - ref) / np.maximum(1e-12, np.abs(ref)))))
            count = np.add.reduceat((burden_b[:, j] >= TAU).astype(np.int64), starts)
            if not np.array_equal(count, published["restated__above10_" + s].to_numpy(np.int64)):
                raise ValueError(f"Baseline count differs from the restated run in {lad}, state {s}")
        info["baseline_max_relative_gap"] = gap
        if gap > 1e-8:
            raise ValueError(f"Baseline differs from the restated run in {lad}: {gap}")

        # Conversion order within the authority: one uniform draw per home, nested across shares.
        seed = int(hashlib.sha256(lad.encode()).hexdigest()[:12], 16)
        u = np.random.default_rng(seed).random(n)
        order = np.lexsort((u, ~eligible))
        group_code = np.select([eligible, gas_heated, system == "direct_or_other_electric", system == "storage"],
                               [0, 2, 3, 4], default=5)

        for share, spf in SCENARIOS:
            mask = np.zeros(n, bool)
            mask[order[:int(round(share * n_e))]] = True
            g1, e1, f1, cost_c, prob_c = conv[spf]
            cost = np.where(mask[:, None], cost_c, cost_b)
            prob = np.where(mask[:, None], prob_c, prob_b)
            burden = cost / q10[:, None]
            rec = {"lsoa21cd": keys, "scenario": name(share, spf), "share": share, "spf": spf,
                   "core_properties": size.astype(np.int32),
                   "gas_heated": np.add.reduceat(gas_heated.astype(np.int64), starts).astype(np.int32),
                   "gas_houses": np.add.reduceat(eligible.astype(np.int64), starts).astype(np.int32),
                   "converted": np.add.reduceat(mask.astype(np.int64), starts).astype(np.int32),
                   "burden_gas_s0": np.add.reduceat(np.where(mask, g1, g0) / q10, starts) / size,
                   "burden_electricity_s0": np.add.reduceat(np.where(mask, e1, e0) / q10, starts) / size,
                   "burden_fixed_s0": np.add.reduceat(np.where(mask, f1, f0) / q10, starts) / size}
            for j, s in enumerate(STATES):
                rec["p90_" + s] = np.add.reduceat(burden[:, j], starts) / size
                rec["above10_" + s] = np.add.reduceat((burden[:, j] >= TAU).astype(np.int64), starts).astype(np.int32)
                rec["mass_" + s] = np.add.reduceat(prob[:, j], starts)
            lsoa_rows.append(pd.DataFrame(rec))
            code = np.where(mask, 1, group_code)
            count = np.bincount(code, minlength=6)
            for j, s in enumerate(STATES):
                above = np.bincount(code, weights=(burden[:, j] >= TAU), minlength=6)
                mass = np.bincount(code, weights=prob[:, j], minlength=6)
                total = np.bincount(code, weights=cost[:, j], minlength=6)
                for k, label in enumerate(GROUPS):
                    tabs.append({"scenario": name(share, spf), "group": label, "state": s, "homes": int(count[k]),
                                 "above10": float(above[k]), "mass": float(mass[k]), "cost_sum": float(total[k])})

        # Effect of conversion on every gas-heated house, by efficiency band, tenure and floor area.
        band = core.current_energy_rating.astype("string").str.strip().str.upper()
        band_all = np.select([band.isin(["A", "B", "C"]), band.eq("D"), band.isin(["E", "F", "G"])], ["ABC", "D", "EFG"],
                             default="other")
        band = np.select([band.isin(["A", "B"]), band.eq("C"), band.eq("D"), band.isin(["E", "F", "G"])],
                         ["AB", "C", "D", "EFG"], default="other")
        floor = np.nan_to_num(core.total_floor_area.to_numpy(float), nan=80.0)
        area = np.select([floor < 60, floor < 90, floor < 120], ["lt60", "60to90", "90to120"], default="ge120")
        dims = {"all": np.full(n, "all"), "epc": band, "tenure": tenure, "floor_area": area}
        for spf in SPFS:
            _, _, _, cost_c, prob_c = conv[spf]
            for dim, labels in dims.items():
                for value in np.unique(labels[eligible]):
                    m = eligible & (labels == value)
                    cb, cc = cost_b[m], cost_c[m]
                    bb, bc = cb / q10[m, None], cc / q10[m, None]
                    for j, s in enumerate(STATES):
                        effects.append({"spf": spf, "dimension": dim, "value": value, "state": s, "homes": int(m.sum()),
                                        "base_cost_sum": float(cb[:, j].sum()), "conv_cost_sum": float(cc[:, j].sum()),
                                        "cheaper": int((cc[:, j] < cb[:, j]).sum()),
                                        "base_above10": int((bb[:, j] >= TAU).sum()), "conv_above10": int((bc[:, j] >= TAU).sum()),
                                        "crossing_up": int(((bb[:, j] < TAU) & (bc[:, j] >= TAU)).sum()),
                                        "crossing_down": int(((bb[:, j] >= TAU) & (bc[:, j] < TAU)).sum()),
                                        "base_mass": float(prob_b[m, j].sum()), "conv_mass": float(prob_c[m, j].sum())})

        # The stock that converts and the stock that stays on gas.
        for label, m in (("house_gas", eligible), ("flat_gas", gas_heated & ~eligible),
                         ("electric", carrier == "electricity")):
            stock.append({"group": label, "homes": int(m.sum()), "floor_area_sum": float(floor[m].sum()),
                          "income_p10_sum": float(q10[m].sum()), "cost_s0_sum": float(cost_b[m, 0].sum()),
                          "gas_cost_s0_sum": float(g0[m].sum()),
                          "owner_occupied": int((tenure[m] == "owner_occupied").sum()),
                          "private_rented": int((tenure[m] == "private_rented").sum()),
                          "social_rented": int((tenure[m] == "social_rented").sum()),
                          "band_abc": int((band_all[m] == "ABC").sum()), "band_d": int((band_all[m] == "D").sum()),
                          "band_efg": int((band_all[m] == "EFG").sum()),
                          "flat": int((ptype[m] == "flat").sum()), "maisonette": int((ptype[m] == "maisonette").sum()),
                          "house": int((ptype[m] == "house").sum()), "bungalow": int((ptype[m] == "bungalow").sum())})
    (pd.concat(lsoa_rows, ignore_index=True) if lsoa_rows else pd.DataFrame()).assign(ladcd=lad).to_parquet(
        out / "lsoas.parquet", index=False, compression="zstd")
    pd.DataFrame(tabs).assign(ladcd=lad).to_parquet(out / "tabulations.parquet", index=False)
    pd.DataFrame(effects).assign(ladcd=lad).to_parquet(out / "effects.parquet", index=False)
    pd.DataFrame(stock).assign(ladcd=lad).to_parquet(out / "stock.parquet", index=False)
    info["seconds"] = round(time.time() - start, 1)
    (out / "inventory.json").write_text(json.dumps(info))
    out.rename(final)
    print(json.dumps(info))


def publish(root):
    lads = lad_list(root)
    base = root / "intermediate" / TAG / "lads"
    missing = [lad for lad in lads if not (base / lad / "inventory.json").is_file()]
    if missing:
        raise ValueError(f"{len(missing)} authorities missing, e.g. {missing[:5]}")
    out = root / RESULT
    out.mkdir(parents=True, exist_ok=True)

    def collect(file):
        parts = [pd.read_parquet(base / lad / file) for lad in lads]
        return pd.concat([p for p in parts if len(p)], ignore_index=True)

    lsoa = collect("lsoas.parquet")
    tabs = collect("tabulations.parquet").drop(columns="ladcd").groupby(["scenario", "group", "state"], as_index=False).sum()
    effects = collect("effects.parquet").drop(columns="ladcd").groupby(["spf", "dimension", "value", "state"], as_index=False).sum()
    stock = collect("stock.parquet").drop(columns="ladcd").groupby("group", as_index=False).sum()
    inventories = [json.loads((base / lad / "inventory.json").read_text()) for lad in lads]
    core = int(lsoa.loc[lsoa.scenario.eq(name(0.0, CENTRAL)), "core_properties"].sum())
    reference = json.loads((root / "results/england-20260630-v1-restated/manifest.json").read_text())
    reach = {}
    for scenario, rows in lsoa.groupby("scenario"):
        reach[scenario] = {s: float(rows["above10_" + s].sum() / core) for s in STATES}
    check = max(abs(reach[name(0.0, CENTRAL)][s] - reference["reach"]["restated"][s]) for s in PUBLISHED)
    if core != reference["core"] or check > 1e-12:
        raise ValueError(f"Baseline does not reproduce the restated run ({core}, {check})")
    targets = {"neighbourhood-scenarios.parquet": lsoa, "national-tabulations.csv": tabs, "conversion-effects.csv": effects,
               "stock-groups.csv": stock}
    digests = {}
    for file, table in targets.items():
        path = out / file
        if file.endswith(".parquet"):
            table.to_parquet(path, index=False, compression="zstd")
        else:
            table.to_csv(path, index=False)
        digests[file] = hashlib.sha256(path.read_bytes()).hexdigest()
    eligible = sum(i.get("eligible", 0) for i in inventories)
    summary = {"authorities": len(lads), "core": core, "gas_heated": int(sum(i.get("gas_heated", 0) for i in inventories)),
               "gas_houses": int(eligible), "eta": ETA, "spf_central": CENTRAL, "spf": SPFS, "convertible": CONVERTIBLE,
               "mean_gas_kwh": sum(i.get("gas_kwh_sum", 0) for i in inventories) / eligible,
               "mean_gas_cost_s0": sum(i.get("gas_cost_sum", 0) for i in inventories) / eligible,
               "mean_gas_standing_s0": sum(i.get("gas_standing_sum", 0) for i in inventories) / eligible,
               "baseline_reach_gap": check,
               "baseline_max_relative_gap": max(i.get("baseline_max_relative_gap", 0) for i in inventories),
               "reach": reach, "seconds": sum(i.get("seconds", 0) for i in inventories), "sha256": digests}
    (out / "manifest.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["lad", "publish"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=int)
    parser.add_argument("--lad")
    args = parser.parse_args()
    if args.stage == "lad":
        analyse(args.root, args.lad or lad_list(args.root)[args.index])
    else:
        publish(args.root)
