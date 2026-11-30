"""Property-level restatement of the England baseline at 2021 (S0) tariffs, with income-position and uprating checks.

Runs on King's CREATE next to the England pipeline (code/extension.py, code/risk.py), one authority per call
('lad') and one national collation ('publish'). Only neighbourhood and national aggregates leave CREATE.

Three cost bases are carried for every core dwelling (gas and electricity only):

  primary   The published structural cost c0: the rating-method total energy cost at the fixed prices of the method's
            fuel-price table, split into gas and electricity parts by the published fuel weights. Reproduces the
            extension-v2 aggregates (checked for every neighbourhood).
  restated  c0 less the standing charges that the rating includes (gas where gas heats space or water; the extra
            off-peak charge where off-peak electricity heats space or water), with the energy of each fuel and end use
            repriced from the method's table prices to the regional April-September 2021 cap (S0). The rating's standing
            charges are replaced by their S0 values and stay fixed when unit rates change.
  unit      c0 split by the fuel weights, each part multiplied by its property-level unit-rate factor; standing charges
            stay embedded as in the primary basis. Direct property-level analogue of the one-factor approximation.

Price tables: SAP 2012 version 9.92 Table 12 (also used by RdSAP 2012 and, through its Table 32, by RdSAP 10) and SAP 10.2
(17-12-2021) Table 12. High-rate fractions: SAP Table 12a (space heating, other uses) and Table 13 (dual immersion,
110-litre cylinder). S0 off-peak rates follow the SAP 10.2 off-peak structure scaled so that the Economy 7 benchmark
(4,200 kWh, 58% day, Ofgem typical consumption values 2020) equals each region's 2021 multi-register cap.

    python restate.py lad --root $FUEL_RISK_ROOT --index 0..295
    python restate.py publish --root $FUEL_RISK_ROOT
"""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from extension import clean, component_map, core_panel, lad_list, price_terms, tariffs
from risk import fpar90, income_cdf

TAU = .10
TAG = "v1-restated"
RESULT = "results/england-20260630-v1-restated"
X = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c", "S6d", "S7", "gas_3x", "electricity_3x")
CRISIS = [X.index(s) for s in ("S1", "S2", "S3")]
UPRATE = (1.05, 1.10, 1.15, 1.20, 1.25)
RANK_STATES = ("S0", "S3", "S7", "gas_3x", "electricity_3x")
TAB_STATES = ("S0", "S3", "S6c", "S7", "gas_3x", "electricity_3x")
BASES = ("primary", "restated", "unit")
LINE = .6 * 30025.0  # official rule: 60% of the 2024 national median income after housing costs
LOW_BANDS = ("D", "E", "F", "G")
UNIT = "unit_rate_p_per_kwh_inc_vat"
STANDING = "standing_p_per_day_inc_vat"

# Rating-method fuel prices (p/kWh) and standing charges (GBP a year; off-peak values are extra to the standard tariff).
TABLES = {
    "sap2012": {"gas": 3.48, "std": 13.19, "7h": (15.29, 5.50), "10h": (14.68, 7.50), "18h": (13.67, 7.41), "24h": 6.61,
                "sc_gas": 120.0, "sc": {"7h": 24.0, "10h": 23.0, "18h": 40.0, "24h": 70.0}},
    "sap102": {"gas": 3.64, "std": 16.49, "7h": (19.60, 9.40), "10h": (20.54, 12.27), "18h": (17.41, 14.17), "24h": 14.04,
               "sc_gas": 92.0, "sc": {"7h": 7.0, "10h": 21.0, "18h": 26.0, "24h": 26.0}},
}
METHOD_TABLE = {"rdsap_2012_inferred": "sap2012", "sap_2012_inferred": "sap2012", "rdsap_10_inferred": "sap2012",
                "sap_10_inferred": "sap102"}
E7_DAY_SHARE = .58
E7_SAP102_BENCHMARK = E7_DAY_SHARE * 19.60 + (1 - E7_DAY_SHARE) * 9.40
HEAT_PHI = {"7h": {"storage": 0.0, "ashp": .9, "gshp": .7, "boiler": .9, "underfloor": .9, "direct": 1.0},
            "10h": {"storage": 0.0, "ashp": .6, "gshp": .6, "boiler": .5, "underfloor": .5, "direct": .5}}
LIGHT_PHI = {"7h": .9, "10h": .8}
T13_AREA = np.array([20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260], float)
T13 = {"7h": np.array([.11, .12, .15, .17, .18, .18, .18, .19, .19, .19, .19, .19, .19]),
       "10h": np.array([.05, .06, .08, .09, .10, .11, .11, .11, .11, .11, .11, .11, .11])}
FIELDS = ["certificate_number", "energy_tariff", "heating_cost_current", "hot_water_cost_current", "lighting_cost_current",
          "mainheat_description", "hotwater_description", "report_type"]
SYSTEM_WORDS = [("storage", "storage"), ("electricaire", "storage"), ("dry core", "storage"), ("heat pump", "hp"),
                ("pwmp gwres", "hp"), ("boiler", "boiler"), ("underfloor", "underfloor")]


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------

def certificate_fields(root, lad):
    """Tariff, end-use costs and descriptions of the latest certificate of every primary-window dwelling."""
    from housing import identity_history
    from six_area_required_cost.sap import infer_method_versions, load_method_registry
    work = root / "intermediate"
    aliases = json.loads((work / "geography/source-lads.json").read_text())[lad]
    files = sorted(p for code in aliases for p in (work / "certificates").glob(
        "[0-9][0-9][0-9][0-9]/local_authority=" + code + "/*.parquet"))
    selected, _ = identity_history(files, lad)
    selected = selected[selected.primary_property_id.notna()]
    parts = []
    for path in files:
        d = pq.ParquetFile(path).read(columns=FIELDS).to_pandas()
        d["certificate_number"] = d.certificate_number.str.strip()
        parts.append(d[d.certificate_number.isin(selected.index)])
    x = pd.concat(parts, ignore_index=True).join(selected[["primary_property_id", "effective_lodgement_date"]],
                                                 on="certificate_number", validate="one_to_one")
    registry = load_method_registry(root / "raw/context/required_cost_method_registry.csv")
    x[["method", "transition_flag"]] = infer_method_versions(x, registry).to_numpy()
    return x.drop(columns="certificate_number")


def first_system(desc):
    """Electric heating system named first in the main-heating description."""
    text = desc.fillna("").to_numpy(str)
    pos = np.full((len(text), len(SYSTEM_WORDS)), 10 ** 6)
    for k, (word, _) in enumerate(SYSTEM_WORDS):
        found = np.char.find(text, word)
        pos[:, k] = np.where(found >= 0, found, 10 ** 6)
    labels = np.array([label for _, label in SYSTEM_WORDS] + ["direct"])
    choice = np.where(pos.min(axis=1) < 10 ** 6, pos.argmin(axis=1), len(SYSTEM_WORDS))
    system = labels[choice]
    ground = np.char.find(text, "ground source") >= 0
    water = np.char.find(text, "water source") >= 0
    return np.where(system == "hp", np.where(ground | water, "gshp", "ashp"), system)


# ---------------------------------------------------------------------------------------------------------------------
# Restatement
# ---------------------------------------------------------------------------------------------------------------------

def restate(core, prices, multi):
    n = len(core)
    region = core.ofgem_region.to_numpy()
    table = core.method.map(METHOD_TABLE).to_numpy()
    if pd.isna(table).any():
        raise ValueError("Unmapped rating method")
    electric = core.canonical_price_carrier.eq("electricity").to_numpy()
    heat_desc = clean(core.mainheat_description).fillna("")
    hw_desc = clean(core.hotwater_description).fillna("")
    tariff = clean(core.energy_tariff).fillna("")
    a_heat, a_hw, a_light = (pd.to_numeric(core[c], errors="coerce").fillna(0).clip(lower=0).to_numpy(float)
                             for c in ("heating_cost_current", "hot_water_cost_current", "lighting_cost_current"))
    a_tot = a_heat + a_hw + a_light
    w_g = core.weight_mains_gas.to_numpy(float)
    w_e = core.weight_electricity.to_numpy(float)
    c0 = core.structural_required_cost_index_s0.to_numpy(float)
    tfa = np.nan_to_num(core.total_floor_area.to_numpy(float), nan=80.0)

    # Hot-water carrier, recovered from the published fuel weights.
    gas_without = np.where(~electric, a_heat, 0.0)
    target = w_g * a_tot
    hw_gas = (a_hw > 0) & (np.abs(target - (gas_without + a_hw)) < np.abs(target - gas_without))
    hw_elec = (a_hw > 0) & ~hw_gas
    with np.errstate(invalid="ignore", divide="ignore"):
        recon = (gas_without + np.where(hw_gas, a_hw, 0.0)) / a_tot
    weight_mismatch = int(np.nansum(np.abs(recon - w_g) > 1e-6))

    system = np.where(electric, first_system(heat_desc), "not_electric")
    storage = system == "storage"
    hw_offpeak_text = hw_desc.str.contains("off-peak").to_numpy()
    tclass = np.select([tariff.eq("off-peak 10 hour"), tariff.eq("off-peak 18 hour"), tariff.isin(["24 hour", "dual (24 hour)"]),
                        tariff.isin(["off-peak 7 hour", "dual"]), tariff.isin(["single", "standard tariff"])],
                       ["10h", "18h", "24h", "7h", "std"], default="unknown")
    recorded_unknown = tclass == "unknown"
    # RdSAP default for an unknown meter: dual where storage heaters or an off-peak immersion are present.
    tclass = np.where(recorded_unknown, np.where(storage | (hw_elec & hw_offpeak_text), "7h", "std"), tclass)

    lam = pd.Series(region).map(multi.set_index("ofgem_region").multi_unit_p_per_kwh_inc_vat).to_numpy(float) / E7_SAP102_BENCHMARK
    extra_s0 = pd.Series(region).map((multi.set_index("ofgem_region").multi_standing_p_per_day_inc_vat
                                      - multi.set_index("ofgem_region").single_standing_p_per_day_inc_vat).clip(lower=0)).to_numpy(float)
    if np.isnan(lam).any():
        raise ValueError("Region without a multi-register cap")

    def s0(fuel, column):
        return prices.loc[("S0", fuel), column].reindex(region).to_numpy(float)

    single_s0, gas_s0, gas_sc_s0 = s0("electricity", UNIT), s0("gas", UNIT), s0("gas", STANDING)

    ratio_heat = np.full(n, np.nan)
    ratio_hw = np.full(n, np.nan)
    ratio_light = np.full(n, np.nan)
    price_heat = np.full(n, np.nan)  # rating-method price of each electric end use (p/kWh), for modelled kWh
    price_hw = np.full(n, np.nan)
    price_light = np.full(n, np.nan)
    sap_gas = np.empty(n)
    sc_t = np.zeros(n)
    hw_main = hw_desc.str.contains("from main system").to_numpy()
    hw_hp_only = hw_desc.str.contains("heat pump for water heating only").to_numpy()
    hw_hp = hw_desc.str.contains("heat pump").to_numpy() & ~hw_hp_only
    for name, t in TABLES.items():
        m_t = table == name
        sap_gas[m_t] = t["gas"]
        std = m_t & (tclass == "std")
        for arr in (ratio_heat, ratio_hw, ratio_light):
            arr[std] = single_s0[std] / t["std"]
        for arr in (price_heat, price_hw, price_light):
            arr[std] = t["std"]
        for tc in ("7h", "10h", "18h"):
            m = m_t & (tclass == tc)
            if not m.any():
                continue
            frac = "7h" if tc == "7h" else "10h"
            hi_t, lo_t = t[tc]
            hi_0, lo_0 = lam[m] * TABLES["sap102"][tc][0], lam[m] * TABLES["sap102"][tc][1]
            sysm = system[m]
            phi_heat = np.array([HEAT_PHI[frac].get(s, 1.0) for s in sysm])
            t13 = np.interp(tfa[m], T13_AREA, T13[frac])
            phi_main = np.select([np.isin(sysm, ["ashp", "gshp"]), np.isin(sysm, ["boiler", "underfloor"]), sysm == "storage"],
                                 [.7, .9 if frac == "7h" else .5, t13], default=1.0)
            phi_hw = np.select([hw_offpeak_text[m] | hw_hp_only[m], hw_main[m], hw_hp[m]], [t13, phi_main, .7], default=1.0)
            phi_light = LIGHT_PHI[frac]

            def ratio(phi):
                return (phi * hi_0 + (1 - phi) * lo_0) / (phi * hi_t + (1 - phi) * lo_t)

            def sap_price(phi):
                return phi * hi_t + (1 - phi) * lo_t + np.zeros(int(m.sum()))

            ratio_heat[m], ratio_hw[m], ratio_light[m] = ratio(phi_heat), ratio(phi_hw), ratio(phi_light)
            price_heat[m], price_hw[m], price_light[m] = sap_price(phi_heat), sap_price(phi_hw), sap_price(phi_light)
        m = m_t & (tclass == "24h")
        ratio_heat[m] = lam[m] * TABLES["sap102"]["24h"] / t["24h"]
        ratio_hw[m] = ratio_heat[m]
        ratio_light[m] = single_s0[m] / t["std"]
        price_heat[m], price_hw[m], price_light[m] = t["24h"], t["24h"], t["std"]
    if np.isnan(ratio_light).any():
        raise ValueError("Electricity price ratio not assigned")
    k_g = gas_s0 / sap_gas
    num = np.where(electric, a_heat * ratio_heat, 0.0) + np.where(hw_elec, a_hw * ratio_hw, 0.0) + a_light * ratio_light
    den = np.where(electric, a_heat, 0.0) + np.where(hw_elec, a_hw, 0.0) + a_light
    k_e = np.where(den > 0, num / np.where(den > 0, den, 1.0), ratio_light)
    inv_price = (np.where(electric, a_heat / price_heat, 0.0) + np.where(hw_elec, a_hw / price_hw, 0.0) + a_light / price_light)
    inv_price = np.where(den > 0, inv_price / np.where(den > 0, den, 1.0), 1.0 / price_light)

    gas_used = core.gas_meter_exposure_flag.to_numpy(bool)
    offpeak = np.isin(tclass, ["7h", "10h", "18h", "24h"])
    offpeak_used = offpeak & (electric | (hw_elec & (hw_offpeak_text | (tclass == "24h") | hw_main)))
    for name, t in TABLES.items():
        m_t = table == name
        sc_t[m_t] += gas_used[m_t] * t["sc_gas"]
        for tc, value in t["sc"].items():
            m = m_t & offpeak_used & (tclass == tc)
            sc_t[m] += value
    sc_s0 = 3.65 * (gas_used * gas_sc_s0 + offpeak_used * extra_s0)
    energy = np.maximum(0.0, c0 - sc_t)
    bases = {"primary": (c0 * w_g, c0 * w_e, np.zeros(n)),
             "restated": (energy * w_g * k_g, energy * w_e * k_e, sc_s0),
             "unit": (c0 * w_g * k_g, c0 * w_e * k_e, np.zeros(n))}
    # Modelled annual kWh behind the rating cost (energy part only): gas at the method's gas price, electricity at the
    # end-use-weighted method price.
    kwh = pd.DataFrame({"kwh_gas": energy * w_g * 100 / sap_gas, "kwh_electricity": energy * w_e * 100 * inv_price,
                        "gas_meter": gas_used, "electric_heating": electric})
    info = pd.DataFrame({"table": table, "tariff_class": tclass, "recorded_unknown": recorded_unknown, "system": system,
                         "carrier": np.where(electric, "electricity", "mains_gas"), "k_g": k_g, "k_e": k_e, "sc_t": sc_t,
                         "sc_s0": sc_s0, "c0": c0, "c0_restated": sum(bases["restated"]), "c0_unit": sum(bases["unit"]),
                         "sc_exceeds_c0": c0 < sc_t, "storage_single": storage & (tclass == "std"), "hw_gas": hw_gas})
    return bases, info, weight_mismatch, kwh


def state_costs(g, e, f, terms):
    out = np.empty((len(g), len(X)))
    for j, s in enumerate(X):
        if s == "S0":
            v = g + e + f
        elif s == "gas_3x":
            v = 3 * g + e + f
        elif s == "electricity_3x":
            v = g + 3 * e + f
        else:
            mg, me, fees = terms[s]
            v = g * mg + e * me + f + fees
        out[:, j] = np.maximum(0.0, v)
    return out


def income_quantiles(q, components, start):
    lo = np.full(len(q), np.log(start) - 12.0)
    hi = np.full(len(q), np.log(start) + 12.0)
    for _ in range(70):
        mid = .5 * (lo + hi)
        below = income_cdf(np.exp(mid), components) < q
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return np.exp(.5 * (lo + hi))


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1: one authority
# ---------------------------------------------------------------------------------------------------------------------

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
    coverage = panel.loc[panel.primary_property_id.notna() & panel.lsoa21cd.isin(groups)].reset_index(drop=True)
    core = coverage.loc[coverage.core_scenario_eligible].reset_index(drop=True)
    info = {"lad": lad, "core": len(core), "coverage": len(coverage)}
    rows, tabs, diag = [], [], []
    if len(core):
        fields = certificate_fields(root, lad)
        core = core.merge(fields, on="primary_property_id", how="left", validate="one_to_one")
        if core.method.isna().any():
            raise ValueError("Certificate fields did not rejoin every core dwelling in " + lad)
        bases, pinfo, mismatch, kwh = restate(core, prices, multi)
        info["weight_mismatch"] = mismatch
        terms = price_terms(core, prices)
        q10 = core.lsoa21cd.map(scope.income_p10).to_numpy(float)
        values = {b: state_costs(*bases[b], terms) for b in BASES}
        # The primary basis must reproduce the published extension-v2 neighbourhood aggregates.
        index = core.groupby("lsoa21cd", sort=False).indices
        frame = {"lsoa21cd": [], "core_properties": []}
        cols = {}
        for key, idx in index.items():
            comp = groups[key]
            frame["lsoa21cd"].append(key)
            frame["core_properties"].append(len(idx))
            ql = q10[idx[0]]
            quant = None
            for b in BASES:
                v = values[b][idx]
                g, e, f = (arr[idx] for arr in bases[b])
                burden = v / ql
                rec = {"burden_gas_s0": np.mean(g / ql), "burden_electricity_s0": np.mean(e / ql), "burden_fixed_s0": np.mean(f / ql),
                       "fpar90": float(np.mean(fpar90(v[:, CRISIS], ql, comp)))}
                mass = income_cdf(v / TAU, comp).sum(axis=0)
                for j, s in enumerate(X):
                    rec["p90_" + s] = float(burden[:, j].mean())
                    rec["mass_" + s] = float(mass[j])
                    rec["above10_" + s] = int(np.count_nonzero(burden[:, j] >= TAU))
                j7 = X.index("S7")
                for u in UPRATE:
                    tag = f"{int(round(u * 100))}"
                    rec["above10_S7_u" + tag] = int(np.count_nonzero(burden[:, j7] / u >= TAU))
                    rec["mass_S7_u" + tag] = float(income_cdf(v[:, j7] / (TAU * u), comp).sum())
                if b != "unit":
                    if quant is None:
                        quant = income_quantiles((np.arange(len(idx)) + .5) / len(idx), comp, ql)
                    order = np.argsort(v[:, 0], kind="stable")
                    matched = np.empty(len(idx))
                    anti = np.empty(len(idx))
                    matched[order] = quant
                    anti[order] = quant[::-1]
                    for s in RANK_STATES:
                        j = X.index(s)
                        rec["rm_mean_" + s] = float(np.mean(v[:, j] / matched))
                        rec["rm_above10_" + s] = int(np.count_nonzero(v[:, j] / matched >= TAU))
                        rec["am_mean_" + s] = float(np.mean(v[:, j] / anti))
                        rec["am_above10_" + s] = int(np.count_nonzero(v[:, j] / anti >= TAU))
                for name, value in rec.items():
                    cols.setdefault(b + "__" + name, []).append(value)
        lsoa = pd.DataFrame({**frame, **cols}).set_index("lsoa21cd")
        k = kwh.assign(lsoa21cd=core.lsoa21cd.to_numpy(),
                       kwh_gas_metered_homes=np.where(kwh.gas_meter, kwh.kwh_gas, 0.0),
                       kwh_electricity_electric_homes=np.where(kwh.electric_heating, kwh.kwh_electricity, 0.0))
        lsoa = lsoa.join(k.groupby("lsoa21cd").agg(model_gas_meters=("gas_meter", "sum"), model_kwh_gas_sum=("kwh_gas_metered_homes", "sum"),
                                                   model_kwh_electricity_sum=("kwh_electricity", "sum"),
                                                   model_electric_homes=("electric_heating", "sum"),
                                                   model_kwh_electricity_electric_sum=("kwh_electricity_electric_homes", "sum")))
        published =pd.read_parquet(root / "intermediate/extension-v2/lads" / lad / "lsoas.parquet").set_index("lsoa21cd")
        both = lsoa.index
        checks = {}
        for col in ("p90_S0", "p90_S3", "p90_S7", "p90_gas_3x", "p90_electricity_3x", "mass_S7", "above10_S7", "above10_S0",
                    "fpar90", "burden_gas_s0", "burden_electricity_s0"):
            a = lsoa.loc[both, "primary__" + col].to_numpy(float)
            p = published.loc[both, col].to_numpy(float)
            checks[col] = float(np.max(np.abs(a - p) / np.maximum(1e-12, np.abs(p)))) if len(a) else 0.0
        info["primary_max_relative_gap"] = checks
        if max(checks.values()) > 1e-8:
            raise ValueError("Primary basis does not reproduce extension-v2 in " + lad + ": " + json.dumps(checks))

        # National tabulations by fuel, electric system and tariff class.
        sys_tab = np.where(pinfo.carrier.eq("electricity"),
                           np.where(clean(core.mainheat_description).fillna("").str.contains("heat pump|pwmp gwres"), "heat_pump",
                                    np.where(clean(core.mainheat_description).fillna("").str.contains("storage"), "storage",
                                             "direct_or_other")), "not_electric")
        dims = {"price_carrier": pinfo.carrier.to_numpy(), "electric_system": sys_tab,
                "tariff_class": (pinfo.carrier + "|" + pinfo.tariff_class).to_numpy()}
        for b in BASES:
            v = values[b]
            burden = v / q10[:, None]
            prob = np.empty((len(core), len(TAB_STATES)))
            jj = [X.index(s) for s in TAB_STATES]
            for key, idx in index.items():
                prob[idx] = income_cdf(v[idx][:, jj] / TAU, groups[key])
            for dim, labels in dims.items():
                for value in np.unique(labels):
                    m = labels == value
                    rec = {"properties": int(m.sum()), "cost_s0_sum": float(v[m, 0].sum())}
                    for k, s in enumerate(TAB_STATES):
                        rec["above10_" + s] = int(np.count_nonzero(burden[m, X.index(s)] >= TAU))
                        rec["mass_" + s] = float(prob[m, k].sum())
                    rec["above10_S7_u110"] = int(np.count_nonzero(burden[m, X.index("S7")] / 1.10 >= TAU))
                    rec["above10_S7_u120"] = int(np.count_nonzero(burden[m, X.index("S7")] / 1.20 >= TAU))
                    for metric, number in rec.items():
                        tabs.append({"basis": b, "dimension": dim, "value": value, "metric": metric, "number": number})
        g = pinfo.groupby(["table", "tariff_class", "carrier", "system"])
        d = g.agg(n=("k_g", "size"), k_g_sum=("k_g", "sum"), k_e_sum=("k_e", "sum"), sc_t_sum=("sc_t", "sum"), sc_s0_sum=("sc_s0", "sum"),
                  c0_sum=("c0", "sum"), c0_restated_sum=("c0_restated", "sum"), c0_unit_sum=("c0_unit", "sum"),
                  sc_exceeds_c0=("sc_exceeds_c0", "sum"), storage_single=("storage_single", "sum"),
                  recorded_unknown=("recorded_unknown", "sum"), hw_gas=("hw_gas", "sum")).reset_index()
        diag.append(d)
        rows.append(lsoa)

    # Official low-income, low-efficiency rule on the same costs (coverage properties; restated cost for core dwellings).
    band = coverage.current_energy_rating.astype("string").str.strip().str.upper()
    low = band.isin(LOW_BANDS).to_numpy()
    cost_p = coverage.structural_required_cost_index_s0.to_numpy(float)
    cost_r = cost_p.copy()
    if len(core):
        restated_s0 = pd.Series(values["restated"][:, 0], index=core.primary_property_id.to_numpy())
        pos = coverage.primary_property_id.map(restated_s0)
        cost_r = np.where(pos.notna(), pos.to_numpy(float), cost_p)
    usable = band.isin(list("ABCDEFG")).to_numpy() & np.isfinite(cost_p) & (cost_p >= 0)
    rule = []
    for key, idx in coverage.groupby("lsoa21cd", sort=False).indices.items():
        idx = idx[usable[idx]]
        if len(idx):
            rule.append({"lsoa21cd": key, "rule_properties": len(idx), "rule_low_band_share": low[idx].mean(),
                         "primary__rule_rate": float((low[idx] * income_cdf(LINE + cost_p[idx], groups[key])).mean()),
                         "restated__rule_rate": float((low[idx] * income_cdf(LINE + cost_r[idx], groups[key])).mean())})
    rule = pd.DataFrame(rule).set_index("lsoa21cd") if rule else pd.DataFrame(columns=["rule_properties"])
    lsoa = rows[0].join(rule, how="outer") if rows else rule
    lsoa = lsoa.reset_index().rename(columns={"index": "lsoa21cd"})
    lsoa.insert(1, "ladcd", lad)
    lsoa.to_parquet(out / "lsoas.parquet", index=False)
    pd.DataFrame(tabs).assign(ladcd=lad).to_parquet(out / "tabulations.parquet", index=False)
    (pd.concat(diag, ignore_index=True) if diag else pd.DataFrame()).assign(ladcd=lad).to_parquet(out / "diagnostics.parquet", index=False)
    info["seconds"] = round(time.time() - start, 1)
    (out / "inventory.json").write_text(json.dumps(info))
    out.rename(final)
    print(json.dumps(info))


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2: national collation
# ---------------------------------------------------------------------------------------------------------------------

def publish(root):
    lads = lad_list(root)
    base = root / "intermediate" / TAG / "lads"
    missing = [lad for lad in lads if not (base / lad / "inventory.json").is_file()]
    if missing:
        raise ValueError(f"{len(missing)} authorities missing, e.g. {missing[:5]}")
    out = root / RESULT
    out.mkdir(parents=True, exist_ok=True)
    lsoa = pd.concat([pd.read_parquet(base / lad / "lsoas.parquet") for lad in lads], ignore_index=True)
    if not lsoa.lsoa21cd.is_unique:
        raise ValueError("Neighbourhood in more than one authority")
    tabs = pd.concat([pd.read_parquet(base / lad / "tabulations.parquet") for lad in lads], ignore_index=True)
    tabs = tabs.groupby(["basis", "dimension", "value", "metric"], as_index=False).number.sum()
    diag = pd.concat([pd.read_parquet(base / lad / "diagnostics.parquet") for lad in lads], ignore_index=True)
    diag = diag.drop(columns="ladcd").groupby(["table", "tariff_class", "carrier", "system"], as_index=False).sum()
    inventories = [json.loads((base / lad / "inventory.json").read_text()) for lad in lads]
    official = pd.read_parquet(root / "results/england-20260630-official-rule/neighbourhood-official-rule.parquet").set_index("lsoa21cd")
    both = lsoa.dropna(subset=["primary__rule_rate"]).set_index("lsoa21cd")
    rule_gap = float((both.primary__rule_rate - official.rule_rate.reindex(both.index)).abs().max())
    if rule_gap > 1e-10 or len(both) != len(official):
        raise ValueError(f"Official rule not reproduced (gap {rule_gap}, {len(both)} vs {len(official)})")
    targets = {"neighbourhood-restated.parquet": lsoa, "national-tabulations.csv": tabs, "diagnostics.csv": diag}
    digests = {}
    for name, table in targets.items():
        path = out / name
        if name.endswith(".parquet"):
            table.to_parquet(path, index=False, compression="zstd")
        else:
            table.to_csv(path, index=False)
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    core = int(lsoa.core_properties.fillna(0).sum())
    summary = {"authorities": len(lads), "neighbourhoods": int(lsoa.core_properties.fillna(0).gt(0).sum()), "core": core,
               "max_primary_gap": max(max(i.get("primary_max_relative_gap", {"x": 0}).values()) for i in inventories),
               "weight_mismatch": int(sum(i.get("weight_mismatch", 0) for i in inventories)), "official_rule_gap": rule_gap,
               "reach": {b: {s: float(lsoa[f"{b}__above10_{s}"].sum() / core) for s in X} for b in BASES},
               "reach_S7_uprated": {b: {u: float(lsoa[f"{b}__above10_S7_u{u}"].sum() / core) for u in ("105", "110", "115", "120", "125")}
                                    for b in BASES},
               "seconds": sum(i.get("seconds", 0) for i in inventories), "sha256": digests,
               "price_tables": TABLES, "e7_day_share": E7_DAY_SHARE}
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
