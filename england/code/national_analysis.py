"""Local, aggregate-only analysis for the England manuscript.

Reads the verified neighbourhood aggregates retrieved from CREATE (and the extension aggregates
when present), attaches public geography and official statistics, and derives the quantities that
the manuscript reports at neighbourhood, authority and regional scale. No dwelling-level data are
read here.
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(os.environ.get("FUEL_RISK_ANALYSIS_ROOT", Path(__file__).resolve().parents[2]))
PUBLIC_DATA = None if "FUEL_RISK_ANALYSIS_ROOT" in os.environ else Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(REPO / ("code/upstream/scripts" if PUBLIC_DATA else "scripts")))

RESULTS = Path(os.environ.get("FUEL_RISK_RESULTS", REPO / "outputs/england_20260630"))
EXTENSION = Path(os.environ.get("FUEL_RISK_EXTENSION", REPO / "outputs/england_20260630_extension_v2"))
DERIVED = Path(os.environ.get("FUEL_RISK_DERIVED", REPO / "outputs/england_20260630_derived"))
OFFICIAL_RULE = Path(os.environ.get("FUEL_RISK_OFFICIAL_RULE", REPO / "outputs/england_20260630_official_rule"))
FUEL_POVERTY = REPO / "data/fuel-poverty-sub-regional-2026-2024-data-tables.xlsx"
LOOKUP = REPO / "data/PCD_OA21_LSOA21_MSOA21_LAD_FEB25_UK_LU.csv"
BOUNDARIES = REPO / "data/spatial/ons_lsoa_2021_bgc_v5/LSOA_2021_EW_BGC_V5.gpkg"
PRICE_SPINE = REPO / "outputs/six_area_price_spine_v2/run_20260907_01/analytical/regional_price_spine.csv"
PRICE_SUPPLEMENT = REPO / "outputs/england_price_update_20261125/regional_price_spine_supplement.csv"

if PUBLIC_DATA:
    RESULTS, EXTENSION = PUBLIC_DATA / "primary", PUBLIC_DATA / "extension"
    DERIVED, OFFICIAL_RULE = PUBLIC_DATA / "derived", PUBLIC_DATA / "official_rule"
    BOUNDARIES = REPO / "data/geography/study_lsoa.gpkg"
    PRICE_SPINE = REPO / "data/analysis/dynamic/regional_price_spine.csv"
    PRICE_SUPPLEMENT = PUBLIC_DATA / "tariffs/regional_price_spine_supplement.csv"

SIX = {"E06000023": "Bristol", "E08000003": "Manchester", "E08000012": "Liverpool",
       "E08000025": "Birmingham", "E08000029": "Solihull", "E09000033": "Westminster"}
REGIONS = ["North East", "North West", "Yorkshire and The Humber", "East Midlands", "West Midlands",
           "East of England", "London", "South East", "South West"]
REGION_SHORT = {"North East": "North East", "North West": "North West", "Yorkshire and The Humber": "Yorkshire & Humber",
                "East Midlands": "East Midlands", "West Midlands": "West Midlands", "East of England": "East of England",
                "London": "London", "South East": "South East", "South West": "South West"}
STATES = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c", "gas_3x", "electricity_3x")
SEED = 20260804
PERMUTATIONS = 999


def _msoa_lookup() -> pd.Series:
    cache = DERIVED / "lsoa-msoa-lookup.csv"
    if cache.is_file():
        return pd.read_csv(cache).set_index("lsoa21cd").msoa21cd
    parts = [chunk.dropna().drop_duplicates() for chunk in pd.read_csv(
        LOOKUP, usecols=["lsoa21cd", "msoa21cd"], dtype="string", chunksize=400000, encoding="latin1")]
    table = pd.concat(parts).drop_duplicates()
    table = table[table.lsoa21cd.str.startswith("E01")]
    if not table.lsoa21cd.is_unique:
        raise ValueError("An LSOA maps to more than one MSOA")
    DERIVED.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, index=False)
    return table.set_index("lsoa21cd").msoa21cd


@lru_cache(maxsize=1)
def neighbourhoods() -> pd.DataFrame:
    """All 33,755 official neighbourhoods with classes, local cut-offs and the visibility gap."""
    frame = pd.read_parquet(RESULTS / "neighbourhood-aggregates.parquet")
    columns = ["lsoa21cd", "region", "fuel_poverty_households", "fuel_poverty_households_in_fuel_poverty"]
    if PUBLIC_DATA:
        official = pd.read_csv(DERIVED / "official-rule-neighbourhoods.csv", usecols=columns)
    else:
        from six_area_income_context.inputs import load_official_fuel_poverty
        official = load_official_fuel_poverty(FUEL_POVERTY).rename(columns={"fuel_poverty_region": "region"})
        frame["msoa21cd"] = frame.lsoa21cd.map(_msoa_lookup())
        if frame.msoa21cd.isna().any():
            raise ValueError("Incomplete MSOA lookup")
    frame = frame.merge(official[columns], on="lsoa21cd", validate="one_to_one")
    if frame.region.isna().any() or len(frame) != 33755:
        raise ValueError("Incomplete neighbourhood frame")
    extension = EXTENSION / "neighbourhood-extension.parquet"
    if extension.is_file():
        extra = pd.read_parquet(extension)
        keep = [c for c in extra.columns if c not in frame.columns or c == "lsoa21cd"]
        frame = frame.merge(extra[keep], on="lsoa21cd", how="left", validate="one_to_one")
    for flag in ("reference_high", "reference_hidden", "gas_3x_hidden", "electricity_3x_hidden",
                 "gas_3x_entering", "electricity_3x_entering"):
        frame[flag] = frame[flag].fillna(False).astype(bool)
    a = frame.assessable
    grouped = frame[a].groupby("ladcd")
    for column, name in (("fpar90", "cut_exposure"), ("official_fuel_poverty_rate", "cut_official"),
                         ("p90_gas_3x", "cut_gas_3x"), ("p90_electricity_3x", "cut_electricity_3x")):
        frame[name] = grouped[column].transform("quantile", q=.75)
    frame["official_high"] = a & frame.official_fuel_poverty_rate.ge(frame.cut_official)
    frame["visible"] = frame.reference_high & frame.official_high
    frame["mirror"] = a & frame.official_high & ~frame.reference_high
    frame["comparison"] = a & ~frame.official_high & ~frame.reference_high
    frame["group"] = np.select([~a, frame.reference_hidden, frame.visible, frame.mirror],
                               ["not_assessable", "hidden", "visible", "mirror"], default="comparison")
    # Robust within-authority standardisation of log exposure and of the official rate.
    log_r = np.log1p(frame.fpar90.where(a))
    f = frame.official_fuel_poverty_rate.where(a)
    def robust(values):
        g = values.groupby(frame.ladcd)
        return (values - g.transform("median")) / (g.transform("quantile", q=.75) - g.transform("quantile", q=.25))
    frame["z_exposure"], frame["z_official"] = robust(log_r), robust(f)
    frame["gap"] = frame.z_exposure - frame.z_official
    for state in ("gas_3x", "electricity_3x"):
        hidden, reference = frame[state + "_hidden"], frame.reference_hidden
        frame[state + "_membership"] = np.select(
            [~a, hidden & reference, hidden & ~reference, reference & ~hidden, frame.official_high],
            ["not_assessable", "retained", "entering", "exiting", "official_high"], default="below_both")
    frame["support"] = np.select([~a, frame.core_share_of_coverage.ge(.8)], ["not_assessable", "high"], default="bounded")
    return frame


def authorities(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = neighbourhoods() if frame is None else frame
    a = frame[frame.assessable]
    rows = []
    for (lad, name, region), g in a.groupby(["ladcd", "ladnm", "region"]):
        high, hidden = int(g.reference_high.sum()), int(g.reference_hidden.sum())
        n, r, h = len(g), int(g.reference_high.sum()), int(g.official_high.sum())
        both = int(g.visible.sum())
        expected_agree = (r * h + (n - r) * (n - h)) / n ** 2
        observed_agree = (both + int((~g.reference_high & ~g.official_high).sum())) / n
        rows.append({"ladcd": lad, "ladnm": name, "region": region, "assessable": n, "high": high, "hidden": hidden,
                     "visible": both, "official_high": h, "expected_overlap": r * h / n,
                     "kappa": (observed_agree - expected_agree) / (1 - expected_agree) if expected_agree < 1 else np.nan,
                     "hidden_share": hidden / high if high else np.nan,
                     "official_rate": g.fuel_poverty_households_in_fuel_poverty.sum() / g.fuel_poverty_households.sum(),
                     "official_iqr": g.official_fuel_poverty_rate.quantile(.75) - g.official_fuel_poverty_rate.quantile(.25),
                     "official_cut": g.cut_official.iloc[0], "exposure_cut": g.cut_exposure.iloc[0],
                     "income_p10_mean": g.income_p10.mean(), "core_properties": int(g.core_properties.sum()),
                     "electric_heating_share": float(np.average(g.electric_heating_share, weights=g.core_properties)),
                     "flat_share": float(np.average(g.flat_share, weights=g.core_properties)),
                     "electricity_3x_hidden": int(g.electricity_3x_hidden.sum()),
                     "electricity_3x_entering": int(g.electricity_3x_entering.sum()),
                     "gas_3x_hidden": int(g.gas_3x_hidden.sum()), "gas_3x_entering": int(g.gas_3x_entering.sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Official fuel-poverty rule applied to the exposure inputs (Supplementary Fig. S5)
# ---------------------------------------------------------------------------------------------

def pooled_kappa(a: pd.DataFrame, first: str, second: str) -> float:
    """Cohen's kappa of two local upper-quarter classes, with agreement expected within each authority."""
    observed = expected = 0.0
    for _, g in a.groupby("ladcd"):
        n, r, h = len(g), g[first].sum(), g[second].sum()
        observed += (g[first] & g[second]).sum() + (~g[first] & ~g[second]).sum()
        expected += (r * h + (n - r) * (n - h)) / n
    return float((observed - expected) / (len(a) - expected))


def authority_rule_rates(table: pd.DataFrame) -> pd.DataFrame:
    """Official and rule-based rates of each authority, weighting neighbourhoods by official household counts."""
    have = table[table.rule_rate.notna()]
    households = have.fuel_poverty_households.groupby(have.ladcd).sum()
    return pd.DataFrame({"official": have.fuel_poverty_households_in_fuel_poverty.groupby(have.ladcd).sum() / households,
                         "rule": (have.rule_rate * have.fuel_poverty_households).groupby(have.ladcd).sum() / households})


@lru_cache(maxsize=1)
def official_rule() -> tuple[pd.DataFrame, dict]:
    """Neighbourhood rates from `official_rule.py` beside the official 2024 rates, with summary numbers.

    The rule rate is the mean over coverage properties of I(EPC band D-G) * F_l(line + required cost at S0).
    England and authority rates weight neighbourhoods by the official household counts.
    """
    from scipy.stats import pearsonr, spearmanr
    frame = neighbourhoods()
    rule = pd.read_parquet(OFFICIAL_RULE / "neighbourhood-official-rule.parquet")
    manifest = json.loads((OFFICIAL_RULE / "manifest.json").read_text())
    columns = ["lsoa21cd", "ladcd", "ladnm", "region", "assessable", "reference_high", "official_high", "official_fuel_poverty_rate",
               "fuel_poverty_households", "fuel_poverty_households_in_fuel_poverty"]
    table = frame[columns].merge(rule.rename(columns={"ladcd": "rule_ladcd"}), on="lsoa21cd", how="left", validate="one_to_one")
    have = table[table.rule_rate.notna()]
    if not have.ladcd.eq(have.rule_ladcd).all() or len(have) != len(rule) or table.loc[table.assessable, "rule_rate"].isna().any():
        raise ValueError("Official-rule aggregates do not match the neighbourhood frame")
    table = table.drop(columns="rule_ladcd")
    a = table.assessable
    table["rule_high"] = a & table.rule_rate.ge(table[a].groupby("ladcd").rule_rate.transform("quantile", q=.75))
    households = have.fuel_poverty_households
    lad = authority_rule_rates(table)
    assessable = table[a]
    hidden = assessable.reference_high & ~assessable.rule_high
    numbers = {"median_income": manifest["median_income"], "income_line": manifest["income_line"],
               "neighbourhoods": len(have), "properties": int(have.rule_properties.sum()),
               "low_band_share": manifest["low_band_share"],
               "rule_rate": float(np.average(have.rule_rate, weights=households)),
               "official_rate": float(frame.fuel_poverty_households_in_fuel_poverty.sum() / frame.fuel_poverty_households.sum()),
               "pearson": float(pearsonr(have.rule_rate, have.official_fuel_poverty_rate)[0]),
               "spearman": float(spearmanr(have.rule_rate, have.official_fuel_poverty_rate)[0]),
               "authorities": len(lad), "authority_pearson": float(pearsonr(lad.rule, lad.official)[0]),
               "authority_mean_absolute_difference": float((lad.rule - lad.official).abs().mean()),
               "rule_hidden": int(hidden.sum()), "rule_hidden_share": float(hidden.sum() / assessable.reference_high.sum()),
               "kappa_exposure_rule": pooled_kappa(assessable, "reference_high", "rule_high"),
               "kappa_exposure_official": pooled_kappa(assessable, "reference_high", "official_high")}
    return table, numbers


# ---------------------------------------------------------------------------------------------
# Reordering of local exposure in housing systems with different heating mixes (Fig. 7b)
# ---------------------------------------------------------------------------------------------

# Share of homes with electric main heating, one cited national statistic per system (sources in the Fig. 7 caption).
NATIONAL_ELECTRIC_HEATING = [("Germany", 6.5), ("Netherlands", 6.7), ("England", 9.0), ("France", 36.0),
                             ("United States", 42.0), ("Norway", 73.0)]
REORDER_STATES = {"gas": "gas_3x", "electricity": "electricity_3x", "current": "S7"}
SYSTEM_MINIMUM = 20                                   # assessable neighbourhoods needed to rank within an authority
SYSTEM_DRAWS = 1000
# Assembled-system cases: authority quantiles of (concentration of electric heating, spread of baseline burden).
# Reordering rises with concentration and falls with spread, so "low" and "high" bound the range of both conditions.
SYSTEM_CASES = {"median": (.50, .50), "low": (.05, .95), "high": (.95, .05), "dispersed": (.05, .50),
                "concentrated": (.95, .50), "narrow": (.50, .05), "wide": (.50, .95)}


def quarter_replaced(base: np.ndarray, stress: np.ndarray) -> float:
    """Share of the most exposed quarter under a stress that lies outside the most exposed quarter at baseline."""
    k = int(np.ceil(len(base) / 4))
    before = np.argsort(-base, kind="stable")[:k]
    after = np.argsort(-stress, kind="stable")[:k]
    return 1 - len(np.intersect1d(before, after)) / k


def authority_reordering(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each authority as a housing system: heating mix, its concentration, spread of baseline burden and reordering."""
    frame = neighbourhoods() if frame is None else frame
    rows = []
    for (lad, name, region), g in frame[frame.assessable].groupby(["ladcd", "ladnm", "region"]):
        if len(g) < SYSTEM_MINIMUM:
            continue
        base = g.p90_S0.to_numpy(float)
        share = float(np.average(g.electric_heating_share, weights=g.core_properties))
        between = float(g.electric_heating_share.std(ddof=1))
        row = {"ladcd": lad, "ladnm": name, "region": region, "neighbourhoods": len(g), "electric_heating_share": share,
               "share_sd_between_neighbourhoods": between,
               # Between-neighbourhood variance of the share relative to its maximum for the same system share.
               "concentration": between ** 2 / (share * (1 - share)),
               "baseline_spread": float(np.log(base).std(ddof=1))}
        for key, state in REORDER_STATES.items():
            row["replaced_" + key] = quarter_replaced(base, g["p90_" + state].to_numpy(float))
        rows.append(row)
    return pd.DataFrame(rows)


def tilted_probabilities(share: np.ndarray, homes: np.ndarray, target: float, between: float | None = None) -> np.ndarray | None:
    """Least-informative sampling probabilities that meet a system share and, when given, its spread between neighbourhoods.

    Probabilities are proportional to exp(a * share + b * share^2); b is zero when only the share is targeted.
    """
    from scipy.optimize import brentq, least_squares
    x = share - .5

    def moments(theta):
        log_w = theta[0] * x + (theta[1] * x ** 2 if len(theta) > 1 else 0.0)
        p = np.exp(log_w - log_w.max())
        p /= p.sum()
        return p, float(np.average(share, weights=p * homes)), float(np.sqrt(np.sum(p * (share - np.sum(p * share)) ** 2)))

    first = brentq(lambda t: moments([t])[1] - target, -400, 400)
    if between is None:
        return moments([first])[0]
    best = None
    for curvature in (0.0, -10.0, -50.0, -200.0, 10.0, 50.0):
        fit = least_squares(lambda th: [moments(th)[1] - target, moments(th)[2] - between], x0=[first, curvature],
                            x_scale=[10.0, 10.0], xtol=1e-13, ftol=1e-13, gtol=1e-13)
        p, mean, sd = moments(fit.x)
        error = max(abs(mean - target), abs(sd - between))
        if best is None or error < best[0]:
            best = (error, p)
        if error < 5e-4:
            break
    return best[1] if best[0] < 5e-3 else None


def assembled_systems(rule: str = "matched", force: bool = False) -> pd.DataFrame:
    """Housing systems assembled from English neighbourhoods to a target share of homes with electric main heating.

    Under the primary rule ("matched") the draw meets the target share and a between-neighbourhood spread of the share
    set by the concentration of electric heating observed across English authorities (its 5th, 50th or 95th percentile).
    The alternative ("unconstrained") meets the share only, which concentrates electric heating in fewer neighbourhoods
    than in any authority. Every neighbourhood keeps its baseline burden relative to its own authority and its observed
    response to each stress; local ranks are then recomputed inside each assembled system.
    """
    cache = DERIVED / f"assembled-systems-{rule}.csv"
    if cache.is_file() and not force:
        return pd.read_csv(cache)
    if rule not in ("matched", "unconstrained"):
        raise ValueError(rule)
    frame = neighbourhoods()
    a = frame[frame.assessable].reset_index(drop=True)
    observed = authority_reordering(frame)
    size = int(observed.neighbourhoods.median())
    share = a.electric_heating_share.to_numpy(float)
    homes = a.core_properties.to_numpy(float)
    log_base = np.log(a.p90_S0)
    relative = (log_base - log_base.groupby(a.ladcd).transform("mean")).to_numpy(float)
    response = {key: (a["p90_" + state] / a.p90_S0).to_numpy(float) for key, state in REORDER_STATES.items()}
    cases = SYSTEM_CASES if rule == "matched" else {"median": (None, .50), "narrow": (None, .05), "wide": (None, .95)}
    targets = sorted(set(np.round(np.arange(.03, .8801, .025), 3)) | {round(v / 100, 3) for _, v in NATIONAL_ELECTRIC_HEATING})
    rng = np.random.default_rng(SEED)
    rows = []
    for target in targets:
        for level in dict.fromkeys(q for q, _ in cases.values()):
            concentration = None if level is None else float(observed.concentration.quantile(level))
            between = None if level is None else float(np.sqrt(concentration * target * (1 - target)))
            p = tilted_probabilities(share, homes, target, between)
            if p is None:
                continue
            picks = rng.choice(len(a), size=(SYSTEM_DRAWS, size), replace=True, p=p)
            realised = (share[picks] * homes[picks]).sum(axis=1) / homes[picks].sum(axis=1)
            for name, (q_concentration, q_spread) in cases.items():
                if q_concentration != level:
                    continue
                scale = float(observed.baseline_spread.quantile(q_spread) / observed.baseline_spread.median())
                row = {"rule": rule, "case": name, "target_share": target, "concentration": concentration, "spread_scale": scale,
                       "neighbourhoods": size, "draws": SYSTEM_DRAWS, "realised_share": float(realised.mean()),
                       "share_sd_between_neighbourhoods": float(share[picks].std(axis=1, ddof=1).mean())}
                base = np.exp(scale * relative[picks])
                for key in REORDER_STATES:
                    stressed = base * response[key][picks]
                    row["replaced_" + key] = float(np.mean([quarter_replaced(b, s) for b, s in zip(base, stressed)]))
                rows.append(row)
    table = pd.DataFrame(rows)
    DERIVED.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, index=False)
    return table


def moran_by_authority(force: bool = False) -> pd.DataFrame:
    """Moran's I of the continuous gap within every authority (queen contiguity, 999 permutations)."""
    cache = DERIVED / "moran-by-authority.csv"
    if PUBLIC_DATA and force:
        raise ValueError("Recalculating national contiguity requires the full ONS boundaries in FUEL_RISK_ANALYSIS_ROOT.")
    if PUBLIC_DATA:
        return pd.read_csv(cache)
    if cache.is_file() and not force:
        return pd.read_csv(cache)
    import geopandas as gpd
    from six_area_hidden_fuel_price_exposure.spatial import benjamini_hochberg, moran_permutation_test, queen_adjacency
    frame = neighbourhoods()
    shapes = gpd.read_file(BOUNDARIES, columns=["LSOA21CD"]).rename(columns={"LSOA21CD": "lsoa21cd"})
    shapes = shapes.merge(frame.loc[frame.assessable, ["lsoa21cd", "ladcd", "ladnm", "region", "gap"]], on="lsoa21cd")
    if len(shapes) != int(frame.assessable.sum()):
        raise ValueError("Boundary file does not cover every assessable neighbourhood")
    shapes["geometry"] = shapes.geometry.make_valid()
    rows = []
    for index, ((lad, name, region), group) in enumerate(shapes.groupby(["ladcd", "ladnm", "region"], sort=True)):
        group = group.reset_index(drop=True)
        adjacency, islands = queen_adjacency(group)
        keep = np.setdiff1d(np.arange(len(group)), islands)
        row = {"ladcd": lad, "ladnm": name, "region": region, "assessable": len(group), "islands": len(islands),
               "links": int(adjacency.sum() // 2)}
        if len(keep) >= 10 and adjacency[np.ix_(keep, keep)].sum() > 0 and group.gap.iloc[keep].nunique() > 1:
            row.update(moran_permutation_test(group.gap.to_numpy(float)[keep], adjacency[np.ix_(keep, keep)],
                                              permutations=PERMUTATIONS, seed=SEED + index))
        rows.append(row)
    table = pd.DataFrame(rows)
    tested = table.moran_i.notna()
    table.loc[tested, "p_adjusted"] = benjamini_hochberg(table.loc[tested, "permutation_p_two_sided"].to_numpy())
    DERIVED.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, index=False)
    return table


def tariff_path() -> pd.DataFrame:
    """Unit-rate ratios to S0 for each complete tariff, by Ofgem region (Direct Debit)."""
    columns = ["ofgem_region", "scenario_id", "fuel", "payment_method", "unit_rate_p_per_kwh_inc_vat"]
    spine = pd.concat([pd.read_csv(PRICE_SPINE, usecols=columns), pd.read_csv(PRICE_SUPPLEMENT, usecols=columns)], ignore_index=True)
    spine = spine[spine.payment_method.eq("Direct Debit") & spine.fuel.isin(["gas", "electricity"])]
    unit = spine.pivot_table(index=["ofgem_region", "scenario_id"], columns="fuel", values="unit_rate_p_per_kwh_inc_vat")
    base = unit.xs("S0", level="scenario_id")
    ratio = unit.div(base, level="ofgem_region").reset_index()
    return ratio[~ratio.ofgem_region.str.contains("Scotland")]


def summary_numbers() -> dict:
    """Headline quantities for the manuscript macros and for cross-checking the published tables."""
    frame = neighbourhoods()
    a = frame[frame.assessable]
    lad = authorities(frame)
    out = {"assessable": len(a), "high": int(a.reference_high.sum()), "hidden": int(a.reference_hidden.sum()),
           "visible": int(a.visible.sum()), "mirror": int(a.mirror.sum()), "comparison": int(a.comparison.sum()),
           "expected_overlap": float(lad.expected_overlap.sum())}
    n = len(a)
    observed = (out["visible"] + out["comparison"]) / n
    expected = float(((lad.high * lad.official_high + (lad.assessable - lad.high) * (lad.assessable - lad.official_high))
                      / lad.assessable).sum() / n)
    out["kappa_pooled"] = (observed - expected) / (1 - expected)
    core = frame.core_properties.sum()
    for state in STATES:
        out["reach_" + state] = float(frame["above10_" + state].sum() / core)
        out["probability_" + state] = float(frame["mass_" + state].sum() / core)
    quarter = a.official_fuel_poverty_rate.lt(a.groupby("ladcd").official_fuel_poverty_rate.transform("quantile", q=.25))
    low = a[quarter]
    out["low_official_quarter_reach_S0"] = float(low.above10_S0.sum() / low.core_properties.sum())
    out["low_official_quarter_reach_S3"] = float(low.above10_S3.sum() / low.core_properties.sum())
    for group in ("hidden", "visible", "comparison", "mirror"):
        g = a[a.group.eq(group)]
        for state in ("S0", "S1", "S2", "S3", "S6c"):
            out[f"{group}_areas_at_10_{state}"] = float(g["p90_" + state].ge(.10).mean())
    from scipy.stats import spearmanr
    for state in ("S0", "S6c", "gas_3x", "electricity_3x"):
        out["rank_agreement_reference_" + state] = float(spearmanr(a.fpar90, a["p90_" + state]).statistic)
    for state in ("gas_3x", "electricity_3x"):
        m = a[state + "_membership"]
        out[state] = {k: int((m == k).sum()) for k in ("retained", "entering", "exiting")}
        hidden = a[state + "_hidden"]
        out[state]["jaccard"] = float((hidden & a.reference_hidden).sum() / (hidden | a.reference_hidden).sum())
        out[state]["entrants_from_comparison"] = int((m.eq("entering") & a.comparison).sum())
        out[state]["exiting_still_high"] = int((m.eq("exiting") & a["p90_" + state].ge(a["cut_" + state])).sum())
    out["authority_hidden_share"] = {"min": float(lad.hidden_share.min()), "median": float(lad.hidden_share.median()),
                                     "max": float(lad.hidden_share.max()),
                                     "q25": float(lad.hidden_share.quantile(.25)), "q75": float(lad.hidden_share.quantile(.75))}
    for column in ("official_rate", "official_iqr", "income_p10_mean"):
        out["authority_rank_correlation_hidden_share_" + column] = float(
            spearmanr(lad[column], lad.hidden_share, nan_policy="omit").statistic)
    return out


# ---------------------------------------------------------------------------------------------
# Mechanism model (requires the CREATE extension aggregates)
# ---------------------------------------------------------------------------------------------

BLOCK_LABELS = {"income_tail": "Income", "housing_need_fabric": "Housing", "fuel_price_transmission": "Fuel exposure",
                "tenure_limited_control_proxy": "Tenure"}
REFERENCE_CATEGORY = {"property_type": "house", "built_form": "terrace", "epc_group": "D", "construction_age": "1967_1990",
                      "wall_efficiency": "average", "roof_efficiency": "average", "window_efficiency": "average",
                      "floor_efficiency": "average", "price_carrier": "mains_gas", "tenure_proxy": "owner_occupied",
                      "method": "rdsap_2012_inferred", "transition_flag": "False"}


def composition_shares(frame: pd.DataFrame) -> pd.DataFrame:
    """Core-property shares for every harmonised category, with EPC bands grouped as in the six-authority model."""
    n = frame.core_properties.where(frame.core_properties.gt(0))
    shares = {}
    for column in [c for c in frame.columns if c.startswith("n__")]:
        _, dimension, value = column.split("__")
        shares[f"{dimension}__{value}"] = frame[column] / n
    table = pd.DataFrame(shares, index=frame.index)
    bands = {"A_B": ["A", "B"], "C": ["C"], "D": ["D"], "E_G": ["E", "F", "G"]}
    for group, members in bands.items():
        table[f"epc_group__{group}"] = table[[f"epc_band__{m}" for m in members if f"epc_band__{m}" in table]].sum(axis=1)
    return table.drop(columns=[c for c in table.columns if c.startswith("epc_band__")])


def mechanism_blocks(force: bool = False) -> dict:
    """Out-of-sample contribution of four predictor blocks to the exposure-visibility gap."""
    cache = DERIVED / "mechanism-blocks.json"
    if PUBLIC_DATA and force:
        raise ValueError("Refitting the model requires the full extension in FUEL_RISK_ANALYSIS_ROOT.")
    if PUBLIC_DATA:
        return json.loads(cache.read_text())
    if cache.is_file() and not force:
        return json.loads(cache.read_text())
    from six_area_hidden_fuel_price_exposure.models import (deterministic_full_rank_predictors,
                                                            order_invariant_block_contributions, robust_standardise)
    frame = neighbourhoods()
    if "income_mean" not in frame:
        raise FileNotFoundError("Extension aggregates are required for the mechanism model")
    model = frame[frame.assessable & frame.gap.notna()].copy()
    shares = composition_shares(model)
    model = pd.concat([model, shares], axis=1)
    model["income_log_mean"] = np.log(model.income_mean)
    model["income_q10_share_of_mean"] = model.income_q10 / model.income_mean
    model["income_log_q90_q10_ratio"] = np.log(model.income_q90 / model.income_q10)
    model["actual_minus_common_fpar"] = model.fpar90 - model.fpar90_common
    # As in the six-authority specification, cost increments enter this block relative to fitted mean income.
    for fuel in ("gas", "electricity", "standing"):
        model["mean_income_increment_" + fuel] = model["increment_" + fuel + "_actual"] / model.income_mean

    def members(dimension):
        reference = f"{dimension}__{REFERENCE_CATEGORY[dimension]}"
        return sorted(c for c in shares.columns if c.split("__")[0] == dimension and c != reference)

    raw_controls = ["core_share_of_coverage", *members("method"), *members("transition_flag")]
    raw_blocks = {
        "income_tail": ["income_log_mean", "income_q10_share_of_mean", "income_log_q90_q10_ratio"],
        "housing_need_fabric": sorted([c for d in ("property_type", "built_form", "epc_group", "construction_age",
                                                   "wall_efficiency", "roof_efficiency", "window_efficiency",
                                                   "floor_efficiency") for c in members(d)]
                                      + ["energy_efficiency_score", "energy_consumption", "floor_area"]),
        "fuel_price_transmission": sorted(members("price_carrier") + ["mean_income_increment_electricity", "mean_income_increment_gas",
                                                                      "mean_income_increment_standing", "actual_minus_common_fpar"]),
        "tenure_limited_control_proxy": members("tenure_proxy")}
    # Authorities with fewer than five MSOAs cannot supply one MSOA to each fold. They share one effect;
    # if even the pooled set is too small to split, its neighbourhoods are left out of this model only.
    msoas = model.groupby("ladcd").msoa21cd.nunique()
    small = model.ladcd.map(msoas).lt(5)
    small_authorities = int(model.loc[small, "ladcd"].nunique())
    model["effect"] = np.where(small, "small_authorities", model.ladcd)
    excluded = 0
    if small.any() and model.loc[small, "msoa21cd"].nunique() < 5:
        excluded = int(small.sum())
        model = model.loc[~small].copy()
    dropped = []

    def scale(columns, block):
        kept = []
        for column in columns:
            values = model[column]
            if values.isna().any():
                values = values.fillna(values.median())
            try:
                model["z__" + column] = robust_standardise(values)
            except ValueError:
                spread = values.std()
                if not spread > 0:
                    dropped.append((block, column, "constant"))
                    continue
                model["z__" + column] = (values - values.mean()) / spread  # zero-IQR shares keep their variation
            kept.append("z__" + column)
        return kept

    controls = scale(raw_controls, "controls")
    blocks = {name: scale(columns, name) for name, columns in raw_blocks.items()}
    selection = deterministic_full_rank_predictors(model, predictors=tuple(controls), fixed_effect="effect")
    controls, base = selection.kept, tuple(selection.kept)
    dropped += [("controls", c, "collinear") for c in selection.dropped]
    for name in blocks:
        selection = deterministic_full_rank_predictors(model, predictors=tuple(blocks[name]), fixed_effect="effect",
                                                       base_predictors=base)
        blocks[name] = selection.kept
        dropped += [(name, c, "collinear") for c in selection.dropped]
        base = base + selection.kept
    result = order_invariant_block_contributions(model, outcome="gap", controls=tuple(controls), blocks=blocks,
                                                 group_col="msoa21cd", strata_col="effect", fixed_effect="effect",
                                                 n_folds=5, seed=SEED)
    contributions = result.contributions.set_index("block_id").mean_cv_r2_increment
    # In-sample association with authority fixed effects and MSOA-clustered standard errors (reported in the SI).
    import statsmodels.api as sm
    terms = list(controls) + [column for name in blocks for column in blocks[name]]
    block_of = {column: name for name in blocks for column in blocks[name]}
    fixed = pd.get_dummies(model.effect, prefix="effect", drop_first=True, dtype=float)
    design = sm.add_constant(pd.concat([model[terms].astype(float), fixed], axis=1))
    fit = sm.OLS(model.gap.astype(float), design).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(model.msoa21cd)[0]})
    interval = fit.conf_int(alpha=.05)
    association = pd.DataFrame({"term": terms, "block": [block_of.get(t, "controls") for t in terms],
                                "coefficient": fit.params[terms].to_numpy(), "std_error": fit.bse[terms].to_numpy(),
                                "ci_low": interval.loc[terms, 0].to_numpy(), "ci_high": interval.loc[terms, 1].to_numpy(),
                                "p_value": fit.pvalues[terms].to_numpy()})
    DERIVED.mkdir(parents=True, exist_ok=True)
    association.to_csv(DERIVED / "mechanism-association.csv", index=False)
    result.order_details.to_csv(DERIVED / "mechanism-block-orders.csv", index=False)
    out = {"in_sample_r2": float(fit.rsquared), "neighbourhoods": len(model), "msoas": int(model.msoa21cd.nunique()), "effects": int(model.effect.nunique()),
           "authorities_with_fewer_than_five_msoas": small_authorities, "neighbourhoods_left_out": excluded,
           "control_cv_r2": result.control_cv_r2, "full_cv_r2": result.full_cv_r2,
           "added_cv_r2": result.full_minus_control_cv_r2, "block_cv_r2": contributions.to_dict(),
           "block_share": (contributions / result.full_minus_control_cv_r2).to_dict(),
           "predictors": {name: list(columns) for name, columns in blocks.items()}, "controls": list(controls),
           "dropped": dropped}
    DERIVED.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    if PUBLIC_DATA:
        sys.exit("Use python england/reproduce.py for the release, or set FUEL_RISK_ANALYSIS_ROOT for the full analysis.")
    numbers = summary_numbers()
    DERIVED.mkdir(parents=True, exist_ok=True)
    (DERIVED / "summary-numbers.json").write_text(json.dumps(numbers, indent=2))
    authorities().to_csv(DERIVED / "authority-summary.csv", index=False)
    table = moran_by_authority()
    print(json.dumps(numbers, indent=1)[:3000])
    print(table.moran_i.describe(), (table.p_adjusted < .05).sum(), table.moran_i.notna().sum())
