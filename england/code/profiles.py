"""Replicate the original entrant/retained housing comparison using CREATE dwelling panels."""

import numpy as np
import pandas as pd

from price_grid import PriceGrid


MEASURES = ["electric_heating_share", "flat_share", "built_after_1990_share",
            "age_classified_share", "epc_eg_share", "income_p10", "mean_floor_area"]


def profiles(root, frame):
    registry = pd.read_csv(root / "raw/context/construction_age_registry.csv").set_index("source_value_normalized").target_group
    if not registry.index.is_unique:
        raise ValueError("Non-unique reviewed age label")
    parts = []
    grid = PriceGrid()
    for lad, areas in frame.groupby("ladcd"):
        eligible = areas[areas.core_properties.gt(0)].set_index("lsoa21cd").core_properties
        if eligible.empty:
            continue
        data = pd.read_parquet(root / "intermediate/housing-windows" / lad / "properties.parquet",
                               columns=["lsoa21cd", "primary_property_id", "core_scenario_eligible",
                                        "construction_age_band", "current_energy_rating", "structural_required_cost_index_s0",
                                        "weight_mains_gas", "weight_electricity", "energy_cost_s0", "fixed_cost_s0"])
        data = data.loc[data.primary_property_id.notna() & data.core_scenario_eligible & data.lsoa21cd.isin(eligible.index)].copy()
        grid.add(data, areas)
        age = data.construction_age_band.astype("string").str.strip().str.casefold().map(registry).fillna("unknown")
        data["built_after_1990_share"] = age.isin(["1991_2011", "2012_plus"])
        data["age_classified_share"] = age.ne("unknown")
        data["epc_eg_share"] = data.current_energy_rating.str.upper().isin(["E", "F", "G"])
        grouped = data.groupby("lsoa21cd")
        if not grouped.size().reindex(eligible.index).eq(eligible).all():
            raise ValueError("Profile denominators differ from core properties in " + lad)
        parts.append(grouped[["built_after_1990_share", "age_classified_share", "epc_eg_share"]].mean())
    augmented = frame.merge(pd.concat(parts), on="lsoa21cd", how="left", validate="one_to_one")
    scored = augmented.loc[augmented.assessable].copy()
    threshold = scored.groupby("ladcd").official_fuel_poverty_rate.transform("quantile", q=.75)
    scored = scored.loc[scored.official_fuel_poverty_rate.lt(threshold)].copy()
    observed = []
    for state in ["electricity_3x", "gas_3x"]:
        flag = scored[state + "_hidden"].to_numpy(bool)
        ref = scored.reference_hidden.to_numpy(bool)
        scored["membership"] = np.select([flag & ref, flag, ref], ["retained", "entering", "exiting"], default="below_both")
        for scope, data in [("England", scored), ("original six", scored[scored.original_six]),
                            ("other authorities", scored[~scored.original_six]), ("Urban", scored[scored.rural_urban.eq("Urban")]),
                            ("Rural", scored[scored.rural_urban.eq("Rural")])]:
            for group, g in data.groupby("membership"):
                if g[MEASURES].isna().any().any():
                    raise ValueError("Incomplete neighbourhood profile in " + scope)
                observed.append({"scope": scope, "state": state, "membership": group, "neighbourhoods": len(g),
                                 "core_properties": int(g.core_properties.sum()), **g[MEASURES].mean().to_dict()})
    return pd.DataFrame(observed), grid.finish(frame)
