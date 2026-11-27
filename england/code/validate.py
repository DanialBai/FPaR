"""Independent checks for the national aggregates and the locked six-authority income benchmark."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import burr

from risk import fpar90, income_cdf


def validate(root, frame, fixed, lad, raw_inventory):
    recorded = {}
    def require(name, condition):
        if not bool(condition):
            raise ValueError("National validation failed: " + name)
        recorded[name] = True

    comparable = frame[frame.assessable].copy()
    high = comparable.fpar90.ge(comparable.groupby("ladcd").fpar90.transform("quantile", .75))
    below = comparable.official_fuel_poverty_rate.lt(comparable.groupby("ladcd").official_fuel_poverty_rate.transform("quantile", .75))
    require("reference classifications reproduced from continuous rates",
            comparable.reference_high.eq(high).all() and comparable.reference_hidden.eq(high & below).all())
    for state in ("gas_3x", "electricity_3x"):
        score = comparable["p90_" + state]
        stress = score.ge(score.groupby(comparable.ladcd).transform("quantile", .75)) & below
        require(state + " entry independently reproduced", comparable[state + "_entering"].eq(stress & ~(high & below)).all())
    eligible = frame[frame.core_properties.gt(0)]
    require("single fuel shocks reconstruct from cost components", np.allclose(
        eligible.p90_gas_3x, eligible.p90_S0 + 2 * eligible.gas_burden_s0, rtol=1e-9) and
        np.allclose(eligible.p90_electricity_3x, eligible.p90_S0 + 2 * eligible.electricity_burden_s0, rtol=1e-9))
    mass = frame.filter(regex="^mass_")
    require("all modelled probabilities reconcile to their population", (
        mass.loc[eligible.index].ge(0) & mass.loc[eligible.index].le(eligible.core_properties + 1e-8, axis="index")).all().all())
    pivot = fixed.pivot(index=["ladcd", "state"], columns="list", values="selected_mass")
    upper = pivot.state_informed_mass_upper_bound
    require("fixed capacity and state-informed upper bound",
            fixed.groupby(["ladcd", "state"]).places.nunique().eq(1).all() and
            (upper + 1e-8 >= pivot.official_rate).all() and (upper + 1e-8 >= pivot.crisis_reference_fpar).all())
    require("identical official and income frames", len(frame) == 33755 and frame.lsoa21cd.is_unique and
            len(lad) == 296 and set(frame.rural_urban) == {"Urban", "Rural"})
    expected = sum(y["retained"] for y in raw_inventory)
    processed = sum(json.loads((root / "intermediate/housing-windows" / key / "inventory.json").read_text())["certificate_histories"]
                    for key in lad.ladcd)
    require("every dated English source-LAD certificate processed exactly once", expected == processed)
    old = pd.read_csv(root / "raw/context/published-six-income.csv", usecols=["lsoa21cd", "calibrated_p10_gbp", "calibrated_mean_gbp"])
    match = old.merge(frame[["lsoa21cd", "income_p10", "income_mean"]], on="lsoa21cd", how="left", validate="one_to_one")
    p10_error = (match.calibrated_p10_gbp - match.income_p10).abs()
    mean_error = (match.calibrated_mean_gbp - match.income_mean).abs()
    require("six-area fitted distributions independently reproduced on CREATE", len(match) == 1781 and
            p10_error.notna().all() and mean_error.notna().all() and p10_error.max() < .05 and mean_error.max() < .05)
    params = [(.35, 2.5, .8, 12000), (.65, 3.2, 1.7, 25000)]
    components = [(w, a, p, np.log(b)) for w, a, p, b in params]
    def independent(x):
        return sum(w * burr.cdf(x, a, p, scale=b) for w, a, p, b in params)
    q10 = brentq(lambda x: independent(x) - .1, 1, 100000)
    costs = np.array([[0, 0, 0], [0, 1100, 2550], [720, 1300, 3000], [1800, 1800, 1800]], dtype=float)
    oracle = [brentq(lambda b: np.mean(independent(row / b)) - .1, .00001, 10) if row.any() else 0 for row in costs]
    error = np.max(np.abs(fpar90(costs, q10, components) - oracle))
    require("independent Burr CDF and crisis-mixture quantiles", error < 1e-9 and np.allclose(
        income_cdf([0., q10, 100000.], components), independent(np.array([0., q10, 100000.])), atol=1e-12))
    return {"checks": recorded, "source_certificates_processed": int(processed),
            "six_income_max_p10_difference_gbp": float(p10_error.max()),
            "six_income_max_mean_difference_gbp": float(mean_error.max()), "mixture_oracle_max_error": float(error)}
