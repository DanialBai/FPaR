"""Count the fitted lower-income high-burden share across the two-fuel price plane."""

import numpy as np
import pandas as pd


GRID = np.arange(.5, 4.001, .25)
SCOPES = ["England", "original six", "other authorities", "Urban", "Rural"]


class PriceGrid:
    def __init__(self):
        self.counts = {scope: np.zeros((len(GRID), len(GRID)), dtype=np.int64) for scope in SCOPES}
        self.properties = {scope: 0 for scope in SCOPES}

    def add(self, data, areas):
        support = areas.set_index("lsoa21cd")
        q10 = data.lsoa21cd.map(support.income_p10).to_numpy(float)
        c0 = (data.energy_cost_s0 if "energy_cost_s0" in data else data.structural_required_cost_index_s0).to_numpy(float)
        fixed = data.fixed_cost_s0.to_numpy(float) / q10 if "fixed_cost_s0" in data else np.zeros(len(data))
        gas = c0 * data.weight_mains_gas.to_numpy(float) / q10
        elec = c0 * data.weight_electricity.to_numpy(float) / q10
        rural = data.lsoa21cd.map(support.rural_urban).eq("Rural").to_numpy(dtype=np.int64)
        if not np.isfinite(gas + elec).all() or (q10 <= 0).any() or (np.minimum(gas, elec) < 0).any():
            raise ValueError("Invalid property-level price response")
        group = "original six" if areas.original_six.iloc[0] else "other authorities"
        total = len(data)
        for scope in ["England", group]:
            self.properties[scope] += total
        self.properties["Rural"] += int(rural.sum())
        self.properties["Urban"] += total - int(rural.sum())
        width = len(GRID) + 1
        for row, mg in enumerate(GRID):
            # For each home, locate the first grid price at which the burden reaches
            # 10%. Monotonicity gives every subsequent grid cell by a cumulative sum.
            remainder = .1 - fixed - gas * mg
            threshold = np.divide(remainder, elec, out=np.full(total, np.inf), where=elec > 0)
            threshold[(elec == 0) & (remainder <= 0)] = -np.inf
            index = np.searchsorted(GRID, threshold, side="left")
            bins = np.bincount(rural * width + index, minlength=2*width).reshape(2,width)
            urban_curve, rural_curve = bins[:,:-1].cumsum(axis=1)
            all_curve = urban_curve + rural_curve
            self.counts["Urban"][row] += urban_curve
            self.counts["Rural"][row] += rural_curve
            self.counts["England"][row] += all_curve
            self.counts[group][row] += all_curve

    def finish(self, frame):
        groups = {"England":frame, "original six":frame[frame.original_six],
                  "other authorities":frame[~frame.original_six], "Urban":frame[frame.rural_urban.eq("Urban")],
                  "Rural":frame[frame.rural_urban.eq("Rural")]}
        rows = []
        for scope, count in self.counts.items():
            n = self.properties[scope]
            group = groups[scope]
            if (n != group.core_properties.sum() or (np.diff(count, axis=0) < 0).any()
                    or (np.diff(count, axis=1) < 0).any() or count.max() > n or count.min() < 0):
                raise ValueError("Price support or monotonicity failed in " + scope)
            for mg, me, state in [(1,1,"S0"), (3,1,"gas_3x"), (1,3,"electricity_3x")]:
                if count[np.searchsorted(GRID,mg),np.searchsorted(GRID,me)] != group["above10_" + state].sum():
                    raise ValueError("Price-grid and independent single-state counts differ in " + scope + " " + state)
            for ig, mg in enumerate(GRID):
                for ie, me in enumerate(GRID):
                    reached = int(count[ig,ie])
                    rows.append({"scope":scope,"gas_multiplier":mg,"electricity_multiplier":me,
                                 "properties":n,"high_burden_properties":reached,"share":reached/n if n else np.nan})
        return pd.DataFrame(rows)
