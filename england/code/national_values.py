"""Region labels and half-risk counts used in the supplementary tables."""

from __future__ import annotations

import numpy as np
import pandas as pd


REGION_TABLE = {"North East": "North East", "North West": "North West", "Yorkshire and The Humber": "Yorkshire \\& Humber",
                "East Midlands": "East Midlands", "West Midlands": "West Midlands", "East of England": "East of England",
                "London": "London", "South East": "South East", "South West": "South West"}


def half_risk(frame: pd.DataFrame, state: str) -> pd.Series:
    """Neighbourhoods carrying half of each authority's modelled high-burden mass."""
    rows = {}
    for lad, g in frame[frame.core_properties.gt(0)].groupby("ladcd"):
        mass = g["mass_" + state]
        if mass.sum() <= 0:
            continue
        ordered = g.assign(intensity=mass / g.core_properties).sort_values(["intensity", "lsoa21cd"], ascending=[False, True])
        rows[lad] = int(np.searchsorted(ordered["mass_" + state].cumsum().to_numpy(), .5 * mass.sum()) + 1)
    return pd.Series(rows)
