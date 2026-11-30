"""National restatement diagnostics for Supplementary Table 16."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
names = {"not_electric": "Gas-heated", "storage": "Storage heaters", "direct": "Direct electric", "boiler": "Electric boiler",
         "underfloor": "Electric underfloor", "ashp": "Air-source heat pump", "gshp": "Ground- or water-source heat pump"}
d["tariff"] = np.where(d.tariff_class.eq("std"), "Standard", "Off-peak")
rows = []
for (system, tariff), q in d.groupby(["system", "tariff"]):
    if q.n.sum() < 1000:
        continue
    k = q.n.sum()
    factor = q.k_g_sum.sum() / k if system == "not_electric" else q.k_e_sum.sum() / k
    rows.append((list(names).index(system), tariff != "Standard", [names[system], tariff, f"{k / 1000:,.0f}",
                 f"{100 * q.loc[q.table.eq('sap2012'), 'n'].sum() / k:.1f}", f"{factor:.2f}",
                 f"{q.c0_sum.sum() / k:,.0f}", f"{q.c0_restated_sum.sum() / k:,.0f}", f"{100 * (q.c0_restated_sum.sum() / q.c0_sum.sum() - 1):+.0f}"]))
rows = [r for *_, r in sorted(rows)]
body = " \\\\\n".join(" & ".join(r) for r in rows)
Path(sys.argv[2]).write_text("\\midrule\n" + body + " \\\\\n\\bottomrule\n", encoding="utf-8")
