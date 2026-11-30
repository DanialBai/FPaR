"""French household unit prices for the baseline and for dated price states, from the regulator's open tariff files.

Usage:  python france_prices.py prices france_prices.json

Sources (Commission de regulation de l'energie, open data, in the folder `prices`):
  Option_Base.csv                               regulated electricity tariff, base option, by subscribed power
  TRV_gaz_naturel_residentiel_B1_2013-2022.xlsx regulated gas tariff B1 (heating use, 6-30 MWh a year), six price levels
  niveaux_prix_commune.csv                      gas price level of each commune
  OPEN_DATA_GRDF.xlsx                           monthly gas reference price from June 2023 (sheet 'Historique grilles')

Electricity is the base option at 6 kVA and gas is tariff B1, both with all taxes. A state is the day-weighted mean of
the tariffs in force over its window. The baseline window is April-September 2021, the window of S0 in England.
The regulated gas tariff ended on 30 June 2023. Later states use the regulator's monthly reference price for a heating
customer (variable part, all taxes); it has no price levels, so its multiplier is taken against the mean of the six
baseline levels and applied to every commune.
"""
import json
import sys
from pathlib import Path

import pandas as pd

SRC, OUT = Path(sys.argv[1]), sys.argv[2]
WINDOWS = {"baseline_apr_sep_2021": ("2021-04-01", "2021-09-30"), "oct_2021_mar_2022": ("2021-10-01", "2022-03-31"),
           "apr_sep_2022": ("2022-04-01", "2022-09-30"), "oct_dec_2022": ("2022-10-01", "2022-12-31"),
           "jan_jun_2023": ("2023-01-01", "2023-06-30"), "calendar_2021": ("2021-01-01", "2021-12-31")}
REFERENCE_WINDOWS = {"calendar_2024": ("2024-01-01", "2024-12-31"), "calendar_2025": ("2025-01-01", "2025-12-31"),
                     "jan_jun_2026": ("2026-01-01", "2026-06-30"), "jul_nov_2026": ("2026-07-01", "2026-11-30"),
                     "november_2026": ("2026-11-01", "2026-11-30")}


def window_mean(table, start, end, columns):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    lo = table.DATE_DEBUT.clip(lower=start)
    hi = table.DATE_FIN.fillna(pd.Timestamp("2100-01-01")).clip(upper=end)
    days = ((hi - lo).dt.days + 1).clip(lower=0)
    assert days.sum() == (end - start).days + 1, (start, end, days.sum())
    return {c: float((table[c] * days).sum() / days.sum()) for c in columns}


e = pd.read_csv(SRC / "Option_Base.csv", sep=";", decimal=",")
e = e[e.P_SOUSCRITE.eq(6)].copy()
for c in ("DATE_DEBUT", "DATE_FIN"):
    e[c] = pd.to_datetime(e[c], format="%d/%m/%Y")
g = pd.read_excel(SRC / "TRV_gaz_naturel_residentiel_B1_2013-2022.xlsx")
g.columns = [c.split(" (")[0] for c in g.columns]
for c in ("DATE_DEBUT", "DATE_FIN"):
    g[c] = pd.to_datetime(g[c])
levels = [f"PART_VARIABLE_TTC_NP{i}" for i in range(1, 7)]

# Monthly reference price: blocks of rows headed by the month, with the heating customer's prices in the last two columns.
h = pd.read_excel(SRC / "OPEN_DATA_GRDF.xlsx", sheet_name="Historique grilles", header=None)
months = []
for i in range(len(h)):
    v = h.iloc[i, 0]
    if isinstance(v, pd.Timestamp) or (hasattr(v, "year") and not isinstance(v, str)):
        block = h.iloc[i:i + 7]
        label = block[0].astype(str)
        months.append({"month": pd.Timestamp(v), "unit": float(block.loc[label.str.startswith("Part variable moyenne"), 4].iloc[0]),
                       "standing": float(block.loc[label.str.startswith("Abonnement"), 4].iloc[0])})
ref = pd.DataFrame(months).sort_values("month")
ref["DATE_DEBUT"] = ref.month
ref["DATE_FIN"] = ref.month + pd.offsets.MonthEnd(0)

R = {"sources": {"electricity": "CRE, regulated tariff, base option, 6 kVA, all taxes (Option_Base.csv)",
                 "gas": "CRE, regulated tariff B1, all taxes, six price levels (TRV_gaz_naturel_residentiel_B1_2013-2022.xlsx)",
                 "gas_from_july_2023": "CRE, gas reference price, heating customer, variable part, all taxes (OPEN_DATA_GRDF.xlsx)",
                 "gas_price_levels": "CRE, price level by commune (niveaux_prix_commune.csv)"},
     "units": "euros per kWh, all taxes; standing charges in euros a year", "states": {}}
for name, (a, b) in WINDOWS.items():
    ee = window_mean(e, a, b, ["PART_VARIABLE_TTC", "PART_FIXE_TTC"])
    gg = window_mean(g, a, b, levels + ["PART_FIXE_TTC"])
    R["states"][name] = {"window": [a, b], "gas_source": "regulated tariff B1", "electricity": ee["PART_VARIABLE_TTC"],
                         "electricity_standing": ee["PART_FIXE_TTC"],
                         "gas_by_level": {str(i): gg[f"PART_VARIABLE_TTC_NP{i}"] / 1000 for i in range(1, 7)},
                         "gas_standing": gg["PART_FIXE_TTC"]}
base = R["states"]["baseline_apr_sep_2021"]
base_gas_mean = sum(base["gas_by_level"].values()) / 6
for name, s in R["states"].items():
    s["electricity_multiplier"] = s["electricity"] / base["electricity"]
    s["gas_multiplier"] = s["gas_by_level"]["2"] / base["gas_by_level"]["2"]
    s["rho"] = s["electricity_multiplier"] / s["gas_multiplier"]
    s["price_ratio_electricity_to_gas"] = s["electricity"] / s["gas_by_level"]["2"]
for name, (a, b) in REFERENCE_WINDOWS.items():
    ee = window_mean(e, a, b, ["PART_VARIABLE_TTC", "PART_FIXE_TTC"])
    gg = window_mean(ref, a, b, ["unit", "standing"])
    s = {"window": [a, b], "gas_source": "reference price", "electricity": ee["PART_VARIABLE_TTC"], "electricity_standing": ee["PART_FIXE_TTC"],
         "gas_reference": gg["unit"], "gas_standing": gg["standing"]}
    s["electricity_multiplier"] = s["electricity"] / base["electricity"]
    s["gas_multiplier"] = s["gas_reference"] / base_gas_mean
    s["rho"] = s["electricity_multiplier"] / s["gas_multiplier"]
    s["price_ratio_electricity_to_gas"] = s["electricity"] / s["gas_reference"]
    R["states"][name] = s
R["baseline_gas_mean_of_levels"] = base_gas_mean
R["reference_price_months"] = [str(ref.month.min().date()), str(ref.month.max().date())]
np_levels = pd.read_csv(SRC / "niveaux_prix_commune.csv", sep=";", dtype=str, encoding="latin-1")
R["gas_price_level_communes"] = np_levels.NIVEAU_PRIX.value_counts().sort_index().to_dict()
Path(OUT).write_text(json.dumps(R, indent=1))
for name, s in R["states"].items():
    gas = s["gas_by_level"]["2"] if "gas_by_level" in s else s["gas_reference"]
    print(f"{name:24s} electricity {s['electricity']:.4f}  gas {gas:.4f}  ratio {s['price_ratio_electricity_to_gas']:.2f}"
          f"  multipliers e {s['electricity_multiplier']:.3f} g {s['gas_multiplier']:.3f}  rho {s['rho']:.3f}  ({s['gas_source']})")
print("communes by gas price level:", R["gas_price_level_communes"])
