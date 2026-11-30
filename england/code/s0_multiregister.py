"""Regional Direct Debit multi-register (Economy 7) cap for April-September 2021 (the S0 state).

Reads Ofgem's default tariff cap level workbook v1.8, sheet '1a Default tariff cap', and writes the levelised unit
rate and standing charge of the single-rate and multi-register electricity caps, both including 5% VAT. The
single-rate values reproduce the S0 rows of the regional price spine used by the England analysis; the check
below stops if they do not.

    python -I s0_multiregister.py <cap workbook v1.8> <regional_price_spine.csv or -> s0_multiregister.csv
"""
import sys

import openpyxl
import pandas as pd

VAT = 1.05
workbook, spine_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
ws = openpyxl.load_workbook(workbook, read_only=True, data_only=True)["1a Default tariff cap"]
rows = []
for row in ws.iter_rows(min_row=14, max_row=27, max_col=7, values_only=True):
    region, s_nil, s_m, m_nil, m_m = row[1], row[2], row[3], row[4], row[5]
    rows.append({"ofgem_region": region,
                 "single_unit_p_per_kwh_inc_vat": (s_m - s_nil) / 3100 * 100 * VAT,
                 "single_standing_p_per_day_inc_vat": s_nil / 365 * 100 * VAT,
                 "multi_unit_p_per_kwh_inc_vat": (m_m - m_nil) / 4200 * 100 * VAT,
                 "multi_standing_p_per_day_inc_vat": m_nil / 365 * 100 * VAT})
table = pd.DataFrame(rows)
if spine_path != "-":
    spine = pd.read_csv(spine_path)
    s0 = spine[(spine.scenario_id == "S0") & (spine.payment_method == "Direct Debit") & (spine.fuel == "electricity")]
    check = table.merge(s0[["ofgem_region", "unit_rate_p_per_kwh_inc_vat", "standing_p_per_day_inc_vat"]], on="ofgem_region",
                        validate="one_to_one")
    gap = max((check.single_unit_p_per_kwh_inc_vat - check.unit_rate_p_per_kwh_inc_vat).abs().max(),
              (check.single_standing_p_per_day_inc_vat - check.standing_p_per_day_inc_vat).abs().max())
    if len(check) != 14 or gap > 1e-9:
        raise SystemExit(f"single-rate values do not reproduce the spine (gap {gap})")
    print("single-rate S0 reproduced for 14 regions; max gap", gap)
table.to_csv(out, index=False)
print(table.round(4).to_string(index=False))
