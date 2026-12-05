"""Retail relative price moves for European countries (Eurostat) and US states (EIA).

Relative price move = electricity price multiple / gas price multiple, both since 2021,
the quantity on the horizontal axis of Fig. 5b. Household prices, all taxes included,
national currency. The calculation follows Wei He's retail price analysis.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EU27 = "AT BE BG CY CZ DE DK EE EL ES FI FR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split()
BASE = "2021-S1"                       # pre-crisis half-year
PERIODS = {"peak": "2022-S2", "after": "2023-S1", "latest": "2026-S1"}
ELEC_BANDS = {"typical": "KWH2500-4999", "high": "KWH5000-14999"}
GAS_BAND = "GJ20-199"
EURO_ADOPTERS = ["HR", "BG"]

def eurostat(raw):
    e = pd.read_csv(raw / "nrg_pc_204.csv"); g = pd.read_csv(raw / "nrg_pc_202.csv")
    # Croatia (2023) and Bulgaria (2026) adopted the euro inside the window, which breaks their
    # national-currency series; both currencies were pegged, so the euro series is used for them.
    cur = lambda d: d[((d.currency == "EUR") & d.geo.isin(EURO_ADOPTERS)) | ((d.currency == "NAC") & ~d.geo.isin(EURO_ADOPTERS))]
    e = cur(e[e.tax == "I_TAX"])
    g = cur(g[(g.tax == "I_TAX") & (g.unit == "KWH") & (g.nrg_cons == GAS_BAND)])
    gp = g.pivot_table(index="geo", columns="TIME_PERIOD", values="OBS_VALUE")
    h = pd.read_csv(raw / "nrg_d_hhq.csv")
    h = h[(h.nrg_bal == "FC_OTH_HH_E_SH") & (h.unit == "TJ") & (h.TIME_PERIOD == 2021)]
    hp = h.pivot_table(index="geo", columns="siec", values="OBS_VALUE")
    share = pd.DataFrame({"gas_share_heat": hp["G3000"].fillna(0) / hp["TOTAL"],
                          "elec_share_heat": hp["E7000"].fillna(0) / hp["TOTAL"]})
    rows = []
    for band_name, band in ELEC_BANDS.items():
        ep = e[e.nrg_cons == band].pivot_table(index="geo", columns="TIME_PERIOD", values="OBS_VALUE")
        for geo in sorted(set(ep.index) & set(gp.index)):
            for pname, per in PERIODS.items():
                try:
                    pe0, pe1, pg0, pg1 = ep.at[geo, BASE], ep.at[geo, per], gp.at[geo, BASE], gp.at[geo, per]
                except KeyError:
                    continue
                if not all(np.isfinite([pe0, pe1, pg0, pg1])) or min(pe0, pe1, pg0, pg1) <= 0:
                    continue
                rows.append(dict(source="Eurostat", geo=geo, elec_band=band_name, period=pname, period_label=per,
                                 elec_multiple=pe1 / pe0, gas_multiple=pg1 / pg0,
                                 price_ratio_base=pe0 / pg0, price_ratio=pe1 / pg1))
    d = pd.DataFrame(rows)
    d["relative_move"] = d.elec_multiple / d.gas_multiple
    d = d.merge(share, left_on="geo", right_index=True, how="left")
    d["eu27"] = d.geo.isin(EU27)
    return d

def eia(raw):
    el = pd.read_excel(raw / "eia_sales_revenue.xlsx", sheet_name="Monthly-States", header=2)
    el = el.iloc[:, :8]; el.columns = ["year", "month", "state", "status", "rev", "mwh", "cust", "price"]
    el = el[pd.to_numeric(el.year, errors="coerce").notna()].astype({"year": int, "month": int})
    el["ym"] = el.year * 100 + el.month
    def gas_sheet(fn):
        x = pd.read_excel(fn, sheet_name=None, header=2, engine="xlrd")
        frames = [v for k, v in x.items() if k.lower().startswith("data")]
        out = None
        for f in frames:
            f = f.rename(columns={f.columns[0]: "date"}); f["date"] = pd.to_datetime(f["date"], errors="coerce")
            f = f.dropna(subset=["date"]).set_index("date")
            out = f if out is None else out.join(f, how="outer")
        return out
    gp, gc = gas_sheet(raw / "eia_gas_res_price_m.xls"), gas_sheet(raw / "eia_gas_res_cons_m.xls")
    def state_of(col):
        m = re.search(r"^(.*?) (Price of Natural Gas Delivered to Residential|Natural Gas Residential Consumption)", col)
        return m.group(1).strip() if m else None
    gp.columns = [state_of(c) for c in gp.columns]; gc.columns = [state_of(c) for c in gc.columns]
    gp = gp.loc[:, [c for c in gp.columns if c]]; gc = gc.loc[:, [c for c in gc.columns if c]]
    abbr = {'Alabama':'AL','Alaska':'AK','Arizona':'AZ','Arkansas':'AR','California':'CA','Colorado':'CO','Connecticut':'CT','Delaware':'DE','District of Columbia':'DC','Florida':'FL','Georgia':'GA','Hawaii':'HI','Idaho':'ID','Illinois':'IL','Indiana':'IN','Iowa':'IA','Kansas':'KS','Kentucky':'KY','Louisiana':'LA','Maine':'ME','Maryland':'MD','Massachusetts':'MA','Michigan':'MI','Minnesota':'MN','Mississippi':'MS','Missouri':'MO','Montana':'MT','Nebraska':'NE','Nevada':'NV','New Hampshire':'NH','New Jersey':'NJ','New Mexico':'NM','New York':'NY','North Carolina':'NC','North Dakota':'ND','Ohio':'OH','Oklahoma':'OK','Oregon':'OR','Pennsylvania':'PA','Rhode Island':'RI','South Carolina':'SC','South Dakota':'SD','Tennessee':'TN','Texas':'TX','Utah':'UT','Vermont':'VT','Virginia':'VA','Washington':'WA','West Virginia':'WV','Wisconsin':'WI','Wyoming':'WY'}
    windows = {"base": (202101, 202112), "peak": (202201, 202212), "latest": (202509, 202608)}
    labels = {"peak": "2022", "latest": "Sep 2025-Aug 2026"}
    gym = gp.index.year * 100 + gp.index.month
    def months_ok(full, lo, hi):
        """Calendar months with a gas price and a gas volume in the window."""
        if full not in gp.columns or full not in gc.columns: return set()
        ok = gp[full].notna() & gc[full].reindex(gp.index).notna() & (gym >= lo) & (gym <= hi)
        return set(gp.index.month[ok])
    def eprice(st, lo, hi, months):
        s = el[(el.state == st) & (el.ym >= lo) & (el.ym <= hi) & el.month.isin(months)]
        return s.rev.sum() / s.mwh.sum() * 100 if len(s) else np.nan   # cents/kWh, sales-weighted
    def gprice(full, lo, hi, months):
        sel = (gym >= lo) & (gym <= hi) & np.isin(gp.index.month, list(months))
        p = gp.loc[sel, full]; c = gc[full].reindex(p.index)
        return (p * c).sum() / c.sum()                                  # volume-weighted
    rows = []
    for full, st in abbr.items():
        for w in ("peak", "latest"):
            # EIA withholds some state-months; compare the same calendar months in both windows
            months = months_ok(full, *windows["base"]) & months_ok(full, *windows[w])
            if len(months) < 9: continue
            e0, g0 = eprice(st, *windows["base"], months), gprice(full, *windows["base"], months)
            e1, g1 = eprice(st, *windows[w], months), gprice(full, *windows[w], months)
            if not all(np.isfinite([e0, e1, g0, g1])): continue
            # $/thousand cubic feet -> cents/kWh at 1,037 Btu per cubic foot
            k = 100 / (1.037e6 / 3412.14)
            rows.append(dict(source="EIA", geo=st, elec_band="residential", period=w, period_label=labels[w], months=len(months),
                             elec_multiple=e1 / e0, gas_multiple=g1 / g0,
                             price_ratio_base=e0 / (g0 * k), price_ratio=e1 / (g1 * k)))
    d = pd.DataFrame(rows); d["relative_move"] = d.elec_multiple / d.gas_multiple
    return d

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE.parent / "data/retail/raw", help="Eurostat and EIA source files")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the calculated table and summary")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    eu, us = eurostat(args.raw), eia(args.raw)
    allr = pd.concat([eu, us], ignore_index=True)
    allr.to_csv(args.output / "retail_relative_price_moves.csv", index=False, float_format="%.4f")
    summ = {}
    def stats(d):
        r = d.relative_move
        return dict(n=int(len(d)), gas_led=int((r < 1).sum()), electricity_led=int((r > 1).sum()),
                    median=round(float(r.median()), 3), q25=round(float(r.quantile(.25)), 3), q75=round(float(r.quantile(.75)), 3),
                    min=[d.loc[r.idxmin(), "geo"], round(float(r.min()), 3)], max=[d.loc[r.idxmax(), "geo"], round(float(r.max()), 3)])
    main = eu[(eu.elec_band == "typical") & eu.eu27]
    for p in PERIODS:
        m = main[main.period == p]
        summ[f"EU27_{p}"] = stats(m)
        summ[f"EU27_{p}_gas_heating_10pct"] = stats(m[m.gas_share_heat >= 0.10])
        hi = eu[(eu.elec_band == "high") & eu.eu27 & (eu.period == p)]
        summ[f"EU27_{p}_high_band"] = stats(hi)
    for p in ("peak", "latest"):
        summ[f"US_{p}"] = stats(us[us.period == p])
    with (args.output / "retail_strip_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summ, stream, indent=1)
    print(f"Wrote {len(allr)} relative price moves to {args.output}")
