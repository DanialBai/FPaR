"""Check the manuscript results directly from public neighbourhood and system records."""

import json

import numpy as np
import pandas as pd


def verify_countries(data):
    """Rerank neighbourhoods independently, including stable handling of equal burdens."""
    for country, filename, key, gas, electric, identifier, group, published in (
        ("France", "france/results/france_neighbourhoods.csv", "departement", "G", "E", "iris",
         "primary", "france/results/france_summary.json"),
        ("United States", "us/results/us_tracts_in_systems.csv", "county", "Gb", "Eb", "FIP",
         "below_30pct_ami", "us/results/us_summary.json"),
    ):
        areas = pd.read_csv(data / filename, dtype={key: str, identifier: str})
        if areas[identifier].isna().any() or areas[identifier].duplicated().any():
            raise ValueError(f"{country}: missing or repeated neighbourhood identifiers")
        summary = json.loads((data / published).read_text(encoding="utf-8"))[group]
        systems = []
        for code, local in areas.groupby(key):
            n = len(local)
            if n < 20:
                continue
            k = (n + 3) // 4
            g, e = local[gas].to_numpy(), local[electric].to_numpy()
            def quarter(cost):
                return np.argsort(-cost, kind="stable")[:k]
            base = quarter(g + e)
            turnover = [1 - np.intersect1d(base, quarter(cost)).size / k for cost in (3 * g + e, g + 3 * e)]
            systems.append((code, n, *turnover))
        actual = pd.DataFrame(systems, columns=[key, "n", "gas_x3", "electricity_x3"]).set_index(key).sort_index()
        systems_file = "france/results/france_systems.csv" if country == "France" else "us/results/us_counties.csv"
        expected = pd.read_csv(data / systems_file, dtype={key: str}).set_index(key).sort_index()
        if len(actual) != summary["systems"] or not actual.index.equals(expected.index):
            raise ValueError(f"{country}: published system membership differs")
        fields = ["gas_x3", "electricity_x3"]
        np.testing.assert_allclose(actual[fields], expected[fields], atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual[fields].mean(), [summary["mean_replaced"][f] for f in fields], atol=1e-12, rtol=0)
        print(f"{country}: {len(actual):,} systems, {actual.n.sum():,} neighbourhoods. "
              f"Gas/electricity turnover {100 * actual.gas_x3.mean():.1f}% / {100 * actual.electricity_x3.mean():.1f}%.")


def verify_england(data, frame):
    result = json.loads((data / "summaries/v1_results.json").read_text(encoding="utf-8"))
    a = frame.loc[frame.assessable].copy()
    core = int(frame.core_properties.sum())
    if (len(frame), frame.ladcd.nunique(), core, len(a)) != (33755, 296, 15890923, 32398):
        raise ValueError("English geography or sample size differs from the release")
    for state in ("S0", "S3", "S4", "S6c", "S7"):
        np.testing.assert_allclose(frame["above10_" + state].sum() / core, result["national"][state]["reach"], atol=1e-12)
    cols = ["fpar90", "p90_S7", "official_fuel_poverty_rate"]
    cuts = a.groupby("ladcd")[cols].transform("quantile", q=.75)
    upper = a[cols].ge(cuts)
    earlier = upper.fpar90 & ~upper.official_fuel_poverty_rate
    latest = upper.p90_S7 & ~upper.official_fuel_poverty_rate
    counts = {"same": int((earlier & latest).sum()), "new": int((~earlier & latest).sum()),
              "dropped": int((earlier & ~latest).sum()), "hidden_S7": int(latest.sum())}
    if counts != result["s7_vs_reference"] or not earlier.equals(a.reference_hidden.astype(bool)):
        raise ValueError("English hotspot membership differs from the published crisis comparison")
    hidden = result["hidden_breakdown"]["crisis_exposure_vs_published"]
    np.testing.assert_allclose(earlier.sum() / upper.fpar90.sum(), hidden["hidden_share"], atol=1e-12)
    rule = pd.read_csv(data / "derived/official-rule-neighbourhoods.csv").set_index("lsoa21cd").loc[a.lsoa21cd]
    rule_upper = rule.rule_rate.ge(rule.rule_rate.groupby(a.ladcd.to_numpy()).transform("quantile", q=.75)).to_numpy()
    np.testing.assert_allclose((upper.fpar90 & ~rule_upper).sum() / upper.fpar90.sum(),
                               result["hidden_breakdown"]["crisis_exposure_vs_rule"]["hidden_share"], atol=1e-12)
    print(f"England: {core:,} homes, {int(earlier.sum()):,} earlier hotspots and {int(latest.sum()):,} in 2027. "
          f"{counts['new']} new, {counts['dropped']} dropped.")
