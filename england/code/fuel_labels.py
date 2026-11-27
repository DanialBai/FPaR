"""Conservative aliases for technical descriptions observed in the national EPC archive."""

import pandas as pd


# Plain legacy commodities can describe communal supply. Require an explicit individual
# space-heating description, or label the identified community system separately.
PLAIN = {
    "mains gas": "mains_gas", "electricity": "electricity", "oil": "heating_oil",
    "heating oil": "heating_oil", "lpg": "lpg", "house coal": "solid_fuel_or_biomass",
    "coal": "solid_fuel_or_biomass", "wood pellets": "solid_fuel_or_biomass",
}
COMMUNITY = r"communit|communal|district heat|heat network|cymuned"
INDIVIDUAL = r"boiler|radiator|storage heat|room heat|underfloor|warm air|electric heat|heat pump|range cooker|celling heat|ceiling heat|portable electric"


def main_carriers(master, fuels):
    values = master.main_fuel.astype("string")
    exact = values.map(fuels.canonical_price_carrier).astype("string")
    raw = values.str.strip().str.casefold()
    description = master.mainheat_description.astype("string").str.strip().str.casefold()
    plain = raw.map(PLAIN)
    missing = exact.isna()
    community = description.str.contains(COMMUNITY, regex=True, na=False)
    individual = description.str.contains(INDIVIDUAL, regex=True, na=False) & ~community
    result = exact.copy()
    labelled_network = raw.str.contains(r"\(community\)|^community heating schemes:", regex=True, na=False)
    result.loc[missing & (labelled_network | (plain.notna() & community))] = "heat_network_or_community"
    solid_label = raw.str.startswith("solid fuel:", na=False)
    result.loc[missing & solid_label & ~labelled_network] = "solid_fuel_or_biomass"
    use = missing & plain.notna() & individual
    result.loc[use] = plain.loc[use]
    return result.fillna("unknown"), exact.notna(), missing & result.isna()


def hotwater_labels(data, hot):
    original = data.hotwater_description.astype("string")
    known = set(hot.raw_hotwater_description)
    exact = original.isna() | original.isin(known)
    lookup = {value.casefold(): value for value in known}
    # Restore bilingual and reordered descriptions only when the reviewed base
    # has a single carrier action and all remaining terms are known modifiers.
    reviewed = hot.copy()
    reviewed["base"] = reviewed.raw_hotwater_description.str.casefold().str.split(",").str[0].str.strip()
    equivalents = {base: group.raw_hotwater_description.iloc[0] for base, group in reviewed.groupby("base")
                   if group.mapping_action.nunique() == 1}
    qualifiers = {"no cylinder thermostat", "plus solar", "flue gas heat recovery", "waste water heat recovery",
                  "standard tariff", "off-peak", "dual tariff"}
    def resolve(text):
        text = " ".join(text.split("|", 1)[0].casefold().strip().split())
        text = text.replace("no cylinderstat", "no cylinder thermostat").replace("no cylinder stat", "no cylinder thermostat")
        if text in lookup:
            return lookup[text]
        terms = [term.strip() for term in text.split(",")]
        base = {"from community scheme": "community scheme", "community heat pump": "community scheme"}.get(terms[0], terms[0])
        if set(terms[1:]).issubset(qualifiers):
            return equivalents.get(base)
        return None
    repaired = original.map({v: resolve(v) for v in original.loc[~exact].dropna().unique()}).astype("string")
    normalized = original.where(exact, repaired)
    return normalized, exact, original.notna() & normalized.isna()
