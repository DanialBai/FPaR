"""Select latest known English properties and apply the published cost and fuel rules by LAD."""

import argparse
from collections import Counter
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from epc_foundation.config import NUMERIC_FIELDS, REQUIRED_ANALYTICAL_FIELDS, SNAPSHOT_DATE
from epc_foundation.geography import attach_geography
from epc_foundation.identity import resolve_property_identity
from epc_foundation.normalise import (coalesce_certificate_datetime, normalize_address_component,
                                      normalize_postcode, normalize_uprn)
from epc_foundation.samples import build_analytical_master
from epc_foundation.selection import build_hard_exclusion_flags, derive_sample_time_flags, select_latest_certificate
from fuel_labels import hotwater_labels, main_carriers
from six_area_price_spine.carriers import load_carrier_crosswalk
from six_area_required_cost.eligibility import classify_eligibility, inspect_price_availability
from six_area_required_cost.sap import build_required_cost_baseline, load_method_registry
from six_area_required_cost.services import build_service_weights, load_service_fuel_crosswalk


IDENTITY = ["certificate_number", "address1", "address2", "address3", "address", "postcode", "uprn",
            "lodgement_datetime", "lodgement_date", "inspection_date", "source_row_number"]
SOURCE = sorted((set(REQUIRED_ANALYTICAL_FIELDS) - {"property_id", "source_lad_code", "postcode_norm", "lsoa21cd",
                 "msoa21cd", "ladcd", "effective_lodgement_date"}) | set(NUMERIC_FIELDS) | {
                    "certificate_number", "postcode", "uprn", "mainheat_description", "hotwater_description", "mains_gas_flag", "energy_tariff",
                    "secondheat_description", "mechanical_ventilation", "solar_water_heating_flag", "photo_supply",
                    "wind_turbine_count", "report_type", "built_form", "tenure", "construction_age_band"})
PARAMETERS = ["weight_mains_gas", "weight_electricity", "gas_meter_exposure_flag", "electricity_meter_exposure_flag"]


def map_unique(series, normalizer):
    return series.map({v: normalizer(v) for v in series.dropna().unique()}).astype("string")


def identity_history(files, lad):
    rows = []
    for path in files:
        data = pq.ParquetFile(path).read(columns=IDENTITY).to_pandas()
        data["source_lad_code"] = lad
        year = int(path.parent.parent.name)
        if data.source_row_number.max() >= 100000000:
            raise ValueError("Unexpected annual row-number range")
        data["source_row_number"] += year * 100000000
        pc = map_unique(data.postcode, normalize_postcode)
        address = map_unique(data.address1, normalize_address_component)
        for col in ("address2", "address3"):
            aux = map_unique(data[col], normalize_address_component)
            address = (address + "|" + aux).fillna(address).fillna(aux)
        address = address.fillna(map_unique(data.address, normalize_address_component))
        data["address_key"] = pc + "|" + address
        data["uprn_norm"] = map_unique(data.uprn, normalize_uprn)
        data["effective_lodgement_date"] = coalesce_certificate_datetime(data)
        data["certificate_number"] = data.certificate_number.str.strip()
        rows.append(data[["source_lad_code", "source_row_number", "address_key", "uprn_norm", "effective_lodgement_date",
                          "lodgement_datetime", "certificate_number"]])
    hist = pd.concat(rows, ignore_index=True)
    if hist.certificate_number.isna().any() or not hist.certificate_number.is_unique:
        raise ValueError("Missing or repeated certificate identifier within a source LAD")
    def latest(events, name):
        if events.empty:
            return pd.Series(dtype="string", name=name, index=pd.Index([], name="certificate_number"))
        identifiers, _, _ = resolve_property_identity(events)
        history = events[["certificate_number", "lodgement_datetime", "effective_lodgement_date"]].merge(
            identifiers[["certificate_number", "property_id"]], on="certificate_number", validate="one_to_one")
        selected = select_latest_certificate(history, snapshot_date=SNAPSHOT_DATE)
        return selected.set_index("certificate_number").property_id.rename(name)

    common = hist[hist.effective_lodgement_date.ge("2012-04-01")]
    primary = latest(common, "primary_property_id")
    archive = latest(hist, "archive_property_id")
    union = pd.concat([primary, archive], axis=1).join(hist.set_index("certificate_number").effective_lodgement_date)
    totals = {"certificate_histories": len(hist), "common_window_certificate_histories": len(common),
              "primary_selected": len(primary), "archive_selected": len(archive), "selected_properties": len(union)}
    return union, totals


def build(root, lad):
    work = root / "intermediate"
    raw = root / "raw" / "context"
    geography = work / "geography"
    parent = work / "housing-windows"
    parent.mkdir(exist_ok=True)
    final = parent / lad
    if (final / "inventory.json").is_file():
        return
    out = Path(tempfile.mkdtemp(prefix="." + lad + "-", dir=parent))
    aliases = json.loads((geography / "source-lads.json").read_text())[lad]
    files = sorted(path for code in aliases for path in (work / "certificates").glob(
        "[0-9][0-9][0-9][0-9]/local_authority=" + code + "/*.parquet"))
    years = {int(path.name) for path in (work / "certificates").glob("[0-9][0-9][0-9][0-9]") if (path / "inventory.json").is_file()}
    if years != set(range(2008, 2027)) or not files:
        raise ValueError("Incomplete annual panels or empty source LAD " + lad)
    lookup = pd.read_parquet(geography / (lad + ".parquet"))
    registry = load_method_registry(raw / "required_cost_method_registry.csv")
    fuels = load_carrier_crosswalk(raw / "epc_main_fuel_price_carrier_crosswalk.csv").set_index("raw_main_fuel")
    hot = load_service_fuel_crosswalk(raw / "epc_hot_water_service_fuel_crosswalk.csv")
    prices = inspect_price_availability(pd.read_csv(raw / "regional_price_spine.csv"),
                                       pd.read_csv(raw / "six_lad_common_price_spine.csv"),
                                       pd.read_csv(raw / "scenario_registry.csv"))
    if len(prices.actual_complete_regions) != 14 or not prices.common_complete:
        raise ValueError("Incomplete source tariff keys")
    selected, totals = identity_history(files, lad)
    numbers = Counter(totals)
    unknown_fuel, unknown_hot, reasons = Counter(), Counter(), Counter()
    housing = []
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=SOURCE, batch_size=30000):
            data = batch.to_pandas()
            data["certificate_number"] = data.certificate_number.str.strip()
            data = data[data.certificate_number.isin(selected.index)].copy()
            if data.empty:
                continue
            data = data.join(selected, on="certificate_number", validate="one_to_one")
            # Score a selected certificate once even if its property identity differs
            # across windows. Replace the temporary join key with both hashed IDs below.
            data["property_id"] = data.certificate_number
            for field in NUMERIC_FIELDS:
                data[field] = pd.to_numeric(data[field], errors="coerce").astype(float)
            data["source_lad_code"] = lad
            data["postcode_norm"] = map_unique(data.postcode, normalize_postcode)
            data["uprn_norm"] = map_unique(data.uprn, normalize_uprn)
            data = build_hard_exclusion_flags(derive_sample_time_flags(data, snapshot_date=SNAPSHOT_DATE))
            accepted = attach_geography(data, lookup)
            master, hard, geox, missing = build_analytical_master(accepted)
            numbers.update({"hard_excluded": len(hard), "out_of_scope_or_missing_postcode_geography": len(geox),
                            "missing_required_fields": len(missing), "coverage_properties": len(master)})
            if master.empty:
                continue
            bridge = master[["property_id", "ofgem_region"]].copy()
            carrier, exact_fuel, unmapped_fuel = main_carriers(master, fuels)
            bridge["canonical_price_carrier"] = carrier
            unknown_fuel.update(master.loc[unmapped_fuel, "main_fuel"].dropna().value_counts().to_dict())
            mapped_hw, exact_hw, unmapped_hw = hotwater_labels(master, hot)
            unknown_hot.update(master.loc[unmapped_hw, "hotwater_description"].value_counts().to_dict())
            master["exact_source_labels"] = exact_fuel & (exact_hw | master.hot_water_cost_current.eq(0))
            master["hotwater_description"] = mapped_hw
            base = build_required_cost_baseline(master.drop(columns=["ofgem_region"]), registry)
            service = build_service_weights(master, bridge, hot)
            eligibility = classify_eligibility(base, service, bridge, prices)
            reasons.update(eligibility.eligibility_partition.value_counts().to_dict())
            panel = eligibility[["property_id", "lsoa21cd", "core_scenario_eligible", "structural_required_cost_index_s0",
                                 "canonical_price_carrier"]].merge(service[["property_id", *PARAMETERS]],
                                 on="property_id", validate="one_to_one").merge(
                master[["property_id", "primary_property_id", "archive_property_id", "exact_source_labels",
                        "ofgem_region", "current_energy_rating", "property_type", "construction_age_band",
                        "tenure", "total_floor_area", "sample_valid10", "sample_strict_uprn"]], on="property_id", validate="one_to_one")
            housing.append(panel)
    if numbers["selected_properties"] != sum(numbers[c] for c in ("hard_excluded", "out_of_scope_or_missing_postcode_geography",
                                                                  "missing_required_fields", "coverage_properties")):
        raise ValueError("Selection attrition did not reconcile")
    if not housing:
        raise ValueError("No covered homes in " + lad)
    panel = pd.concat(housing, ignore_index=True)
    if len(panel) != numbers["coverage_properties"] or not panel.property_id.is_unique:
        raise ValueError("Housing denominator did not reconcile")
    for window in ("primary", "archive"):
        ids = panel[window + "_property_id"].dropna()
        if not ids.is_unique:
            raise ValueError("Duplicate dwelling within " + window)
        numbers[window + "_coverage_properties"] = len(ids)
        numbers[window + "_cost_eligible"] = int(panel.loc[ids.index, "core_scenario_eligible"].sum())
    panel.drop(columns="property_id").to_parquet(out / "properties.parquet", index=False, compression="zstd")
    result = {"lad": lad, **numbers, "eligibility": dict(reasons), "unmapped_main_fuels": dict(unknown_fuel),
              "unmapped_hotwater": dict(unknown_hot)}
    (out / "inventory.json").write_text(json.dumps(result, indent=2))
    out.rename(final)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lad")
    group.add_argument("--index", type=int)
    args = parser.parse_args()
    lad = args.lad or (args.root / "intermediate/geography/lads.txt").read_text().splitlines()[args.index]
    build(args.root, lad)
