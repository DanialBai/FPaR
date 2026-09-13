"""Independent read-only WP3 validation without production-calculator imports."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


CORE_SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S6a", "S6b", "S6c")
OIL_SCENARIOS = ("S0-oil", "S5")
PAYMENTS = ("Direct Debit", "Standard Credit", "Prepayment")
GEOGRAPHIES = ("actual_region", "six_lad_common_reference")
SUPPORTED = ("mains_gas", "electricity", "heating_oil")
SAMPLE_FLAGS = (
    "sample_coverage",
    "sample_valid10",
    "sample_strict_uprn",
    "sample_valid10_strict_uprn",
)


@dataclass(frozen=True)
class IndependentCheck:
    check_id: str
    status: str
    actual: str
    expected: str
    message: str
    tolerance: str = ""


def _sha256(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(
    check_id: str,
    passed: bool,
    actual: object,
    expected: object,
    message: str,
    tolerance: str = "",
) -> IndependentCheck:
    return IndependentCheck(
        check_id,
        "PASS" if passed else "FAIL",
        str(actual),
        str(expected),
        message,
        tolerance,
    )


def _exception_check(check_id: str, exc: BaseException, message: str) -> IndependentCheck:
    return _check(check_id, False, repr(exc), "successful reconstruction", message)


def _trusted_file(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve(strict=True)
    candidate.relative_to(root)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"untrusted source path: {relative}")
    forbidden = (
        "all_splits_income_scenarios.xlsx",
        "baseline_modelling_extract",
        "fuel_price_shock_scenarios_v1",
        "fuel_price_shock_scenarios_v2",
        "risk_metric_layer_v1",
        "risk_metric_layer_lambda_free_v2",
        "paper1_core_results_v1",
        "paper1_core_results_v2",
    )
    lowered = candidate.as_posix().casefold()
    if any(token.casefold() in lowered for token in forbidden):
        raise ValueError("legacy path in source manifest")
    return candidate


def _source_paths(
    root: Path, trusted: Path
) -> tuple[IndependentCheck, dict[str, Path]]:
    source = pd.read_csv(root / "qa/source_manifest.csv", dtype="string")
    if source["source_id"].isna().any() or source["source_id"].duplicated().any():
        return (
            _check(
                "independent_trusted_inputs",
                False,
                "missing or duplicate source IDs",
                "unique source IDs",
                "Every trusted input must have one receipt.",
            ),
            {},
        )
    paths: dict[str, Path] = {}
    errors = []
    for row in source.itertuples(index=False):
        try:
            path = _trusted_file(trusted, str(row.relative_path))
            if path.stat().st_size != int(row.byte_size) or _sha256(path) != str(row.sha256):
                errors.append(str(row.source_id))
            else:
                paths[str(row.source_id)] = path
        except Exception:
            errors.append(str(row.source_id))
    return (
        _check(
            "independent_trusted_inputs",
            not errors,
            sorted(errors),
            "all source hashes",
            "Every trusted input is independently re-resolved and rehashed.",
        ),
        paths,
    )


def _manifest_check(root: Path) -> IndependentCheck:
    manifest_path = root / "qa/run_manifest.json"
    if not manifest_path.exists():
        return _check(
            "independent_run_manifest",
            True,
            "pre-manifest validation",
            "manifest optional before finalisation",
            "Temporary content can be validated before manifest finalisation.",
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = manifest.get("artifact_hashes", {})
    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    declared_files = set(hashes)
    mismatches = [
        relative
        for relative, expected in hashes.items()
        if not (root / relative).is_file() or _sha256(root / relative) != expected
    ]
    extra_or_missing = sorted(actual_files ^ declared_files)
    passed = not mismatches and not extra_or_missing
    return _check(
        "independent_run_manifest",
        passed,
        {"hash_mismatch": mismatches, "tree_mismatch": extra_or_missing},
        "exact final-byte artifact tree",
        "Run-manifest hashes and membership are independently recomputed.",
    )


def _baseline_checks(
    root: Path, foundation_path: Path
) -> tuple[IndependentCheck, pd.DataFrame]:
    baseline = pd.read_parquet(root / "analytical/property_required_cost_baseline.parquet")
    source = pd.read_parquet(
        foundation_path,
        columns=[
            "property_id",
            "report_type",
            "effective_lodgement_date",
            "current_energy_efficiency",
            "total_floor_area",
        ],
    )
    joined = baseline.merge(
        source,
        on="property_id",
        validate="one_to_one",
        suffixes=("_published", "_source"),
    )
    source_identity = len(joined) == len(baseline) == len(source)
    report = pd.to_numeric(joined["report_type_source"], errors="coerce")
    date = pd.to_datetime(joined["effective_lodgement_date_source"], errors="coerce")
    method = np.select(
        [
            report.eq(2) & date.lt(pd.Timestamp("2025-06-15")),
            report.eq(2) & date.ge(pd.Timestamp("2025-06-15")),
            report.eq(3) & date.lt(pd.Timestamp("2022-06-15")),
            report.eq(3) & date.ge(pd.Timestamp("2022-06-15")),
        ],
        [
            "rdsap_2012_inferred",
            "rdsap_10_inferred",
            "sap_2012_inferred",
            "sap_10_inferred",
        ],
        default="invalid",
    )
    uncertain = (
        report.eq(3)
        & date.ge(pd.Timestamp("2022-06-15"))
        & date.le(pd.Timestamp("2023-06-15"))
    )
    method_ok = (
        source_identity
        and np.array_equal(
            method.astype(str),
            joined["inferred_method_class"].astype(str).to_numpy(),
        )
        and np.array_equal(
            uncertain.to_numpy(dtype=bool),
            joined["sap_version_transition_uncertain"].to_numpy(dtype=bool),
        )
    )
    rating = pd.to_numeric(
        joined["current_energy_efficiency"], errors="coerce"
    ).to_numpy(dtype=float)
    floor = pd.to_numeric(
        joined["total_floor_area_source"], errors="coerce"
    ).to_numpy(dtype=float)
    family_2012 = np.isin(method, ["rdsap_2012_inferred", "sap_2012_inferred"])
    linear = rating >= np.where(family_2012, 52.0, 44.0)
    ecf = np.where(
        family_2012,
        np.where(
            linear,
            (100.0 - rating) / 13.95,
            10.0 ** ((117.0 - rating) / 121.0),
        ),
        np.where(
            linear,
            (100.0 - rating) / 16.21,
            10.0 ** ((108.8 - rating) / 120.5),
        ),
    )
    deflator = np.where(np.asarray(method) == "sap_10_inferred", 0.36, 0.42)
    cost = ecf * (floor + 45.0) / deflator
    ecf_error = float(
        np.max(
            np.abs(ecf - joined["energy_cost_factor"].to_numpy(dtype=float))
        )
    )
    cost_error = float(
        np.max(
            np.abs(
                cost
                - joined["structural_required_cost_index_s0"].to_numpy(dtype=float)
            )
        )
    )
    published_rating = pd.to_numeric(
        joined["published_eer_integer"], errors="coerce"
    ).to_numpy(dtype=float)
    formula_ok = (
        method_ok
        and np.array_equal(rating, published_rating, equal_nan=True)
        and ecf_error <= 1e-10
        and cost_error <= 1e-8
        and int((rating == 100).sum())
        == int(joined["sap_zero_cost_flag"].sum())
        and joined.loc[
            joined["sap_zero_cost_flag"], "structural_required_cost_index_s0"
        ].eq(0).all()
    )
    return (
        _check(
            "independent_baseline_formula",
            formula_ok,
            f"source={source_identity}; method={method_ok}; ecf={ecf_error}; cost={cost_error}",
            "source/method exact; errors <= 1e-10/1e-8",
            "Method cut-offs and integer-score inversion are independently reconstructed from the EPC source.",
            "ECF 1e-10; cost 1e-8",
        ),
        baseline,
    )


def _reason_codes(masks: list[tuple[str, pd.Series]], index: pd.Index) -> pd.Series:
    buckets = [[] for _ in range(len(index))]
    for code, mask in masks:
        for position in np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False)):
            buckets[int(position)].append(code)
    return pd.Series(
        ["|".join(sorted(set(values))) for values in buckets],
        index=index,
        dtype="string",
    )


def _service_check(
    root: Path,
    foundation_path: Path,
    bridge_path: Path,
    crosswalk_path: Path,
) -> tuple[IndependentCheck, pd.DataFrame, pd.DataFrame]:
    weights = pd.read_parquet(root / "analytical/property_service_fuel_weights.parquet")
    source_columns = [
        "property_id",
        "heating_cost_current",
        "hot_water_cost_current",
        "lighting_cost_current",
        "hotwater_description",
        "mains_gas_flag",
        "energy_tariff",
        "secondheat_description",
        "mechanical_ventilation",
        "solar_water_heating_flag",
        "photo_supply",
        "wind_turbine_count",
    ]
    source = pd.read_parquet(foundation_path, columns=source_columns)
    bridge = pd.read_parquet(
        bridge_path, columns=["property_id", "canonical_price_carrier", "ofgem_region"]
    )
    crosswalk = pd.read_csv(crosswalk_path, dtype="string")
    frame = source.merge(bridge, on="property_id", validate="one_to_one").merge(
        weights,
        on="property_id",
        validate="one_to_one",
        suffixes=("_source", "_published"),
    )
    heating = pd.to_numeric(frame["heating_cost_current"], errors="coerce")
    hot = pd.to_numeric(frame["hot_water_cost_current"], errors="coerce")
    lighting = pd.to_numeric(frame["lighting_cost_current"], errors="coerce")
    components = pd.concat([heating, hot, lighting], axis=1)
    finite = components.notna().all(axis=1) & np.isfinite(components).all(axis=1)
    nonnegative = components.ge(0).all(axis=1)
    valid_components = finite & nonnegative
    total = components.sum(axis=1, min_count=3)
    main = frame["canonical_price_carrier"].fillna("unknown").astype("string")
    description = frame["hotwater_description"].astype("string")
    action = description.map(
        crosswalk.set_index("raw_hotwater_description")["mapping_action"]
    ).astype("string")
    hot_carrier = pd.Series("unknown", index=frame.index, dtype="string")
    hot_carrier.loc[action.eq("main_carrier")] = main.loc[action.eq("main_carrier")]
    gas_evidence = main.eq("mains_gas") | frame["mains_gas_flag"].astype("string").str.upper().eq("Y")
    hot_carrier.loc[action.eq("mains_gas_if_evidence") & gas_evidence] = "mains_gas"
    hot_carrier.loc[action.eq("heating_oil_if_main") & main.eq("heating_oil")] = "heating_oil"
    direct = action.isin(
        ["electricity", "heat_network_or_community", "solid_fuel_or_biomass", "unknown"]
    )
    hot_carrier.loc[direct] = action.loc[direct]
    hot_carrier.loc[description.isna()] = "unknown"
    allocations = {
        "mains_gas": pd.Series(0.0, index=frame.index),
        "electricity": pd.Series(0.0, index=frame.index),
        "heating_oil": pd.Series(0.0, index=frame.index),
        "unsupported": pd.Series(0.0, index=frame.index),
    }
    for cost, carrier in (
        (heating, main),
        (hot, hot_carrier),
        (lighting, pd.Series("electricity", index=frame.index, dtype="string")),
    ):
        for name in SUPPORTED:
            allocations[name] += cost.where(carrier.eq(name), 0.0)
        allocations["unsupported"] += cost.where(~carrier.isin(SUPPORTED), 0.0)
    positive = valid_components & total.gt(0)
    reconstructed_weights = {
        name: allocations[name].div(total).where(positive) for name in allocations
    }
    unknown_positive = (main.eq("unknown") & heating.gt(0)) | (
        hot_carrier.eq("unknown") & hot.gt(0)
    )
    unsupported_positive = (~main.isin((*SUPPORTED, "unknown")) & heating.gt(0)) | (
        ~hot_carrier.isin((*SUPPORTED, "unknown")) & hot.gt(0)
    )
    reasons = _reason_codes(
        [
            ("component_missing_or_nonfinite", ~finite),
            ("component_negative", finite & ~nonnegative),
            ("component_weight_total_nonpositive", valid_components & total.le(0)),
            ("service_mapping_unknown", valid_components & unknown_positive),
            ("service_carrier_unsupported", valid_components & unsupported_positive),
        ],
        frame.index,
    )
    status = pd.Series("complete_supported", index=frame.index, dtype="string")
    status.loc[~valid_components | total.le(0)] = "invalid_components"
    status.loc[valid_components & total.gt(0) & (unknown_positive | unsupported_positive)] = "partial_or_unsupported"
    expected_gas_meter = positive & (
        main.eq("mains_gas") | (hot.gt(0) & hot_carrier.eq("mains_gas"))
    )
    expected_electricity_meter = positive
    carrier_errors = int(
        (frame["heating_service_carrier"].astype("string") != main).sum()
        + (frame["hot_water_service_carrier"].astype("string") != hot_carrier).sum()
        + (~frame["lighting_service_carrier"].astype("string").eq("electricity")).sum()
    )
    component_error = float(
        np.nanmax(
            np.abs(
                np.column_stack(
                    [
                        heating - frame["heating_component_cost"],
                        hot - frame["hot_water_component_cost"],
                        lighting - frame["lighting_component_cost"],
                        total - frame["component_cost_total"],
                    ]
                )
            )
        )
    )
    max_weight_error = 0.0
    for name, expected in reconstructed_weights.items():
        observed = frame[f"weight_{name}"]
        mismatch = expected.isna() ^ observed.isna()
        if mismatch.any():
            max_weight_error = math.inf
        difference = (expected - observed).abs().dropna()
        if not difference.empty:
            max_weight_error = max(max_weight_error, float(difference.max()))
    meter_error = int(
        (expected_gas_meter != frame["gas_meter_exposure_flag"]).sum()
        + (expected_electricity_meter != frame["electricity_meter_exposure_flag"]).sum()
    )
    mapping_error = int(
        (status != frame["service_mapping_status"].astype("string")).sum()
        + (reasons != frame["service_mapping_reason_codes"].fillna("").astype("string")).sum()
    )
    passed = (
        len(frame) == len(source) == len(weights)
        and carrier_errors == 0
        and component_error <= 1e-10
        and max_weight_error <= 1e-12
        and meter_error == 0
        and mapping_error == 0
    )
    reconstructed = pd.DataFrame(
        {
            "property_id": frame["property_id"].astype("string"),
            "canonical_price_carrier": main,
            "ofgem_region": frame["ofgem_region"].astype("string"),
            "component_cost_total": total,
            "service_mapping_reason_codes": reasons,
            "service_mapping_status": status,
            "electricity_meter_exposure_flag": expected_electricity_meter,
            "gas_meter_exposure_flag": expected_gas_meter,
            **{f"weight_{name}": value for name, value in reconstructed_weights.items()},
        }
    )
    return (
        _check(
            "independent_service_weights",
            passed,
            f"carrier={carrier_errors}; component={component_error}; weights={max_weight_error}; meter={meter_error}; mapping={mapping_error}",
            "0; <=1e-10; <=1e-12; 0; 0",
            "The reviewed crosswalk, conditional actions, service totals, weights, and meter exposure are independently reconstructed.",
        ),
        weights,
        reconstructed,
    )


def _price_lookups(regional_path: Path, common_path: Path, registry_path: Path) -> dict:
    regional = pd.read_parquet(regional_path)
    common = pd.read_parquet(common_path)
    registry = pd.read_csv(registry_path)
    actual = regional.loc[
        regional["scenario_id"].isin(CORE_SCENARIOS)
        & regional["fuel"].isin(["electricity", "gas"])
    ]
    common_reference = common.loc[
        common["row_role"].eq("common_reference")
        & common["scenario_id"].isin(CORE_SCENARIOS)
        & common["fuel"].isin(["electricity", "gas"])
    ]
    actual_lookup = {
        (str(row.scenario_id), str(row.ofgem_region), str(row.payment_method), str(row.fuel)): (
            float(row.unit_rate_p_per_kwh_inc_vat),
            float(row.standing_p_per_day_inc_vat),
        )
        for row in actual.itertuples(index=False)
    }
    common_lookup = {
        (str(row.scenario_id), str(row.payment_method), str(row.fuel)): (
            float(row.unit_rate_p_per_kwh_inc_vat),
            float(row.standing_p_per_day_inc_vat),
        )
        for row in common_reference.itertuples(index=False)
    }
    oil_lookup = {
        str(row.scenario_id): float(row.oil_p_per_litre_inc_vat)
        for row in regional.loc[
            regional["scenario_id"].isin(OIL_SCENARIOS)
            & regional["fuel"].eq("heating_oil")
        ].itertuples(index=False)
    }
    roles = dict(
        zip(registry["scenario_id"].astype(str), registry["scenario_role"].astype(str))
    )
    return {"actual": actual_lookup, "common": common_lookup, "oil": oil_lookup, "roles": roles}


def _numeric_error(expected: np.ndarray, observed: pd.Series) -> float:
    expected_array = np.asarray(expected, dtype=float)
    observed_array = pd.to_numeric(observed, errors="coerce").to_numpy(dtype=float)
    if np.any(np.isnan(expected_array) ^ np.isnan(observed_array)):
        return math.inf
    finite = np.isfinite(expected_array) & np.isfinite(observed_array)
    if np.any(np.isfinite(expected_array) ^ np.isfinite(observed_array)):
        return math.inf
    return float(np.max(np.abs(expected_array[finite] - observed_array[finite]))) if finite.any() else 0.0


def _fact_formula_check(
    path: Path,
    *,
    expected_status: set[str],
    check_id: str,
    expected_rows: int | None,
    weights: pd.DataFrame,
    prices: dict,
    expected_property_ids: set[str] | None = None,
) -> IndependentCheck:
    columns = [
        "property_id", "scenario_family", "scenario_id", "scenario_role",
        "price_geography", "ofgem_region", "payment_method", "analysis_status",
        "canonical_price_carrier", "electricity_unit_ratio_vs_reference",
        "gas_unit_ratio_vs_reference", "oil_unit_ratio_vs_reference",
        "weight_electricity", "weight_mains_gas", "weight_heating_oil", "weight_unsupported",
        "delta_unit_electricity", "delta_unit_gas", "delta_unit_oil", "delta_unit_total",
        "delta_standing_electricity", "delta_standing_gas", "delta_standing_total",
        "structural_required_cost_index_s0", "scenario_cost_pre_floor", "delta_total_pre_floor",
        "zero_floor_adjustment", "zero_floor_applied_flag",
        "scenario_structural_required_cost_index", "scenario_absolute_change",
        "scenario_relative_change", "lower_bound_valid_flag",
    ]
    weight_lookup = weights.set_index("property_id")
    parquet = pq.ParquetFile(path)
    max_error = 0.0
    minimum = np.inf
    statuses: set[str] = set()
    scenario_counts: dict[tuple[str, str, str], int] = {}
    semantic_errors = 0
    reference_ids: set[str] = set()
    for batch in parquet.iter_batches(batch_size=500_000, columns=columns):
        frame = batch.to_pandas()
        statuses.update(frame["analysis_status"].dropna().astype(str))
        linked = weight_lookup.reindex(frame["property_id"].astype(str))
        if linked.index.isna().any() or linked["component_cost_total"].isna().all():
            semantic_errors += len(frame)
        for column in (
            "weight_electricity", "weight_mains_gas", "weight_heating_oil", "weight_unsupported"
        ):
            max_error = max(max_error, _numeric_error(linked[column].to_numpy(), frame[column]))
        max_error = max(
            max_error,
            _numeric_error(
                linked["structural_required_cost_index_s0"].to_numpy(),
                frame["structural_required_cost_index_s0"],
            ),
        )
        semantic_errors += int(
            (linked["canonical_price_carrier"].astype("string").to_numpy() != frame["canonical_price_carrier"].astype("string").to_numpy()).sum()
        )
        n = len(frame)
        ratio_e = np.ones(n)
        ratio_g = np.ones(n)
        ratio_o = np.full(n, np.nan)
        standing_e = np.zeros(n)
        standing_g = np.zeros(n)
        oil_rows = frame["scenario_id"].isin(OIL_SCENARIOS).to_numpy()
        core_rows = ~oil_rows
        for key, positions in frame.loc[core_rows].groupby(
            ["scenario_id", "price_geography", "payment_method", "ofgem_region"],
            dropna=False,
            sort=False,
        ).indices.items():
            scenario, geography, payment, region = key
            position_array = np.flatnonzero(core_rows)[np.asarray(positions, dtype=int)]
            if geography == "actual_region":
                e = prices["actual"][(str(scenario), str(region), str(payment), "electricity")]
                e0 = prices["actual"][("S0", str(region), str(payment), "electricity")]
                g = prices["actual"][(str(scenario), str(region), str(payment), "gas")]
                g0 = prices["actual"][("S0", str(region), str(payment), "gas")]
            elif geography == "six_lad_common_reference":
                e = prices["common"][(str(scenario), str(payment), "electricity")]
                e0 = prices["common"][("S0", str(payment), "electricity")]
                g = prices["common"][(str(scenario), str(payment), "gas")]
                g0 = prices["common"][("S0", str(payment), "gas")]
            else:
                semantic_errors += len(position_array)
                continue
            ratio_e[position_array] = e[0] / e0[0]
            ratio_g[position_array] = g[0] / g0[0]
            standing_e[position_array] = 3.65 * (e[1] - e0[1])
            standing_g[position_array] = 3.65 * (g[1] - g0[1])
        for scenario, positions in frame.loc[oil_rows].groupby("scenario_id", sort=False).indices.items():
            position_array = np.flatnonzero(oil_rows)[np.asarray(positions, dtype=int)]
            ratio_o[position_array] = prices["oil"][str(scenario)] / prices["oil"]["S0-oil"]
        c0 = frame["structural_required_cost_index_s0"].to_numpy(dtype=float)
        weight_e = linked["weight_electricity"].fillna(0).to_numpy(dtype=float)
        weight_g = linked["weight_mains_gas"].fillna(0).to_numpy(dtype=float)
        weight_o = linked["weight_heating_oil"].fillna(0).to_numpy(dtype=float)
        delta_e = c0 * weight_e * (ratio_e - 1.0)
        delta_g = c0 * weight_g * (ratio_g - 1.0)
        delta_o = np.where(oil_rows, c0 * weight_o * (ratio_o - 1.0), np.nan)
        meter_e = linked["electricity_meter_exposure_flag"].fillna(False).to_numpy(dtype=bool)
        meter_g = linked["gas_meter_exposure_flag"].fillna(False).to_numpy(dtype=bool)
        delta_standing_e = np.where(core_rows & meter_e, standing_e, 0.0)
        delta_standing_g = np.where(core_rows & meter_g, standing_g, 0.0)
        expected_delta_o = delta_o.copy()
        partial_core = core_rows & frame["analysis_status"].eq("supported_service_only_partial_exposure").to_numpy()
        expected_ratio_o = ratio_o.copy()
        expected_ratio_o[partial_core] = 1.0
        expected_delta_o[partial_core] = 0.0
        delta_unit = delta_e + delta_g + np.nan_to_num(expected_delta_o)
        delta_standing = delta_standing_e + delta_standing_g
        pre_floor = c0 + delta_unit + delta_standing
        adjustment = np.maximum(0.0, -pre_floor)
        scenario_cost = pre_floor + adjustment
        absolute = scenario_cost - c0
        relative = np.full(n, np.nan)
        positive = c0 > 0
        relative[positive] = absolute[positive] / c0[positive]
        expected_numeric = (
            (ratio_e, "electricity_unit_ratio_vs_reference"),
            (ratio_g, "gas_unit_ratio_vs_reference"),
            (expected_ratio_o, "oil_unit_ratio_vs_reference"),
            (delta_e, "delta_unit_electricity"),
            (delta_g, "delta_unit_gas"),
            (expected_delta_o, "delta_unit_oil"),
            (delta_unit, "delta_unit_total"),
            (delta_standing_e, "delta_standing_electricity"),
            (delta_standing_g, "delta_standing_gas"),
            (delta_standing, "delta_standing_total"),
            (pre_floor, "scenario_cost_pre_floor"),
            (delta_unit + delta_standing, "delta_total_pre_floor"),
            (adjustment, "zero_floor_adjustment"),
            (scenario_cost, "scenario_structural_required_cost_index"),
            (absolute, "scenario_absolute_change"),
            (relative, "scenario_relative_change"),
        )
        for expected, column in expected_numeric:
            max_error = max(max_error, _numeric_error(expected, frame[column]))
        semantic_errors += int(
            (frame["zero_floor_applied_flag"].to_numpy(dtype=bool) != (adjustment > 0)).sum()
        )
        role_expected = frame["scenario_id"].astype(str).map(prices["roles"]).astype("string")
        semantic_errors += int((role_expected != frame["scenario_role"].astype("string")).sum())
        partial = frame["analysis_status"].eq("supported_service_only_partial_exposure")
        expected_family = np.select(
            [
                partial.to_numpy() & core_rows,
                partial.to_numpy() & oil_rows,
                core_rows,
                oil_rows,
            ],
            [
                "partial_core_supported_services",
                "partial_oil_supported_services",
                "core_gas_electricity",
                "heating_oil",
            ],
            default="invalid",
        )
        semantic_errors += int(
            (
                expected_family.astype(str)
                != frame["scenario_family"].astype(str).to_numpy()
            ).sum()
        )
        actual_geography = frame["price_geography"].eq("actual_region")
        if actual_geography.any():
            semantic_errors += int(
                (
                    linked["ofgem_region"].astype("string").to_numpy()[actual_geography.to_numpy()]
                    != frame.loc[actual_geography, "ofgem_region"].astype("string").to_numpy()
                ).sum()
            )
        nonactual = ~actual_geography
        semantic_errors += int(frame.loc[nonactual, "ofgem_region"].notna().sum())
        if partial.any():
            lower_expected = (
                (delta_e >= -1e-10)
                & (delta_g >= -1e-10)
                & (np.nan_to_num(expected_delta_o) >= -1e-10)
                & (delta_standing_e >= -1e-10)
                & (delta_standing_g >= -1e-10)
            )
            lower_observed = frame["lower_bound_valid_flag"].astype("boolean")
            semantic_errors += int((lower_observed.loc[partial].to_numpy(dtype=bool) != lower_expected[partial.to_numpy()]).sum())
        if (~partial).any() and frame.loc[~partial, "lower_bound_valid_flag"].notna().any():
            semantic_errors += int(frame.loc[~partial, "lower_bound_valid_flag"].notna().sum())
        minimum = min(minimum, float(frame["scenario_structural_required_cost_index"].min()))
        grouped = frame.groupby(
            ["scenario_id", "price_geography", "payment_method"], dropna=False
        ).size()
        for key, value in grouped.items():
            normalised = tuple("<NA>" if pd.isna(item) else str(item) for item in key)
            scenario_counts[normalised] = scenario_counts.get(normalised, 0) + int(value)
        reference = (
            (
                frame["scenario_id"].eq("S0")
                & frame["price_geography"].eq("actual_region")
                & frame["payment_method"].eq("Direct Debit")
            )
            | frame["scenario_id"].eq("S0-oil")
        )
        reference_ids.update(frame.loc[reference, "property_id"].astype(str))
    rows_ok = expected_rows is None or parquet.metadata.num_rows == expected_rows
    if expected_status == {"core_scenario_eligible"}:
        expected_combos = {
            (scenario, geography, payment)
            for scenario in CORE_SCENARIOS
            for geography in GEOGRAPHIES
            for payment in PAYMENTS
        }
        combination_ok = set(scenario_counts) == expected_combos
        if expected_property_ids is not None:
            combination_ok = combination_ok and all(
                count == len(expected_property_ids)
                for count in scenario_counts.values()
            )
    elif expected_status == {"oil_scenario_eligible"}:
        expected_combos = {
            (scenario, "national_oil", "not_applicable")
            for scenario in OIL_SCENARIOS
        }
        combination_ok = set(scenario_counts) == expected_combos
        if expected_property_ids is not None:
            combination_ok = combination_ok and all(
                count == len(expected_property_ids)
                for count in scenario_counts.values()
            )
    else:
        allowed_combos = {
            (scenario, geography, payment)
            for scenario in CORE_SCENARIOS
            for geography in GEOGRAPHIES
            for payment in PAYMENTS
        } | {
            (scenario, "national_oil", "not_applicable")
            for scenario in OIL_SCENARIOS
        }
        combination_ok = set(scenario_counts) <= allowed_combos
    reference_ok = expected_property_ids is None or reference_ids == expected_property_ids
    passed = (
        rows_ok
        and statuses == expected_status
        and max_error <= 1e-8
        and minimum >= -1e-8
        and semantic_errors == 0
        and combination_ok
        and reference_ok
    )
    return _check(
        check_id,
        passed,
        f"rows={parquet.metadata.num_rows}; statuses={statuses}; max={max_error}; min={minimum}; semantic={semantic_errors}; combos={len(scenario_counts)}; reference={len(reference_ids)}",
        f"rows={expected_rows}; locked status/combinations/IDs; errors<=1e-8; nonnegative; semantic=0",
        "Every published scenario field is independently rebuilt from accepted price bytes and service weights.",
        "1e-8",
    )


def _eligibility_check(
    baseline: pd.DataFrame,
    reconstructed: pd.DataFrame,
    regional_path: Path,
    common_path: Path,
) -> IndependentCheck:
    frame = baseline.merge(reconstructed, on="property_id", validate="one_to_one")
    regional = pd.read_parquet(regional_path)
    common = pd.read_parquet(common_path)
    actual = regional.loc[
        regional["scenario_id"].isin(CORE_SCENARIOS)
        & regional["fuel"].isin(["electricity", "gas"])
    ]
    actual_keys = set(
        actual[["scenario_id", "ofgem_region", "payment_method", "fuel"]].itertuples(index=False, name=None)
    )
    complete_regions = {
        region
        for region in actual["ofgem_region"].dropna().astype(str).unique()
        if all(
            (scenario, region, payment, fuel) in actual_keys
            for scenario in CORE_SCENARIOS
            for payment in PAYMENTS
            for fuel in ("electricity", "gas")
        )
    }
    common_rows = common.loc[
        common["row_role"].eq("common_reference")
        & common["scenario_id"].isin(CORE_SCENARIOS)
        & common["fuel"].isin(["electricity", "gas"])
    ]
    common_keys = set(
        common_rows[["scenario_id", "payment_method", "fuel"]].itertuples(index=False, name=None)
    )
    common_complete = common_keys == {
        (scenario, payment, fuel)
        for scenario in CORE_SCENARIOS
        for payment in PAYMENTS
        for fuel in ("electricity", "gas")
    }
    oil_complete = set(
        regional.loc[
            regional["scenario_id"].isin(OIL_SCENARIOS)
            & regional["fuel"].eq("heating_oil"),
            "scenario_id",
        ].astype(str)
    ) == set(OIL_SCENARIOS)
    baseline_eligible = frame["baseline_eligible"].astype(bool)
    service_complete = frame["service_mapping_reason_codes"].eq("") & frame["component_cost_total"].gt(0)
    carrier = frame["canonical_price_carrier_y"].astype("string")
    core = (
        baseline_eligible
        & service_complete
        & carrier.isin(["mains_gas", "electricity"])
        & frame["weight_unsupported"].fillna(1).le(1e-15)
        & frame["weight_heating_oil"].fillna(1).le(1e-15)
        & frame["ofgem_region"].isin(complete_regions)
        & common_complete
    )
    oil = (
        baseline_eligible
        & service_complete
        & carrier.eq("heating_oil")
        & frame["weight_heating_oil"].fillna(0).gt(0)
        & frame["weight_unsupported"].fillna(1).le(1e-15)
        & oil_complete
    )
    supported = frame[["weight_mains_gas", "weight_electricity", "weight_heating_oil"]].fillna(0).sum(axis=1)
    partial = baseline_eligible & ~core & ~oil & supported.gt(0)
    partition = np.select(
        [~baseline_eligible, core, oil, partial],
        ["baseline_ineligible", "core_eligible", "oil_eligible", "partial_only"],
        default="unsupported_only",
    )
    errors = int(
        (core != frame["core_scenario_eligible"]).sum()
        + (oil != frame["oil_scenario_eligible"]).sum()
        + (partial != frame["partial_exposure_only"]).sum()
        + (partition.astype(str) != frame["eligibility_partition"].astype(str).to_numpy()).sum()
    )
    hidden_ok = frame["downstream_hidden_exposure_status"].eq("not_evaluated_wp3").all()
    return _check(
        "independent_eligibility",
        errors == 0 and hidden_ok,
        f"errors={errors}; counts={pd.Series(partition).value_counts().to_dict()}; hidden={hidden_ok}",
        "errors=0; hidden exposure not evaluated",
        "Nested eligibility is independently reconstructed from baseline, mapping, and price availability.",
    )


def validate_required_cost_contents(
    run_dir: Path, trusted_repo_root: Path
) -> list[IndependentCheck]:
    root = Path(run_dir).resolve(strict=True)
    trusted = Path(trusted_repo_root).resolve(strict=True)
    checks: list[IndependentCheck] = []
    summary = pd.read_csv(root / "qa/qa_summary.csv")
    fail_count = int(summary.loc[summary["status"].eq("FAIL"), "count"].sum())
    checks.append(
        _check(
            "independent_production_qa",
            fail_count == 0,
            fail_count,
            0,
            "Production hard QA must contain zero failures.",
        )
    )
    source_check, paths = _source_paths(root, trusted)
    checks.append(source_check)
    checks.append(_manifest_check(root))
    required_sources = {
        "epc_property_master",
        "property_price_region_bridge",
        "regional_price_spine",
        "six_lad_common_price_spine",
        "scenario_registry",
        "epc_hot_water_service_fuel_crosswalk",
    }
    if source_check.status == "FAIL" or not required_sources <= set(paths):
        missing = sorted(required_sources - set(paths))
        checks.append(
            _check(
                "independent_source_contract",
                False,
                missing,
                "all reconstruction sources",
                "Independent reconstruction cannot proceed without trusted sources.",
            )
        )
        return checks
    try:
        baseline_check, baseline = _baseline_checks(root, paths["epc_property_master"])
        checks.append(baseline_check)
        checks.append(
            _check(
                "independent_method_cutoffs",
                baseline_check.status == "PASS",
                baseline["inferred_method_class"].value_counts().to_dict(),
                "locked date cut-offs",
                "Method classes are inferred locally without production imports.",
            )
        )
    except Exception as exc:
        checks.append(_exception_check("independent_baseline_formula", exc, "Baseline reconstruction must complete."))
        return checks
    try:
        service_check, weights, reconstructed = _service_check(
            root,
            paths["epc_property_master"],
            paths["property_price_region_bridge"],
            paths["epc_hot_water_service_fuel_crosswalk"],
        )
        checks.append(service_check)
    except Exception as exc:
        checks.append(_exception_check("independent_service_weights", exc, "Service reconstruction must complete."))
        return checks
    try:
        checks.append(
            _eligibility_check(
                baseline,
                reconstructed,
                paths["regional_price_spine"],
                paths["six_lad_common_price_spine"],
            )
        )
    except Exception as exc:
        checks.append(_exception_check("independent_eligibility", exc, "Eligibility reconstruction must complete."))
    prices = _price_lookups(
        paths["regional_price_spine"],
        paths["six_lad_common_price_spine"],
        paths["scenario_registry"],
    )
    partition_counts = baseline["eligibility_partition"].value_counts().to_dict()
    reconstructed = reconstructed.merge(
        baseline.loc[:, ["property_id", "structural_required_cost_index_s0"]],
        on="property_id",
        validate="one_to_one",
    )
    core_ids = set(
        baseline.loc[
            baseline["eligibility_partition"].eq("core_eligible"), "property_id"
        ].astype(str)
    )
    oil_ids = set(
        baseline.loc[
            baseline["eligibility_partition"].eq("oil_eligible"), "property_id"
        ].astype(str)
    )
    checks.append(
        _fact_formula_check(
            root / "analytical/property_core_scenario_costs.parquet",
            expected_status={"core_scenario_eligible"},
            check_id="independent_core_repricing",
            expected_rows=int(partition_counts.get("core_eligible", 0)) * 48,
            weights=reconstructed,
            prices=prices,
            expected_property_ids=core_ids,
        )
    )
    checks.append(
        _fact_formula_check(
            root / "analytical/property_oil_scenario_costs.parquet",
            expected_status={"oil_scenario_eligible"},
            check_id="independent_oil_repricing",
            expected_rows=int(partition_counts.get("oil_eligible", 0)) * 2,
            weights=reconstructed,
            prices=prices,
            expected_property_ids=oil_ids,
        )
    )
    partial_path = root / "analytical/property_partial_supported_service_costs.parquet"
    checks.append(
        _fact_formula_check(
            partial_path,
            expected_status={"supported_service_only_partial_exposure"},
            check_id="independent_partial_repricing",
            expected_rows=None,
            weights=reconstructed,
            prices=prices,
        )
    )
    partial_ids: set[str] = set()
    partial_status: set[str] = set()
    for batch in pq.ParquetFile(partial_path).iter_batches(
        batch_size=500_000, columns=["property_id", "analysis_status"]
    ):
        frame = batch.to_pandas()
        partial_ids.update(frame["property_id"].astype(str))
        partial_status.update(frame["analysis_status"].astype(str))
    expected_partial = set(
        baseline.loc[
            baseline["eligibility_partition"].eq("partial_only"), "property_id"
        ].astype(str)
    )
    checks.append(
        _check(
            "independent_partial_isolation",
            partial_ids <= expected_partial
            and partial_status == {"supported_service_only_partial_exposure"},
            f"ids={len(partial_ids)}; status={partial_status}",
            f"subset of {len(expected_partial)}",
            "Partial supported-service facts remain outside canonical panels.",
        )
    )
    forbidden = (
        "address", "postcode", "uprn", "certificate", "easting", "northing",
        "latitude", "longitude", "fuelpoverty", "fpar", "hiddenexposureeligible",
    )
    exceptions = {"samplestrictuprn", "samplevalid10strictuprn"}
    violations = []
    for path in (root / "analytical").glob("*.parquet"):
        for field in pq.ParquetFile(path).schema_arrow:
            name = re.sub(r"[^a-z0-9]", "", field.name.casefold())
            if name not in exceptions and any(token in name for token in forbidden):
                violations.append(f"{path.name}:{field.name}")
    checks.append(
        _check(
            "independent_public_privacy",
            not violations,
            violations,
            "none",
            "Public analytical schemas contain no direct identifiers or downstream constructs.",
        )
    )
    del weights
    return checks


def validate_published_required_cost_run(
    run_dir: Path, trusted_repo_root: Path
) -> list[IndependentCheck]:
    checks = validate_required_cost_contents(run_dir, trusted_repo_root)
    root = Path(run_dir).resolve(strict=True)
    pointer_path = root.parent / "canonical_run.json"
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        expected_keys = {
            "published_at_utc", "qa_status", "relative_path", "run_id", "run_manifest_sha256"
        }
        expected_run_id = root.name[4:] if root.name.startswith("run_") else root.name
        passed = (
            set(pointer) == expected_keys
            and pointer["relative_path"] == root.name
            and pointer["run_id"] == expected_run_id
            and pointer["qa_status"] == "PASS"
            and re.fullmatch(r"[0-9a-f]{64}", str(pointer["run_manifest_sha256"])) is not None
            and pointer["run_manifest_sha256"] == _sha256(root / "qa/run_manifest.json")
        )
        actual = pointer
    except Exception as exc:
        passed = False
        actual = repr(exc)
    checks.append(
        _check(
            "independent_canonical_pointer",
            passed,
            actual,
            "exact five-key pointer and manifest hash",
            "Canonical pointer must identify the final validated run bytes.",
        )
    )
    return checks
