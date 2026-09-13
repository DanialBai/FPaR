"""Explicit, registry-backed harmonisation of selected EPC descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata

import pandas as pd

from .config import (
    BUILT_FORM_REGISTRY,
    CONSTRUCTION_AGE_REGISTRY,
    EPC_GROUP_REGISTRY,
    FABRIC_REGISTRY,
    PROPERTY_TYPE_REGISTRY,
    TENURE_PROXY_REGISTRY,
)


def normalise_source_value(value: object) -> str:
    if pd.isna(value):
        return "<missing>"
    text = unicodedata.normalize("NFKC", str(value)).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip().casefold()


def _read_registry(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    required = {
        "source_value_normalized",
        "target_group",
        "interpretation",
        "review_status",
    }
    if set(frame.columns) != required:
        raise ValueError(f"grouping registry schema differs: {path.name}")
    if frame["source_value_normalized"].duplicated().any():
        raise ValueError(f"grouping registry key is duplicated: {path.name}")
    if set(frame["review_status"]) != {"reviewed"}:
        raise ValueError(f"grouping registry is not fully reviewed: {path.name}")
    return dict(zip(frame["source_value_normalized"], frame["target_group"]))


@dataclass(frozen=True)
class GroupingRegistries:
    property_type: dict[str, str]
    built_form: dict[str, str]
    tenure_proxy: dict[str, str]
    epc_band: dict[str, str]
    construction_age: dict[str, str]
    fabric: dict[str, str]

    @classmethod
    def default(cls) -> "GroupingRegistries":
        return cls(
            property_type=_read_registry(PROPERTY_TYPE_REGISTRY),
            built_form=_read_registry(BUILT_FORM_REGISTRY),
            tenure_proxy=_read_registry(TENURE_PROXY_REGISTRY),
            epc_band=_read_registry(EPC_GROUP_REGISTRY),
            construction_age=_read_registry(CONSTRUCTION_AGE_REGISTRY),
            fabric=_read_registry(FABRIC_REGISTRY),
        )


def _map_registered(
    series: pd.Series, registry: dict[str, str], source_name: str
) -> pd.Series:
    normalised = series.map(normalise_source_value).astype("string")
    unseen = sorted(set(normalised.dropna().astype(str)) - set(registry))
    if unseen:
        raise ValueError(f"unregistered {source_name} values: {unseen}")
    return normalised.map(registry).astype("string")


def harmonise_epc_projection(
    frame: pd.DataFrame, registries: GroupingRegistries | None = None
) -> pd.DataFrame:
    registries = registries or GroupingRegistries.default()
    required = {
        "property_type_group",
        "built_form_group",
        "tenure_group",
        "current_energy_rating",
        "construction_age_band",
        "walls_energy_eff",
        "roof_energy_eff",
        "windows_energy_eff",
        "floor_energy_eff",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"EPC grouping input is missing columns: {missing}")
    result = frame.copy()
    result["property_type_harmonised"] = _map_registered(
        result["property_type_group"], registries.property_type, "property type"
    )
    result["built_form_harmonised"] = _map_registered(
        result["built_form_group"], registries.built_form, "built form"
    )
    result["tenure_proxy_harmonised"] = _map_registered(
        result["tenure_group"], registries.tenure_proxy, "tenure proxy"
    )
    result["epc_band_harmonised"] = _map_registered(
        result["current_energy_rating"], registries.epc_band, "EPC band"
    )
    result["construction_age_harmonised"] = _map_registered(
        result["construction_age_band"],
        registries.construction_age,
        "construction age",
    )
    for source, target in (
        ("walls_energy_eff", "wall_efficiency_harmonised"),
        ("roof_energy_eff", "roof_efficiency_harmonised"),
        ("windows_energy_eff", "window_efficiency_harmonised"),
        ("floor_energy_eff", "floor_efficiency_harmonised"),
    ):
        result[target] = _map_registered(result[source], registries.fabric, source)
    return result
