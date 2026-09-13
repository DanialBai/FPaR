"""Canonical input resolution and narrow-column loading."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from .config import (
    DIRECT_CANDIDATE_LAYERS,
    EXPECTED_RUNS,
    PINNED_MANIFEST_SHA256,
    REPO_ROOT,
    SCENARIOS,
)


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ResolvedLayer:
    name: str
    root: Path
    pointer_path: Path | None
    run_dir: Path
    manifest_path: Path
    pointer: dict
    manifest_sha256: str
    resolution: str


@dataclass(frozen=True)
class FrontierInputs:
    layers: dict[str, ResolvedLayer]
    paths: dict[str, Path]


def resolve_inputs(
    repo_root: Path = REPO_ROOT,
    *,
    direct_candidate_layers: frozenset[str] = DIRECT_CANDIDATE_LAYERS,
) -> FrontierInputs:
    repo_root = Path(repo_root).resolve()
    unknown_direct = set(direct_candidate_layers) - set(EXPECTED_RUNS)
    if unknown_direct:
        raise ValueError(f"unknown direct candidate layers: {sorted(unknown_direct)}")
    layers: dict[str, ResolvedLayer] = {}
    for name, (root_name, expected_run, manifest_relative) in EXPECTED_RUNS.items():
        root = repo_root / "outputs" / root_name
        if name in direct_candidate_layers:
            pointer_path = None
            pointer = {
                "run_id": expected_run,
                "relative_path": f"run_{expected_run}",
                "qa_status": "PASS",
            }
            run_dir = root / pointer["relative_path"]
            resolution = "named_noncanonical_candidate"
        else:
            pointer_path = root / "canonical_run.json"
            if not pointer_path.exists():
                raise FileNotFoundError(pointer_path)
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
            if pointer.get("run_id") != expected_run:
                raise RuntimeError(
                    f"{name} canonical run changed: {pointer.get('run_id')} != {expected_run}"
                )
            if pointer.get("qa_status") not in (None, "PASS"):
                raise RuntimeError(f"{name} canonical pointer is not PASS")
            run_dir = root / pointer["relative_path"]
            resolution = "canonical_pointer"
        if not run_dir.exists() or not run_dir.is_dir() or run_dir.is_symlink():
            raise FileNotFoundError(f"unsafe or missing {name} run: {run_dir}")
        manifest_path = run_dir / manifest_relative
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)
        manifest_hash = sha256_file(manifest_path)
        pointer_hash = pointer.get("run_manifest_sha256")
        if pointer_hash and pointer_hash != manifest_hash:
            raise RuntimeError(f"{name} manifest differs from the canonical pointer")
        if manifest_hash != PINNED_MANIFEST_SHA256[name]:
            raise RuntimeError(f"{name} manifest differs from the pinned MQD rebuild contract")
        layers[name] = ResolvedLayer(
            name=name,
            root=root,
            pointer_path=pointer_path,
            run_dir=run_dir,
            manifest_path=manifest_path,
            pointer=pointer,
            manifest_sha256=manifest_hash,
            resolution=resolution,
        )

    paths = {
        "epc_master": layers["epc"].run_dir / "analytical/epc_property_master.parquet",
        "risk": layers["risk"].run_dir / "analytical/property_core_risk_metrics.parquet",
        "scenario": layers["risk"].run_dir / "analytical/property_core_scenario_burdens.parquet",
    }
    missing = [path for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing canonical inputs: {missing}")
    return FrontierInputs(layers=layers, paths=paths)


def load_core_inputs(inputs: FrontierInputs) -> dict[str, pd.DataFrame]:
    risk = pd.read_parquet(
        inputs.paths["risk"],
        columns=[
            "property_id",
            "ladcd",
            "ladnm",
            "lsoa21cd",
            "msoa21cd",
            "canonical_price_carrier",
            "income_distribution_family",
            "income_distribution_representation",
            "income_component_count",
            "income_anchor",
            "price_geography",
            "payment_method",
            "baseline_burden_P90",
        ],
        filters=[
            ("income_anchor", "==", "msoa_mean"),
            ("price_geography", "==", "actual_region"),
            ("payment_method", "==", "Direct Debit"),
        ],
    )
    scenario = pd.read_parquet(
        inputs.paths["scenario"],
        columns=[
            "property_id",
            "scenario_id",
            "income_anchor",
            "price_geography",
            "payment_method",
            "scenario_threshold_prob_gt_10",
        ],
        filters=[
            ("scenario_id", "in", list(SCENARIOS)),
            ("income_anchor", "==", "msoa_mean"),
            ("price_geography", "==", "actual_region"),
            ("payment_method", "==", "Direct Debit"),
        ],
    )
    epc = pd.read_parquet(
        inputs.paths["epc_master"],
        columns=[
            "property_id",
            "current_energy_rating",
            "property_type_group",
            "tenure_group",
        ],
    )
    return {"risk": risk, "scenario": scenario, "epc": epc}
