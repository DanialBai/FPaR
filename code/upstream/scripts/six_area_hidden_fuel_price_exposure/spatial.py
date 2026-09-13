"""Dependency-light optional spatial diagnostics for approved LSOA geometry."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


def queen_adjacency(geometry_frame) -> tuple[np.ndarray, list[int]]:
    if geometry_frame.empty:
        raise ValueError("geometry frame is empty")
    if geometry_frame.geometry.isna().any() or geometry_frame.geometry.is_empty.any():
        raise ValueError("geometry contains missing or empty shapes")
    if not geometry_frame.geometry.is_valid.all():
        raise ValueError("geometry contains invalid shapes")
    count = len(geometry_frame)
    adjacency = np.zeros((count, count), dtype=np.int8)
    spatial_index = geometry_frame.sindex
    geometries = geometry_frame.geometry.reset_index(drop=True)
    for index, geometry in enumerate(geometries):
        candidates = spatial_index.query(geometry, predicate="intersects")
        for candidate in np.asarray(candidates, dtype=int):
            if candidate != index and geometry.intersects(geometries.iloc[candidate]):
                adjacency[index, candidate] = 1
                adjacency[candidate, index] = 1
    np.fill_diagonal(adjacency, 0)
    islands = np.flatnonzero(adjacency.sum(axis=1) == 0).astype(int).tolist()
    return adjacency, islands


def moran_i(values, adjacency: np.ndarray) -> float:
    vector = np.asarray(values, dtype=float)
    weights = np.asarray(adjacency, dtype=float)
    if vector.ndim != 1 or weights.shape != (len(vector), len(vector)):
        raise ValueError("Moran inputs have incompatible dimensions")
    if not np.isfinite(vector).all() or not np.isfinite(weights).all():
        raise ValueError("Moran inputs must be finite")
    if not np.array_equal(weights, weights.T) or np.diag(weights).any():
        raise ValueError("Moran adjacency must be symmetric with zero diagonal")
    weight_sum = float(weights.sum())
    centred = vector - vector.mean()
    denominator = float(np.square(centred).sum())
    if weight_sum <= 0 or denominator <= 0:
        raise ValueError("Moran statistic requires links and non-constant values")
    numerator = float(np.sum(weights * np.outer(centred, centred)))
    return float((len(vector) / weight_sum) * (numerator / denominator))


def moran_permutation_test(
    values,
    adjacency: np.ndarray,
    *,
    permutations: int,
    seed: int,
) -> dict[str, float | int]:
    if int(permutations) <= 0:
        raise ValueError("permutation count must be positive")
    vector = np.asarray(values, dtype=float)
    observed = moran_i(vector, adjacency)
    rng = np.random.default_rng(int(seed))
    simulated = np.array(
        [moran_i(rng.permutation(vector), adjacency) for _ in range(int(permutations))]
    )
    p_two_sided = (1.0 + float((np.abs(simulated) >= abs(observed)).sum())) / (
        int(permutations) + 1.0
    )
    return {
        "moran_i": observed,
        "permutation_p_two_sided": p_two_sided,
        "permutation_count": int(permutations),
        "permutation_mean": float(simulated.mean()),
    }


def benjamini_hochberg(p_values) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("p-values must be a non-empty vector")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(values, kind="mergesort")
    ranked = values[order]
    adjusted_ranked = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(values)
    adjusted[order] = np.clip(adjusted_ranked, 0.0, 1.0)
    return adjusted


def spatial_not_built_status() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spatial_status": ["not_built_no_approved_geometry"],
            "geometry_source_id": [pd.NA],
            "lad_count": [0],
            "permutation_count": [0],
        }
    )


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_approved_geometry(
    path: Path,
    *,
    expected_sha256: str,
    layer: str,
    lsoa_to_lad: pd.DataFrame,
    expected_crs: str,
):
    import geopandas as gpd

    source = Path(path)
    if not source.exists() or not source.is_file() or source.is_symlink():
        raise ValueError("geometry source must be a regular non-symlink file")
    observed_hash = _sha256_file(source)
    if observed_hash != expected_sha256:
        raise ValueError("geometry source hash mismatch")
    layers = set(gpd.list_layers(source)["name"].astype(str))
    if layer not in layers:
        raise ValueError("approved geometry layer is missing")
    geometry = gpd.read_file(source, layer=layer)
    code_field = "LSOA21CD" if "LSOA21CD" in geometry else "lsoa21cd"
    if code_field not in geometry:
        raise ValueError("geometry source lacks an LSOA 2021 code")
    if geometry[code_field].isna().any() or not geometry[code_field].is_unique:
        raise ValueError("geometry LSOA codes must be complete and unique")
    mapping = lsoa_to_lad.loc[:, ["lsoa21cd", "ladcd"]].drop_duplicates()
    if mapping["lsoa21cd"].isna().any() or not mapping["lsoa21cd"].is_unique:
        raise ValueError("LSOA-to-LAD mapping must be one-to-one")
    expected_ids = set(mapping["lsoa21cd"].astype(str))
    selected = geometry.loc[geometry[code_field].astype(str).isin(expected_ids)].copy()
    selected = selected.rename(columns={code_field: "lsoa21cd"})
    observed_ids = set(selected["lsoa21cd"].astype(str))
    if observed_ids != expected_ids or len(selected) != len(expected_ids):
        raise ValueError("approved geometry does not reconcile to the accepted LSOA set")
    if selected.crs is None or selected.crs.to_string().upper() != expected_crs.upper():
        raise ValueError("geometry CRS differs from the approved source CRS")
    if selected.geometry.isna().any() or selected.geometry.is_empty.any():
        raise ValueError("selected geometry contains missing or empty shapes")
    if not selected.geometry.is_valid.all():
        raise ValueError("selected geometry contains invalid shapes")
    selected = selected[["lsoa21cd", "geometry"]].merge(
        mapping,
        on="lsoa21cd",
        how="left",
        validate="one_to_one",
    )
    return gpd.GeoDataFrame(selected, geometry="geometry", crs=geometry.crs).sort_values(
        ["ladcd", "lsoa21cd"], kind="mergesort"
    ).reset_index(drop=True)


def build_spatial_summary(
    lsoa: pd.DataFrame,
    geometry,
    *,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    import geopandas as gpd

    required = {
        "lsoa21cd",
        "ladcd",
        "ladnm",
        "robust_visibility_misalignment",
    }
    missing = sorted(required - set(lsoa.columns))
    if missing:
        raise ValueError(f"spatial outcome input is missing columns: {missing}")
    joined = geometry.merge(
        lsoa.loc[:, list(required)],
        on=["lsoa21cd", "ladcd"],
        how="left",
        validate="one_to_one",
    )
    joined = gpd.GeoDataFrame(joined, geometry="geometry", crs=geometry.crs)
    rows = []
    for lad_index, ((ladcd, ladnm), group) in enumerate(
        joined.groupby(["ladcd", "ladnm"], sort=True)
    ):
        selected = group.loc[group["robust_visibility_misalignment"].notna()].reset_index(
            drop=True
        )
        adjacency, islands = queen_adjacency(selected)
        result = moran_permutation_test(
            selected["robust_visibility_misalignment"].to_numpy(dtype=float),
            adjacency,
            permutations=int(permutations),
            seed=int(seed) + lad_index,
        )
        rows.append(
            {
                "ladcd": ladcd,
                "ladnm": ladnm,
                "spatial_status": "built_approved_geometry",
                "assessable_lsoa_count": len(selected),
                "island_count": len(islands),
                "undirected_neighbour_link_count": int(adjacency.sum() // 2),
                **result,
            }
        )
    output = pd.DataFrame(rows).sort_values("ladcd", kind="mergesort").reset_index(drop=True)
    output["permutation_p_bh_six_lads"] = benjamini_hochberg(
        output["permutation_p_two_sided"].to_numpy(dtype=float)
    )
    return output
