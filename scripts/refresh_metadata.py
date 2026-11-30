"""Refresh public data inventories and release checksums after reviewed edits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOP_LEVEL = [".gitattributes", ".gitignore", ".zenodo.json", "CITATION.cff", "README.md", "RIGHTS.md",
             "reproduce.py", "requirements.txt", "requirements-upstream.txt"]
RELEASE_FOLDERS = ["code", "data", "docs", "england", "metadata", "reference", "scripts"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    registry = json.loads((ROOT / "metadata/reproduction_inputs.json").read_text(encoding="utf-8-sig"))
    roles = {}
    for group, items in registry.items():
        for key, relative in items.items():
            roles.setdefault(relative, []).append(f"{group}.{key}")
    inventory, columns = [], []
    for path in sorted((ROOT / "data").rglob("*")):
        if path.suffix == ".csv":
            frame = pd.read_csv(path)
        elif path.suffix == ".gpkg":
            import geopandas as gpd
            frame = gpd.read_file(path, layer=path.stem)
        else:
            continue
        relative = path.relative_to(ROOT).as_posix()
        file_roles = roles.get(relative, [])
        if not file_roles and relative.startswith("data/source_data/"):
            file_roles = ["published source data"]
        elif not file_roles and relative.startswith("data/analysis/income/"):
            file_roles = ["small-area income parameters"]
        inventory.append({"path": relative, "rows": len(frame), "columns": len(frame.columns),
                          "bytes": path.stat().st_size, "sha256": digest(path),
                          "roles": ";".join(file_roles)})
        columns.extend({"file": relative, "column": name, "inferred_type": str(frame[name].dtype),
                        "missing_count": int(frame[name].isna().sum())} for name in frame)
    pd.DataFrame(inventory).to_csv(ROOT / "metadata/data_inventory.csv", index=False, lineterminator="\r\n")
    pd.DataFrame(columns).to_csv(ROOT / "metadata/columns.csv", index=False, lineterminator="\r\n")
    paths = [ROOT / name for name in TOP_LEVEL]
    paths += [path for folder in RELEASE_FOLDERS for path in (ROOT / folder).rglob("*")
              if path.is_file() and "__pycache__" not in path.parts
              and path.suffix not in {".pyc", ".pyo", ".tmp"}
              and path != ROOT / "metadata/checksums.json"]
    checksums = {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths)}
    (ROOT / "metadata/checksums.json").write_bytes((json.dumps(checksums, indent=2) + "\n").replace("\n", "\r\n").encode("utf-8"))
    print(f"Release metadata: {len(inventory)} data files; {len(checksums)} checksums.", flush=True)


if __name__ == "__main__":
    main()
