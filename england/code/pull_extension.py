"""Copy the checked extension aggregates off CREATE using the local SSH agent.

Only the named neighbourhood, regional and national aggregate files are accepted, and every file
is verified against the manifest written by `extension.py publish`.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


FILES = ("neighbourhood-extension.parquet", "regional-tabulations.csv", "price-surface-by-region.csv",
         "price-surface-original-six.csv", "england-reference-tariff.csv", "tariff-region-weights.csv")


def pull(host, sftp, identity, destination, project, tag="extension-v2"):
    if not project.startswith("/scratch/prj/") or any(c in project for c in '\n\r"'):
        raise ValueError("Expected an absolute CREATE project directory")
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [sftp, "-b", "-", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "MACs=hmac-sha2-512", "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=20"]
    if identity:
        command += ["-o", "IdentitiesOnly=yes", "-i", identity]
    command.append(host)
    with tempfile.TemporaryDirectory(prefix=".extension-pull-", dir=destination.parent) as td:
        incoming = Path(td) / "verified"
        incoming.mkdir()
        batch = "\n".join(f'get "{project}/results/england-20260630-{tag}/{name}" "{name}"'
                          for name in ("manifest.json", *FILES)) + "\n"
        subprocess.run(command, cwd=incoming, input=batch, text=True, check=True)
        manifest = json.loads((incoming / "manifest.json").read_text())
        checks = manifest["checks"]
        if not checks or not all(checks.values()):
            raise ValueError("Extension checks are missing or failed")
        records = manifest["file_sha256"]
        if set(records) != set(FILES):
            raise ValueError("Unexpected extension manifest")
        for name in FILES:
            if hashlib.sha256((incoming / name).read_bytes()).hexdigest() != records[name]:
                raise ValueError("Aggregate checksum failed for " + name)
        if destination.exists():
            raise FileExistsError("A result already occupies the destination")
        os.rename(incoming, destination)
    print(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--sftp", default="sftp")
    p.add_argument("--identity", help="Optional local SSH identity path")
    p.add_argument("--project", required=True, help="Absolute project directory on CREATE")
    p.add_argument("--tag", default="extension-v2", help="Result set under results/england-20260630-<tag>")
    p.add_argument("--destination", type=Path)
    args = p.parse_args()
    destination = args.destination or Path(__file__).resolve().parents[2] / ("outputs/england_20260630_" + args.tag.replace("-", "_"))
    pull(args.host, args.sftp, args.identity, destination, args.project, args.tag)
