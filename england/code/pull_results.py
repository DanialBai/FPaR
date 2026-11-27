"""Copy only the compact checked England results off CREATE using the local SSH agent."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


FILES = ("population-summary.csv", "authorities.csv", "fixed-capacity-by-authority.csv",
         "half-risk-by-authority.csv", "fixed-capacity-summary.csv", "half-risk-summary.csv",
         "authority-validation.csv", "six-area-reproduction.csv", "history-window-sensitivity.csv",
         "neighbourhood-aggregates.parquet", "support-threshold-sensitivity.csv",
         "fuel-specific-housing-profiles.csv", "price-space-summary.csv", "england-exposure-map.pdf")


def pull(host, sftp, identity, destination, project):
    if not project.startswith("/scratch/prj/") or any(c in project for c in '\n\r"'):
        raise ValueError("Expected an absolute CREATE project directory")
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [sftp, "-b", "-", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "MACs=hmac-sha2-512", "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=20"]
    if identity:
        command += ["-o", "IdentitiesOnly=yes", "-i", identity]
    command.append(host)
    with tempfile.TemporaryDirectory(prefix=".england-pull-", dir=destination.parent) as td:
        incoming = Path(td) / "verified"
        incoming.mkdir()
        batch = "\n".join(f'get "{project}/results/england-20260630/{name}" "{name}"'
                          for name in ("manifest.json", *FILES)) + "\n"
        subprocess.run(command, cwd=incoming, input=batch, text=True, check=True)
        manifest = json.loads((incoming / "manifest.json").read_text())
        for window in ["validation", "archive_validation"]:
            checks = manifest[window]["checks"]
            if not checks or not all(checks.values()):
                raise ValueError("Missing scientific checks for " + window)
        records = manifest["file_sha256"]
        if set(records) != set(FILES):
            raise ValueError("Unexpected aggregate manifest")
        for name in FILES:
            if hashlib.sha256((incoming / name).read_bytes()).hexdigest() != records[name]:
                raise ValueError("Aggregate checksum failed for " + name)
        if destination.exists():
            if any(not (destination / name).is_file() or (destination / name).read_bytes() != (incoming / name).read_bytes()
                   for name in ("manifest.json", *FILES)):
                raise FileExistsError("A different result already occupies the destination")
        else:
            os.rename(incoming, destination)
    print(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--sftp", default="sftp")
    p.add_argument("--identity", help="Optional local SSH identity path")
    p.add_argument("--project", required=True, help="Absolute project directory on CREATE")
    p.add_argument("--destination", type=Path, default=Path(__file__).resolve().parents[2] / "outputs/england_20260630")
    args = p.parse_args()
    pull(args.host, args.sftp, args.identity, args.destination, args.project)
