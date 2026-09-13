"""Read-only independent validator for a parametric price-response run."""

from __future__ import annotations

import argparse
from pathlib import Path

from six_area_parametric_price_response.independent import validate_independently


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    checks = validate_independently(args.run_dir, require_manifest=True)
    print(checks.to_csv(index=False, lineterminator="\n"), end="")
    return 1 if checks["status"].eq("FAIL").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
