"""Build and optionally promote the parametric price-response extension."""

from __future__ import annotations

import argparse

from six_area_parametric_price_response.pipeline import (
    promote_existing_run,
    run_pipeline,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--promote-existing", action="store_true")
    args = parser.parse_args()
    if args.promote and args.promote_existing:
        parser.error("--promote and --promote-existing are mutually exclusive")
    if args.promote_existing:
        run_dir = promote_existing_run(args.run_id)
        print(f"Promoted validated existing run: {run_dir}")
        return 0
    run_dir = run_pipeline(args.run_id, promote=args.promote)
    print(f"Built validated parametric price-response run: {run_dir}")
    print(f"Canonical promotion: {'yes' if args.promote else 'no'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
