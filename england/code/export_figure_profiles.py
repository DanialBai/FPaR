"""Export the results used by Figures 5a and 6d from an authorised England analysis run."""

import argparse
from pathlib import Path

import national_analysis as na
import national_figures as figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if na.PUBLIC_DATA:
        parser.error("Set FUEL_RISK_ANALYSIS_ROOT to the analysis directory containing the full extension.")
    frame = na.neighbourhoods()
    if "n__epc_band__E" not in frame:
        raise ValueError("The full extension with neighbourhood category counts is required.")
    _, spread = figures.regional_profile_statistics()
    below = frame[frame.assessable & ~frame.official_high].copy()
    below = below.assign(**figures.profile_columns(below))
    profiles = figures.bootstrap_means(below, "electricity_3x_membership", [key for key, *_ in figures.PROFILE_PANELS])
    args.destination.mkdir(parents=True, exist_ok=True)
    spread.rename_axis("variable").rename("sd").to_csv(args.destination / "housing-profile-standard-deviations.csv")
    profiles.to_csv(args.destination / "electricity-transition-profiles.csv", index=False)


if __name__ == "__main__":
    main()
