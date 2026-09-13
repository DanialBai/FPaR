"""Locked configuration for the six-area risk-coverage frontier."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "six_area_risk_coverage_frontier_v2"
PACKAGE_VERSION = "2.0.0"

DESIGN_PATH = REPO_ROOT / "docs/superpowers/specs/2026-09-04-six-area-mqd-income-risk-rebuild-design.md"
PLAN_PATH = REPO_ROOT / "docs/superpowers/plans/2026-09-04-six-area-mqd-income-risk-rebuild.md"
DESIGN_SHA256 = "3dabe94c1b7ab21f47923780c6bb8568307489cd6d0659a3d408072ce17b5de4"
PLAN_SHA256 = "c4a2b192cce4b3749f575a87ae27f6e25573266788fbaf36b5b04400bb5f46dc"

EXPECTED_RUNS = {
    "epc": (
        "epc_data_foundation_v1",
        "20260717_03",
        "manifest/run_manifest.json",
    ),
    "risk": (
        "six_area_income_linked_risk_v2",
        "20260904_01",
        "qa/run_manifest.json",
    ),
}

PINNED_MANIFEST_SHA256 = {
    "epc": "674acb8450d995af1f61f0bcd2f878dcc5f35df24587070f5f11276363215f20",
    "risk": "469af0535ce9e4d41be0a7408ffd9957911cfc54510d5d156166dbc6f81a0bc1",
}
DIRECT_CANDIDATE_LAYERS = frozenset()

SCENARIOS = ("S0", "S1", "S2", "S3", "S4")
COVERAGE_TARGETS = tuple(value / 100.0 for value in range(101))
LANDMARK_TARGETS = (0.10, 0.25, 0.50, 0.75, 0.90, 1.00)
BURDEN_THRESHOLD = 0.10
CORE_PROPERTY_COUNT = 962_869
LSOA_COUNT = 1_781
LAD_COUNT = 6

GROUP_DIMENSIONS = (
    "baseline_burden_quintile",
    "price_carrier",
    "epc_band",
    "tenure_proxy",
    "property_type",
)

INTERPRETATION_LIMITS = (
    "coverage is the share of modelled high-burden risk mass represented, not policy coverage",
    "analytical units are property--income exposure opportunities, not observed households",
    "S0--S4 are deterministic price states, not forecasts or a longitudinal panel",
    "LSOAs are ordered within each LAD by mean threshold probability before risk mass is accumulated",
    "the equal-LAD frontier applies the same target separately within all six LADs",
    "boundary thresholds therefore vary by LAD and are reported as a six-LAD range",
    "the 100% endpoint returns the full spatial domain by construction",
    "group composition is descriptive and does not evaluate or target an intervention",
    "no scenario-specific hidden-exposure class is constructed",
)
