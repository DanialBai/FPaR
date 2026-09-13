"""Locked configuration for the dynamic stress-response extension."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "six_area_dynamic_stress_response_v2"
PACKAGE_VERSION = "2.0.0"

DESIGN_PATH = REPO_ROOT / "docs/superpowers/specs/2026-09-04-six-area-mqd-income-risk-rebuild-design.md"
PLAN_PATH = REPO_ROOT / "docs/superpowers/plans/2026-09-04-six-area-mqd-income-risk-rebuild.md"
DESIGN_SHA256 = "3dabe94c1b7ab21f47923780c6bb8568307489cd6d0659a3d408072ce17b5de4"
PLAN_SHA256 = "c4a2b192cce4b3749f575a87ae27f6e25573266788fbaf36b5b04400bb5f46dc"

EXPECTED_RUNS = {
    "epc": ("epc_data_foundation_v1", "20260717_03", "manifest/run_manifest.json"),
    "cost": (
        "six_area_required_cost_scenarios_v1",
        "20260803_02",
        "qa/run_manifest.json",
    ),
    "risk": (
        "six_area_income_linked_risk_v2",
        "20260904_01",
        "qa/run_manifest.json",
    ),
    "hidden": (
        "six_area_hidden_fuel_price_exposure_v2",
        "20260904_01",
        "qa/run_manifest.json",
    ),
}

PINNED_MANIFEST_SHA256 = {
    "epc": "674acb8450d995af1f61f0bcd2f878dcc5f35df24587070f5f11276363215f20",
    "cost": "2e2c51694956d1123bef4c40a93aa7720f93e726f8901935f27a33fa4562650d",
    "risk": "469af0535ce9e4d41be0a7408ffd9957911cfc54510d5d156166dbc6f81a0bc1",
    "hidden": "9ce8e5c9ffa06384bd306dfa20f33f3c1bcfe155e5628226b62a6aa60b31ff34",
}

# Every accepted upstream layer now resolves through its canonical pointer.
DIRECT_CANDIDATE_LAYERS = frozenset()

CORE_COUNT = 962_869
BURDEN_THRESHOLD = 0.10
ORDERED_STRESS_SCENARIOS = ("S0", "S1", "S2", "S3")
DISPLAY_SCENARIOS = ("S0", "S1", "S2", "S3", "S4")
FIRST_CROSSING_ORDER = (
    "already_at_S0",
    "first_at_S1",
    "first_at_S2",
    "first_at_S3",
    "below_through_S3",
)
BASELINE_BAND_ORDER = ("<5%", "5-<10%", "10-<20%", ">=20%")
UNIT_PRICE_GRID = tuple(round(value / 10.0, 1) for value in range(0, 21))
STANDING_GRID_GBP = (0.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0)

EXPECTED_FIRST_CROSSING_COUNTS = {
    "already_at_S0": 174_371,
    "first_at_S1": 80_224,
    "first_at_S2": 413_258,
    "first_at_S3": 230_333,
    "below_through_S3": 64_683,
}
EXPECTED_HIDDEN_COUNTS = {
    "high_future_risk": 441,
    "broad_hidden_exposure": 182,
    "strict_hidden_exposure": 43,
}

INTERPRETATION_LIMITS = (
    "structural required-energy cost is a method-specific index, not an observed bill",
    "S0--S4 and the orthogonal perturbation grids are deterministic stress states, not forecasts",
    "structural price headroom is not observed behavioural or financial adaptive capacity",
    "property counts represent property--income exposure opportunities, not observed households",
    "hidden exposure is local construct divergence, not demonstrated policy exclusion",
    "the extension is diagnostic and estimates no intervention effect",
)
