"""Locked configuration for the parametric price-response extension."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "six_area_parametric_price_response_v2"
PACKAGE_VERSION = "2.0.0"
CORE_COUNT = 962_869
BURDEN_THRESHOLD = 0.10

DESIGN_PATH = REPO_ROOT / "docs/superpowers/specs/2026-09-04-six-area-mqd-income-risk-rebuild-design.md"
PLAN_PATH = REPO_ROOT / "docs/superpowers/plans/2026-09-04-six-area-mqd-income-risk-rebuild.md"
DESIGN_SHA256 = "3dabe94c1b7ab21f47923780c6bb8568307489cd6d0659a3d408072ce17b5de4"
PLAN_SHA256 = "c4a2b192cce4b3749f575a87ae27f6e25573266788fbaf36b5b04400bb5f46dc"

EXPECTED_RUNS = {
    "price": ("six_area_price_spine_v1", "20260729_05", "qa/run_manifest.json"),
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
    "dynamic": (
        "six_area_dynamic_stress_response_v2",
        "20260904_01",
        "qa/run_manifest.json",
    ),
}

PINNED_MANIFEST_SHA256 = {
    "price": "e511d65255feba9e3d22f848c7d792bc8fcbe03ab98ffa0c376c771a97b17623",
    "cost": "2e2c51694956d1123bef4c40a93aa7720f93e726f8901935f27a33fa4562650d",
    "risk": "469af0535ce9e4d41be0a7408ffd9957911cfc54510d5d156166dbc6f81a0bc1",
    "hidden": "9ce8e5c9ffa06384bd306dfa20f33f3c1bcfe155e5628226b62a6aa60b31ff34",
    "dynamic": "5d729b59970bb5d8db09547b4f3c29566259717743b76502ed910c20078477ed",
}
DIRECT_CANDIDATE_LAYERS = frozenset()
EXPECTED_EQUAL_WEIGHT_COUNTS = {
    "high_future_risk": 441,
    "broad_hidden": 182,
    "strict_hidden": 43,
}

GAS_MULTIPLIERS = tuple(round(1.0 + 0.25 * index, 2) for index in range(15))
ELECTRICITY_MULTIPLIERS = tuple(round(1.0 + 0.20 * index, 2) for index in range(11))
STANDING_INCREMENT_SLICES_GBP = (0.0, 100.0)
PROPORTIONAL_MULTIPLIERS = tuple(round(1.0 + 0.10 * index, 2) for index in range(21))

WEIGHT_SCHEMES = {
    "equal_weight": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    "S1_only": (1.0, 0.0, 0.0),
    "S2_only": (0.0, 1.0, 0.0),
    "S3_only": (0.0, 0.0, 1.0),
    "leave_S1_out": (0.0, 0.5, 0.5),
    "leave_S2_out": (0.5, 0.0, 0.5),
    "leave_S3_out": (0.5, 0.5, 0.0),
    "S1_dominant": (0.8, 0.1, 0.1),
    "S2_dominant": (0.1, 0.8, 0.1),
    "S3_dominant": (0.1, 0.1, 0.8),
}

PUBLIC_ARTIFACTS = (
    "parametric_price_response_surface",
    "proportional_invariance_benchmark",
    "lsoa_structural_critical_multipliers",
    "historical_price_state_coordinates",
    "fpar_weight_sensitivity_summary",
    "fpar_weight_sensitivity_lsoa",
    "headline_summary",
)

INTERPRETATION_LIMITS = (
    "the parametric grid is a deterministic diagnostic and not a price forecast",
    "historical price-state coordinates anchor the grid but do not validate household outcomes",
    "S3 is an unmitigated underlying-cap counterfactual and S4 is a constructed tariff-price buffering comparison",
    "structural critical price multipliers are not observed adaptive capacity or resilience",
    "scenario weights are analytical design weights rather than occurrence probabilities",
    "property counts represent property--income exposure opportunities rather than observed households",
    "the extension estimates no intervention or causal policy effect",
)
