"""Risk-coverage frontier extension for the six-area Paper 1 analysis."""

from .engine import (
    aggregate_lsoa_risk,
    assign_equal_count_quintiles,
    build_equal_lad_summary,
    build_frontier,
    build_landmark_membership,
    rank_lsoa_risk,
)

__all__ = [
    "aggregate_lsoa_risk",
    "assign_equal_count_quintiles",
    "build_equal_lad_summary",
    "build_frontier",
    "build_landmark_membership",
    "rank_lsoa_risk",
]
