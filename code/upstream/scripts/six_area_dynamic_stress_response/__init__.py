"""Dynamic stress-response diagnostics for six-area Paper 1."""

from .engine import (
    assign_baseline_bands,
    assign_equal_count_quintiles,
    burden_metrics,
    first_crossing_stage,
    price_headroom,
)

__all__ = [
    "assign_baseline_bands",
    "assign_equal_count_quintiles",
    "burden_metrics",
    "first_crossing_stage",
    "price_headroom",
]
