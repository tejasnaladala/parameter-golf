"""Candidate selection: filter, rank, and significance-test sweep results."""

from pgolf.select.selector import (
    Constraints,
    candidate_summary,
    filter_eligible,
    rank_for_promotion,
    select_top_k,
    winner_significance,
)
from pgolf.select.stats import (
    TTestResult,
    required_n_for_power,
    welch_one_sided,
)

__all__ = [
    "Constraints",
    "candidate_summary",
    "filter_eligible",
    "rank_for_promotion",
    "select_top_k",
    "winner_significance",
    "TTestResult",
    "required_n_for_power",
    "welch_one_sided",
]
