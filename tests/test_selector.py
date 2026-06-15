"""Tests for candidate filtering, ranking, and the record-eligibility verdict."""

from __future__ import annotations

import json
from pathlib import Path

from pgolf.select.selector import (
    Constraints,
    candidate_summary,
    filter_eligible,
    rank_for_promotion,
    select_top_k,
    winner_significance,
)


def _write_seed(d: Path, candidate_id: str, seed: int, bpb: float, wc: float, art: int) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"seed_{seed}.json").write_text(
        json.dumps(
            {
                "candidate_id": candidate_id,
                "seed": seed,
                "val_bpb_mean": bpb,
                "wallclock_train_seconds": wc,
                "artifact_size_bytes": art,
                "lut_verified": True,
            }
        )
    )


def test_summary_aggregates_seeds(tmp_path: Path) -> None:
    d = tmp_path / "C01"
    _write_seed(d, "C01", 1, 1.070, 580.0, 15_000_000)
    _write_seed(d, "C01", 2, 1.072, 590.0, 15_500_000)
    s = candidate_summary(d)
    assert s is not None
    assert s["n_seeds"] == 2
    assert abs(s["bpb_mean"] - 1.071) < 1e-9
    assert s["wallclock_max"] == 590.0
    assert s["artifact_size_max"] == 15_500_000
    assert s["luts_verified"] is True


def test_filter_drops_busted_constraints(tmp_path: Path) -> None:
    c = Constraints()
    over_time = {"bpb_mean": 1.070, "wallclock_max": 599.0, "artifact_size_max": 1, "luts_verified": True}
    over_size = {"bpb_mean": 1.070, "wallclock_max": 580.0, "artifact_size_max": 16_000_001, "luts_verified": True}
    unverified = {"bpb_mean": 1.070, "wallclock_max": 580.0, "artifact_size_max": 1, "luts_verified": False}
    too_high = {"bpb_mean": 1.090, "wallclock_max": 580.0, "artifact_size_max": 1, "luts_verified": True}
    good = {"bpb_mean": 1.070, "wallclock_max": 580.0, "artifact_size_max": 1, "luts_verified": True}
    eligible = filter_eligible([over_time, over_size, unverified, too_high, good], c)
    assert eligible == [good]


def test_rank_uses_wallclock_tiebreak() -> None:
    a = {"bpb_mean": 1.070, "wallclock_max": 590.0}
    b = {"bpb_mean": 1.070, "wallclock_max": 580.0}  # same BPB, more headroom
    c = {"bpb_mean": 1.069, "wallclock_max": 595.0}
    ranked = rank_for_promotion([a, b, c])
    assert ranked[0] is c  # lower BPB wins
    assert ranked[1] is b  # tie on BPB broken by lower wallclock
    assert ranked[2] is a


def test_select_top_k_falls_back_to_looser_threshold(tmp_path: Path) -> None:
    root = tmp_path / "cands"
    # Only one candidate under strict 1.072; two more under fallback 1.075.
    _write_seed(root / "C01", "C01", 1, 1.071, 580.0, 1)
    _write_seed(root / "C02", "C02", 1, 1.074, 580.0, 1)
    _write_seed(root / "C03", "C03", 1, 1.0745, 580.0, 1)
    top = select_top_k(root, k=3)
    assert len(top) == 3  # fallback kicked in to fill the slate
    assert top[0]["candidate_id"] == "C01"


def test_winner_significance_record_verdict(tmp_path: Path) -> None:
    winner = tmp_path / "win"
    base = tmp_path / "base"
    for i, b in enumerate([1.0762, 1.0768, 1.0759, 1.0765, 1.0761]):
        _write_seed(winner, "WIN", i, b, 580.0, 15_000_000)
    for i, b in enumerate([1.0801, 1.0808, 1.0799, 1.0805, 1.0802]):
        _write_seed(base, "BASE", i, b, 585.0, 15_000_000)
    res = winner_significance(winner, base)
    assert res["delta"] < 0
    assert res["significant_at_001"] is True
    # winner mean ~1.0763 is under the default record ceiling 1.07906
    assert res["record_eligible"] is True
