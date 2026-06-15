"""Selection logic: filter candidates by BPB, wallclock, and significance.

This runs between phases of a sweep to gate promotion:

- After the single-seed factorial: pick the top K for multi-seed promotion.
- After multi-seed promotion: pick a winner for a higher-seed confirmation run.
- After confirmation: decide whether the winner clears a record-class threshold.

A "candidate" is a directory holding one or more ``seed_*.json`` result files.
Each result records a per-seed validation BPB, the train wallclock in seconds,
and the artifact size in bytes. The selector reads them, aggregates per
candidate, drops anything that busts a hard constraint, and ranks the rest by
mean BPB with wallclock as the tiebreak. The wallclock tiebreak matters because
two configs at the same BPB are not equal: the one with more headroom under the
time cap is the safer submission and the better base for further compute.

All thresholds live in a :class:`Constraints` dataclass so the same code works
for any track with a time cap, a size cap, and a target BPB.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from pgolf.select.stats import welch_one_sided


@dataclass(frozen=True)
class Constraints:
    """Hard caps and target thresholds for one track.

    Defaults match a 10-minute / 16 MB track: a 600 second train cap, a
    16,000,000 byte artifact cap, and a small wallclock headroom so a submission
    that measured at 598s on your hardware does not bust the cap on theirs.
    """

    max_artifact_bytes: int = 16_000_000
    max_train_seconds: float = 600.0
    max_eval_seconds: float = 600.0
    wallclock_headroom: float = 5.0  # require train <= max_train - headroom
    bpb_target: float = 1.072  # strict eligibility threshold
    bpb_fallback: float = 1.075  # looser threshold if too few pass strict
    record_bpb_ceiling: float = 1.07906  # mean must clear this for a record claim

    @property
    def train_cap(self) -> float:
        return self.max_train_seconds - self.wallclock_headroom


def load_seed_results(candidate_dir: Path) -> list[dict]:
    """Load all ``seed_*.json`` files for one candidate, sorted by name."""
    return [json.loads(p.read_text()) for p in sorted(candidate_dir.glob("seed_*.json"))]


def candidate_summary(candidate_dir: Path) -> dict | None:
    """Aggregate per-seed results into one summary dict, or None if no seeds."""
    seeds = load_seed_results(candidate_dir)
    if not seeds:
        return None
    bpbs = [s["val_bpb_mean"] for s in seeds]
    wallclocks = [s["wallclock_train_seconds"] for s in seeds]
    artifact_sizes = [s["artifact_size_bytes"] for s in seeds]
    luts_verified = all(s.get("lut_verified", False) for s in seeds)

    n = len(bpbs)
    bpb_mean = sum(bpbs) / n
    bpb_std = (
        (sum((b - bpb_mean) ** 2 for b in bpbs) / (n - 1)) ** 0.5
        if n > 1 else None
    )

    return {
        "candidate_id": seeds[0]["candidate_id"],
        "n_seeds": n,
        "bpb_mean": bpb_mean,
        "bpb_std": bpb_std,
        "wallclock_max": max(wallclocks),
        "artifact_size_max": max(artifact_sizes),
        "luts_verified": luts_verified,
        "raw_bpbs": bpbs,
    }


def filter_eligible(
    summaries: Iterable[dict],
    constraints: Constraints,
    bpb_threshold: float | None = None,
) -> list[dict]:
    """Drop candidates that fail any hard constraint."""
    threshold = constraints.bpb_target if bpb_threshold is None else bpb_threshold
    eligible = []
    for s in summaries:
        if not s["luts_verified"]:
            continue
        if s["wallclock_max"] > constraints.train_cap:
            continue
        if s["artifact_size_max"] > constraints.max_artifact_bytes:
            continue
        if s["bpb_mean"] > threshold:
            continue
        eligible.append(s)
    return eligible


def rank_for_promotion(summaries: list[dict]) -> list[dict]:
    """Rank by (bpb_mean ascending, wallclock_max ascending), lexicographic.

    The wallclock tiebreak prefers the config with more headroom under the cap.
    """
    return sorted(summaries, key=lambda s: (s["bpb_mean"], s["wallclock_max"]))


def select_top_k(
    candidates_dir: Path,
    k: int = 3,
    constraints: Constraints | None = None,
) -> list[dict]:
    """Walk candidates_dir, summarize each, filter, rank, return the top K.

    Falls back to the looser BPB threshold if fewer than K candidates pass the
    strict one, so a sweep that ran hot still yields something to promote.
    """
    constraints = constraints or Constraints()
    all_summaries = []
    for cand_dir in sorted(candidates_dir.iterdir()):
        if not cand_dir.is_dir():
            continue
        s = candidate_summary(cand_dir)
        if s is not None:
            all_summaries.append(s)

    eligible = filter_eligible(all_summaries, constraints)
    if len(eligible) < k:
        print(
            f"only {len(eligible)} candidates pass strict "
            f"(<= {constraints.bpb_target} BPB), falling back to "
            f"{constraints.bpb_fallback}",
            file=sys.stderr,
        )
        eligible = filter_eligible(all_summaries, constraints, constraints.bpb_fallback)

    return rank_for_promotion(eligible)[:k]


def winner_significance(
    winner_dir: Path,
    baseline_dir: Path,
    constraints: Constraints | None = None,
) -> dict:
    """Welch's t-test of winner vs baseline, plus a record-eligibility verdict.

    A winner is record-eligible only if it clears every gate at once: mean BPB
    under the record ceiling, a significant one-sided improvement over the
    baseline at p<0.01, and both hard caps respected on every seed.
    """
    constraints = constraints or Constraints()
    w = candidate_summary(winner_dir)
    b = candidate_summary(baseline_dir)
    if w is None or b is None:
        raise ValueError("missing seeds for winner or baseline")

    test = welch_one_sided(w["raw_bpbs"], b["raw_bpbs"])
    return {
        "winner_id": w["candidate_id"],
        "winner_n": w["n_seeds"],
        "winner_bpb_mean": w["bpb_mean"],
        "winner_bpb_std": w["bpb_std"],
        "baseline_id": b["candidate_id"],
        "baseline_n": b["n_seeds"],
        "baseline_bpb_mean": b["bpb_mean"],
        "baseline_bpb_std": b["bpb_std"],
        "delta": test.delta,
        "t": test.t,
        "df": test.df,
        "p_one_sided": test.p_one_sided,
        "significant_at_001": test.significant_at_001,
        "significant_at_005": test.significant_at_005,
        "record_eligible": (
            w["bpb_mean"] <= constraints.record_bpb_ceiling
            and test.significant_at_001
            and w["wallclock_max"] <= constraints.train_cap
            and w["artifact_size_max"] <= constraints.max_artifact_bytes
            and w["luts_verified"]
        ),
    }


def _constraints_from_args(args: argparse.Namespace) -> Constraints:
    base = Constraints()
    overrides = {}
    if getattr(args, "bpb_threshold", None) is not None:
        overrides["bpb_target"] = args.bpb_threshold
    if getattr(args, "fallback_threshold", None) is not None:
        overrides["bpb_fallback"] = args.fallback_threshold
    return replace(base, **overrides)


def main() -> int:
    p = argparse.ArgumentParser(description="Select and significance-test sweep candidates.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_top = sub.add_parser("top", help="select the top K candidates for promotion")
    p_top.add_argument("--candidates-dir", type=Path, required=True)
    p_top.add_argument("-k", type=int, default=3)
    p_top.add_argument("--bpb-threshold", type=float, default=None)
    p_top.add_argument("--fallback-threshold", type=float, default=None)

    p_sig = sub.add_parser("significance", help="Welch's t-test winner vs baseline")
    p_sig.add_argument("--winner-dir", type=Path, required=True)
    p_sig.add_argument("--baseline-dir", type=Path, required=True)

    args = p.parse_args()

    if args.cmd == "top":
        top = select_top_k(args.candidates_dir, args.k, _constraints_from_args(args))
        print(json.dumps(top, indent=2))
        if not top:
            print("no candidates passed selection, abort promotion", file=sys.stderr)
            return 2
        return 0

    if args.cmd == "significance":
        result = winner_significance(args.winner_dir, args.baseline_dir)
        print(json.dumps(result, indent=2))
        return 0 if result["record_eligible"] else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
