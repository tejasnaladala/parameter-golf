#!/usr/bin/env python3
"""Drive a sweep: run every candidate at the triage seed, then print the top K.

This is the single-seed factorial step. It reads the matrix, runs each candidate
once (skipping any whose result already exists, so it is resumable), and prints
the top candidates by mean BPB with the wallclock tiebreak. Promote those to a
multi-seed confirmation run by re-invoking with more seeds.

Run the watchdog (scripts/watch.py) in a separate process while this runs.

Usage:
    python scripts/run_sweep.py --instance-file outputs/instance.json \\
        --matrix configs/matrix.yaml --seed 42 -k 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from pgolf.select import Constraints, select_top_k
from pgolf.sweep import run_candidate


def main() -> int:
    p = argparse.ArgumentParser(description="Run the single-seed factorial sweep.")
    p.add_argument("--instance-file", default="outputs/instance.json")
    p.add_argument("--matrix", default="configs/matrix.yaml")
    p.add_argument("--output-base", default="outputs/candidates")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-k", type=int, default=3)
    args = p.parse_args()

    matrix = yaml.safe_load(Path(args.matrix).read_text())
    candidate_ids = [c["id"] for c in matrix["candidates"]]
    total = len(candidate_ids)
    failed: list[str] = []

    for i, cid in enumerate(candidate_ids, start=1):
        out_file = Path(args.output_base) / cid / f"seed_{args.seed}.json"
        if out_file.exists():
            print(f"[{i}/{total}] {cid}: already complete, skipping")
            continue
        print(f"[{i}/{total}] {cid}: running seed {args.seed}")
        try:
            result = run_candidate(
                cid,
                args.seed,
                args.instance_file,
                matrix_path=args.matrix,
                output_base=args.output_base,
            )
            print(f"[{i}/{total}] {cid}: BPB {result['val_bpb_mean']:.5f}")
        except Exception as e:  # noqa: BLE001 - one bad candidate must not stop the sweep
            print(f"[{i}/{total}] {cid}: FAILED ({e})", file=sys.stderr)
            failed.append(cid)

    print(f"\nSweep complete. {total - len(failed)}/{total} succeeded.")
    if failed:
        print(f"Failed: {', '.join(failed)}", file=sys.stderr)

    print(f"\nTop {args.k} by (BPB, wallclock):")
    top = select_top_k(Path(args.output_base), k=args.k, constraints=Constraints())
    for rank, s in enumerate(top, start=1):
        wc = s["wallclock_max"]
        print(f"  {rank}. {s['candidate_id']}  BPB {s['bpb_mean']:.5f}  wallclock {wc:.0f}s")
    return 0 if top else 2


if __name__ == "__main__":
    sys.exit(main())
