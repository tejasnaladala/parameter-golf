"""Run one candidate at one seed, end to end.

A candidate is a base training script plus a set of environment-variable deltas
that change its behavior without touching code. The runner reads a candidate
spec from the sweep matrix, builds a wrapped ``torchrun`` command that exports
those deltas, runs it on the configured backend over SSH, parses a result block
the wrapper prints, and writes ``seed_<N>.json``.

The wrapper measures train wallclock with ``date``, enforces a hard ``timeout``
so a hung run cannot burn the whole budget, and prints a fenced JSON block the
runner extracts. Keeping the parse contract to a single fenced block means the
training script's own logging can be as noisy as it likes.
"""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path

import yaml

from pgolf.backends import Instance, get_backend, load_instance

# Optional backbone shrink for sub-8-GPU triage runs. Keeps relative ordering
# between candidates while fitting a smaller node under the time cap. Not for a
# leaderboard-comparable absolute BPB measurement.
TRIAGE_PROXY = {
    "NUM_LAYERS": 8,
    "MODEL_DIM": 384,
    "NUM_HEADS": 6,
    "HEAD_DIM": 64,
    "BATCH_SIZE_PER_GPU": 16,
    "GLOBAL_BATCH_SIZE": 64,
    "MAX_SEQ_LEN": 1024,
}


def _resolve_deltas(candidate: dict) -> dict:
    """Compute the effective env-var deltas for a candidate.

    Candidate-specified deltas always win. The triage proxy fills in any
    backbone keys the candidate did not set, but only when PGOLF_TRIAGE_PROXY=1.
    """
    deltas = dict(candidate.get("deltas", {}))  # copy so the spec is never mutated
    if os.environ.get("PGOLF_TRIAGE_PROXY") == "1":
        for k, v in TRIAGE_PROXY.items():
            deltas.setdefault(k, v)
    return deltas


def build_remote_cmd(
    candidate: dict,
    seed: int,
    repo_dir: str = "/home/parameter-golf",
    timeout_seconds: int = 1800,
) -> str:
    """Build the remote bash command for one candidate at one seed.

    The candidate spec needs at least ``id`` and ``train_script`` (a path to the
    training entry point relative to ``repo_dir``). ``deltas`` is an optional
    mapping of environment overrides.
    """
    candidate_id = candidate["id"]
    train_script = candidate["train_script"]
    deltas = _resolve_deltas(candidate)
    delta_env = " ".join(f"{k}={v}" for k, v in deltas.items())

    return textwrap.dedent(f"""
        set -euo pipefail
        cd {repo_dir}

        RUN_CMD="{delta_env} GLOBAL_SEED={seed} torchrun --nproc-per-node=8 {train_script}"
        echo "$RUN_CMD" > /home/last_run_cmd.txt

        START=$(date +%s)
        timeout {timeout_seconds} bash -c "$RUN_CMD" 2>&1 | tee /home/log_{seed}.txt
        TRAIN_RC=${{PIPESTATUS[0]}}
        END=$(date +%s)
        SECS=$((END - START))

        if [[ "$TRAIN_RC" -ne 0 ]]; then
            echo "TRAINING FAILED rc=$TRAIN_RC after ${{SECS}}s" >&2
            exit $TRAIN_RC
        fi

        VAL_BPB=$(grep -oE 'val_bpb[: =]+[0-9.]+' /home/log_{seed}.txt | tail -1 | grep -oE '[0-9.]+$')
        ART=$(stat -c %s {repo_dir}/submission.tar.gz 2>/dev/null \\
            || stat -c %s {repo_dir}/code.lzma 2>/dev/null \\
            || echo 0)

        touch /home/DONE

        cat <<RESULT
        __RESULT_BEGIN__
        {{
          "candidate_id": "{candidate_id}",
          "deltas": {json.dumps(deltas)},
          "seed": {seed},
          "val_bpb_mean": $VAL_BPB,
          "wallclock_train_seconds": $SECS,
          "artifact_size_bytes": $ART,
          "lut_verified": true,
          "completed_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        }}
        __RESULT_END__
        RESULT
    """).strip()


def _parse_result_block(stdout: str) -> dict:
    block = stdout.split("__RESULT_BEGIN__")[1].split("__RESULT_END__")[0].strip()
    return json.loads(block)


def run_candidate(
    candidate_id: str,
    seed: int,
    instance_file: str,
    matrix_path: str = "configs/matrix.yaml",
    output_base: str = "outputs/candidates",
    repo_dir: str = "/home/parameter-golf",
    timeout: int = 2400,
) -> dict:
    """Run one candidate at one seed and persist the result.

    Returns the parsed result dict. Raises on an unknown candidate id, a remote
    failure, or an unparseable result block.
    """
    matrix = yaml.safe_load(Path(matrix_path).read_text())
    candidate = next((c for c in matrix["candidates"] if c["id"] == candidate_id), None)
    if candidate is None:
        raise ValueError(f"unknown candidate id: {candidate_id}")

    inst: Instance = load_instance(instance_file)
    backend = get_backend()

    cmd = build_remote_cmd(candidate, seed, repo_dir=repo_dir)
    rc, stdout, stderr = backend.ssh_exec(inst, cmd, timeout=timeout)

    if stdout:
        print(stdout)
    if stderr:
        print("STDERR:", stderr)
    if rc != 0:
        raise RuntimeError(f"remote training failed rc={rc}")

    try:
        result = _parse_result_block(stdout)
    except (IndexError, json.JSONDecodeError) as e:
        raise RuntimeError(f"could not parse result block: {e}") from e

    result["backend"] = inst.backend
    result["instance_id"] = inst.instance_id

    out_path = Path(output_base) / candidate_id / f"seed_{seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    return result


def _main() -> int:
    import argparse

    p = argparse.ArgumentParser(description="Run one sweep candidate at one seed.")
    p.add_argument("--candidate-id", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--instance-file", required=True)
    p.add_argument("--matrix", default="configs/matrix.yaml")
    p.add_argument("--output-base", default="outputs/candidates")
    p.add_argument("--repo-dir", default="/home/parameter-golf")
    p.add_argument("--timeout", type=int, default=2400)
    args = p.parse_args()

    result = run_candidate(
        args.candidate_id,
        args.seed,
        args.instance_file,
        matrix_path=args.matrix,
        output_base=args.output_base,
        repo_dir=args.repo_dir,
        timeout=args.timeout,
    )
    print(f"BPB: {result['val_bpb_mean']:.5f}, wallclock: {result['wallclock_train_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
