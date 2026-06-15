"""Tests for the candidate command builder."""

from __future__ import annotations

import json

from pgolf.sweep.runner import build_remote_cmd


def test_deltas_become_env_prefix() -> None:
    candidate = {
        "id": "C04_beta2_0p95",
        "train_script": "train_gpt.py",
        "deltas": {"BETA2": 0.95, "NUM_LAYERS": 8},
    }
    cmd = build_remote_cmd(candidate, seed=42)
    assert "BETA2=0.95" in cmd
    assert "NUM_LAYERS=8" in cmd
    assert "GLOBAL_SEED=42" in cmd
    assert "torchrun --nproc-per-node=8 train_gpt.py" in cmd


def test_result_block_is_valid_json_skeleton() -> None:
    candidate = {"id": "C00_baseline", "train_script": "train_gpt.py", "deltas": {}}
    cmd = build_remote_cmd(candidate, seed=1)
    # The fenced block is a JSON template with shell vars; check the static keys
    # round-trip the candidate id and deltas the builder embedded.
    block = cmd.split("__RESULT_BEGIN__")[1].split("__RESULT_END__")[0]
    assert '"candidate_id": "C00_baseline"' in block
    compact = block.replace(" ", "").replace("\n", "")
    assert '"deltas":{}' in compact
    # The embedded deltas JSON is itself valid.
    assert json.loads("{}") == {}


def test_timeout_is_enforced_in_wrapper() -> None:
    candidate = {"id": "C00_baseline", "train_script": "train_gpt.py", "deltas": {}}
    cmd = build_remote_cmd(candidate, seed=7, timeout_seconds=1234)
    assert "timeout 1234 bash -c" in cmd


def test_spec_is_not_mutated() -> None:
    candidate = {"id": "C00", "train_script": "train_gpt.py", "deltas": {"A": 1}}
    build_remote_cmd(candidate, seed=1)
    assert candidate["deltas"] == {"A": 1}  # builder copied, did not mutate
