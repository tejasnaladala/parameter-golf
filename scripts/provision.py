#!/usr/bin/env python3
"""Provision a compute instance and save its handle for later steps.

Selects the backend from PGOLF_BACKEND (ssh or slurm) and writes the instance
handle to outputs/instance.json. For the ssh and slurm backends the box is
pre-provisioned, so this just resolves and records the static handle.

Usage:
    PGOLF_BACKEND=ssh PGOLF_SSH_STR='ssh user@host' python scripts/provision.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from pgolf.backends import get_backend, save_instance


def main() -> int:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "instance.json"

    if out_file.exists():
        print(f"{out_file} already exists; reusing it. Delete it to provision fresh.")
        return 0

    backend = get_backend()
    print(f"Provisioning via {type(backend).__name__} ...")

    gpu_type = os.environ.get("PGOLF_GPU_TYPE", "H100_SXM")
    gpu_count = int(os.environ.get("PGOLF_GPU_COUNT", "8"))

    instance = backend.provision(gpu_type=gpu_type, gpu_count=gpu_count)
    save_instance(instance, str(out_file))

    print(
        f"Instance ready: {instance.instance_id} "
        f"({instance.backend}, {instance.gpu_count}x{instance.gpu_type})"
    )
    print(f"Handle saved to {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
