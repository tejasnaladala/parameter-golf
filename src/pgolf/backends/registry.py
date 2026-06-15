"""Backend selection by environment variable."""

from __future__ import annotations

import os
import sys

from pgolf.backends.base import Backend


def get_backend() -> Backend:
    """Return the configured backend.

    Selected by ``PGOLF_BACKEND``:

      ssh    generic SSH-reachable GPU rig (default)
      slurm  SLURM login node that schedules jobs

    Imports are deferred so a missing env var for one backend never breaks the
    other.
    """
    name = os.environ.get("PGOLF_BACKEND", "ssh").lower()
    if name == "ssh":
        from pgolf.backends.ssh_backend import SSHBackend
        return SSHBackend()
    if name == "slurm":
        from pgolf.backends.slurm_backend import SLURMBackend
        return SLURMBackend()
    sys.exit(f"unknown PGOLF_BACKEND='{name}'. valid: ssh, slurm")
