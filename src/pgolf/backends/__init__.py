"""Pluggable compute backends.

A backend is anything that can hand the pipeline an SSH-reachable instance,
run a command on it, report GPU utilization, and (optionally) pause or tear it
down. The rest of the pipeline talks only to the :class:`Backend` protocol, so
swapping a free university SLURM cluster for a rented cloud box is a one-line
config change, not a code change.

Select a backend with the ``PGOLF_BACKEND`` environment variable:

- ``ssh``   generic SSH-reachable GPU rig, configured via ``PGOLF_SSH_*`` vars.
- ``slurm`` a SLURM login node that schedules jobs, via ``PGOLF_SLURM_*`` vars.

To add a paid cloud provider, implement the :class:`Backend` protocol in a new
module and register it in :func:`get_backend`. The provided backends read all
connection details and credentials from environment variables and never accept
secrets on the command line, which keeps them out of the process table.
"""

from pgolf.backends.base import (
    Backend,
    Instance,
    load_instance,
    parse_ssh_str,
    save_instance,
    ssh_run,
)
from pgolf.backends.registry import get_backend
from pgolf.backends.slurm_backend import SLURMBackend
from pgolf.backends.ssh_backend import SSHBackend

__all__ = [
    "Backend",
    "Instance",
    "SSHBackend",
    "SLURMBackend",
    "get_backend",
    "load_instance",
    "save_instance",
    "parse_ssh_str",
    "ssh_run",
]
