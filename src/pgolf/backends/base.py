"""Backend protocol, the Instance handle, and shared SSH helpers.

Two security choices are baked in here and worth keeping:

- Commands run via ``subprocess`` with an argv list and ``shell=False``, so a
  hostname or path with shell metacharacters cannot turn into a command
  injection.
- Credentials come from environment variables, never from the command line, so
  they do not leak into ``ps aux`` or shell history.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Instance:
    """A provisioned, SSH-reachable compute instance."""

    instance_id: str
    ssh_argv: list[str]  # full argv for ssh, e.g. ["ssh", "-p", "2222", "user@host"]
    gpu_type: str
    gpu_count: int
    backend: str
    metadata: dict


class Backend(Protocol):
    """Interface every compute backend must implement."""

    def provision(self, gpu_type: str, gpu_count: int) -> Instance: ...
    def ssh_exec(self, instance: Instance, cmd: str, timeout: int = 60) -> tuple[int, str, str]: ...
    def pause(self, instance: Instance) -> None: ...
    def terminate(self, instance: Instance) -> None: ...
    def gpu_util(self, instance: Instance) -> float: ...  # 0.0-1.0, or -1.0 on failure


def parse_ssh_str(ssh_str: str) -> list[str]:
    """Convert ``'ssh -p 2222 user@host'`` into an argv list.

    Uses shlex so quoting in the configured string is handled the same way a
    shell would, without ever invoking a shell.
    """
    return shlex.split(ssh_str)


def ssh_run(ssh_argv: list[str], remote_cmd: str, timeout: int) -> tuple[int, str, str]:
    """Execute remote_cmd over SSH, never via a local shell.

    Returns (returncode, stdout, stderr). On timeout returns rc 124; if the ssh
    binary is missing returns rc 127. The remote command is passed as a single
    argument so ssh forwards it to the remote shell intact.
    """
    full_argv = list(ssh_argv) + [
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=30",
        remote_cmd,
    ]
    try:
        proc = subprocess.run(
            full_argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        return 124, "", f"ssh exec timeout after {timeout}s: {e}"
    except FileNotFoundError as e:
        return 127, "", f"ssh binary not found: {e}"


def gpu_util_via_ssh(ssh_argv: list[str]) -> float:
    """Mean GPU utilization in [0, 1] across all GPUs, or -1.0 on failure."""
    rc, stdout, _ = ssh_run(
        ssh_argv,
        "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits",
        timeout=15,
    )
    if rc != 0 or not stdout.strip():
        return -1.0
    utils = [int(x.strip()) for x in stdout.strip().split("\n") if x.strip().isdigit()]
    return sum(utils) / len(utils) / 100.0 if utils else -1.0


def save_instance(instance: Instance, path: str) -> None:
    """Persist instance metadata so later steps can find the same box."""
    with open(path, "w") as f:
        json.dump(
            {
                "instance_id": instance.instance_id,
                "ssh_argv": instance.ssh_argv,
                "gpu_type": instance.gpu_type,
                "gpu_count": instance.gpu_count,
                "backend": instance.backend,
                "metadata": instance.metadata,
            },
            f,
            indent=2,
        )


def load_instance(path: str) -> Instance:
    with open(path) as f:
        d = json.load(f)
    return Instance(
        instance_id=d["instance_id"],
        ssh_argv=d["ssh_argv"],
        gpu_type=d["gpu_type"],
        gpu_count=d["gpu_count"],
        backend=d["backend"],
        metadata=d.get("metadata", {}),
    )
