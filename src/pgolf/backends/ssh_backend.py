"""Generic SSH-reachable GPU rig.

This fits any box you can already reach over SSH: a rented cloud instance you
started by hand, a lab workstation, a friend's spare 8x GPU node. The pipeline
does not provision or bill it. You give it a complete ssh command and the GPU
shape; it gives back a static :class:`Instance` handle.

Configure with environment variables:

  PGOLF_SSH_STR        full ssh command, e.g.
                       'ssh -p 22 user@gpu.example.com -i ~/.ssh/rig_key'
  PGOLF_SSH_GPU_TYPE   GPU label for bookkeeping, e.g. 'H100_SXM' (default)
  PGOLF_SSH_GPU_COUNT  number of GPUs, e.g. '8' (default)

There is no billing API here, so ``terminate`` is a no-op and ``pause`` simply
kills the training process to free the GPU for whoever owns the hardware.
"""

from __future__ import annotations

import os
import sys

from pgolf.backends.base import (
    Instance,
    gpu_util_via_ssh,
    parse_ssh_str,
    ssh_run,
)


class SSHBackend:
    """A pre-provisioned, SSH-reachable GPU rig configured from the environment."""

    def __init__(self) -> None:
        ssh_str = os.environ.get("PGOLF_SSH_STR")
        if not ssh_str:
            sys.exit(
                "PGOLF_SSH_STR is not set. Provide a full ssh command, for example:\n"
                "  export PGOLF_SSH_STR='ssh -p 22 user@gpu.example.com -i ~/.ssh/rig_key'\n"
                "  export PGOLF_SSH_GPU_TYPE='H100_SXM'   # optional, default H100_SXM\n"
                "  export PGOLF_SSH_GPU_COUNT='8'         # optional, default 8"
            )
        self._ssh_argv = parse_ssh_str(ssh_str)
        self._gpu_type = os.environ.get("PGOLF_SSH_GPU_TYPE", "H100_SXM")
        self._gpu_count = int(os.environ.get("PGOLF_SSH_GPU_COUNT", "8"))

    def provision(self, gpu_type: str = "", gpu_count: int = 0) -> Instance:
        """The rig is already up. Return the static handle."""
        return Instance(
            instance_id="ssh-static",
            ssh_argv=self._ssh_argv,
            gpu_type=self._gpu_type,
            gpu_count=self._gpu_count,
            backend="ssh",
            metadata={"note": "pre-provisioned rig, no pause/terminate billing API"},
        )

    def ssh_exec(self, instance: Instance, cmd: str, timeout: int = 60) -> tuple[int, str, str]:
        return ssh_run(instance.ssh_argv, cmd, timeout)

    def pause(self, instance: Instance) -> None:
        """No billing API to pause, so kill the training job to free the GPU."""
        rc, _, err = self.ssh_exec(
            instance,
            "pkill -f torchrun || true; pkill -f train_gpt || true",
            timeout=15,
        )
        if rc not in (0, 1):  # rc 1 = no matching process, which is fine
            print(f"ssh pause: pkill returned {rc}: {err}", file=sys.stderr)

    def terminate(self, instance: Instance) -> None:
        """No-op. Whoever owns the hardware owns its lifecycle."""

    def gpu_util(self, instance: Instance) -> float:
        return gpu_util_via_ssh(instance.ssh_argv)
