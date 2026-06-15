"""SLURM cluster backend.

Many free GPU pools are SLURM clusters (university HPC, shared research
clusters). This backend talks SLURM over SSH to a login node and supports a
variable GPU count, so you can run cheap single-seed triage on 2 or 4 GPUs even
when the queue will not hand you a full 8-GPU node.

Configure with environment variables:

  PGOLF_SLURM_SSH_STR     'ssh <user>@login.cluster.example.edu'
  PGOLF_SLURM_ACCOUNT     SLURM account to charge
  PGOLF_SLURM_PARTITION   partition name, e.g. 'gpu' or a preemptible 'ckpt'
  PGOLF_SLURM_GPU_TYPE    GRES GPU type, e.g. 'h100', 'a40', 'l40'
  PGOLF_SLURM_GPU_COUNT   GPUs per node: 1 / 2 / 4 / 8
  PGOLF_SLURM_SCRATCH_DIR scratch path the job runs in, e.g. '/scratch/<user>'

Optional:

  PGOLF_SLURM_QOS         quality-of-service name (blank to omit)
  PGOLF_SLURM_TIME_LIMIT  wall-time limit, default '02:00:00'
  PGOLF_SLURM_NODES       node count, default 1
  PGOLF_SLURM_CUDA_MODULE module to load, default 'cuda/12.4'
"""

from __future__ import annotations

import os
import shlex
import sys
import time

from pgolf.backends.base import Instance, parse_ssh_str, ssh_run


def _required(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        sys.exit(
            f"missing env var {name}. Required SLURM vars:\n"
            "  PGOLF_SLURM_SSH_STR='ssh <user>@login.cluster.example.edu'\n"
            "  PGOLF_SLURM_ACCOUNT='<your-slurm-account>'\n"
            "  PGOLF_SLURM_PARTITION='gpu'\n"
            "  PGOLF_SLURM_GPU_TYPE='h100'\n"
            "  PGOLF_SLURM_GPU_COUNT='8'\n"
            "  PGOLF_SLURM_SCRATCH_DIR='/scratch/<user>'"
        )
    return val


class SLURMBackend:
    """SLURM cluster adapter with a variable GPU count."""

    def __init__(self) -> None:
        self._ssh_argv = parse_ssh_str(_required("PGOLF_SLURM_SSH_STR"))
        self._account = _required("PGOLF_SLURM_ACCOUNT")
        self._partition = _required("PGOLF_SLURM_PARTITION")
        self._gpu_type = _required("PGOLF_SLURM_GPU_TYPE")
        self._gpu_count = int(_required("PGOLF_SLURM_GPU_COUNT"))
        self._scratch = _required("PGOLF_SLURM_SCRATCH_DIR")
        self._qos = os.environ.get("PGOLF_SLURM_QOS", "")
        self._time_limit = os.environ.get("PGOLF_SLURM_TIME_LIMIT", "02:00:00")
        self._nodes = int(os.environ.get("PGOLF_SLURM_NODES", "1"))
        self._cuda_module = os.environ.get("PGOLF_SLURM_CUDA_MODULE", "cuda/12.4")

    def provision(self, gpu_type: str = "", gpu_count: int = 0) -> Instance:
        return Instance(
            instance_id=f"slurm-{self._partition}-{self._gpu_type}x{self._gpu_count}",
            ssh_argv=self._ssh_argv,
            gpu_type=self._gpu_type,
            gpu_count=self._gpu_count,
            backend="slurm",
            metadata={
                "account": self._account,
                "partition": self._partition,
                "qos": self._qos,
                "scratch": self._scratch,
                "time_limit": self._time_limit,
                "nodes": self._nodes,
            },
        )

    def ssh_exec(self, instance: Instance, cmd: str, timeout: int = 60) -> tuple[int, str, str]:
        return ssh_run(instance.ssh_argv, cmd, timeout)

    def show_availability(self, instance: Instance) -> str:
        """Run sinfo to show what GPU resources are currently free."""
        rc, stdout, _ = self.ssh_exec(
            instance,
            f"sinfo -p {self._partition} -o '%P %a %D %T %G %m %f' --noheader",
            timeout=20,
        )
        return stdout.strip() if rc == 0 else "(sinfo failed)"

    def submit_job(
        self,
        instance: Instance,
        job_name: str,
        train_script_path: str,
        env_vars: dict,
    ) -> str:
        """sbatch a training job. train_script_path is relative to scratch/parameter-golf."""
        env_lines = "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in env_vars.items())
        qos_line = f"#SBATCH --qos={self._qos}" if self._qos else ""

        sbatch = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account={self._account}
#SBATCH --partition={self._partition}
{qos_line}
#SBATCH --nodes={self._nodes}
#SBATCH --gres=gpu:{self._gpu_type}:{self._gpu_count}
#SBATCH --time={self._time_limit}
#SBATCH --output={self._scratch}/pgolf-logs/{job_name}-%j.out
#SBATCH --error={self._scratch}/pgolf-logs/{job_name}-%j.err

set -euo pipefail
mkdir -p {self._scratch}/pgolf-logs

module load {self._cuda_module} || true

{env_lines}

export PYTHONUSERBASE={self._scratch}/.local
export PATH=$PYTHONUSERBASE/bin:$PATH

cd {self._scratch}/parameter-golf
torchrun --nproc-per-node={self._gpu_count} {train_script_path}

touch {self._scratch}/pgolf-logs/{job_name}-DONE
"""

        write_cmd = f"cat > /tmp/sbatch-{job_name}.sh << 'SBATCH_EOF'\n{sbatch}\nSBATCH_EOF"
        rc, _, err = self.ssh_exec(instance, write_cmd, timeout=30)
        if rc != 0:
            sys.exit(f"failed to write sbatch script: {err}")

        rc, stdout, err = self.ssh_exec(instance, f"sbatch /tmp/sbatch-{job_name}.sh", timeout=30)
        if rc != 0:
            sys.exit(f"sbatch submit failed: {err}")

        for word in stdout.strip().split():
            if word.isdigit():
                return word
        sys.exit(f"could not parse job id from: {stdout}")

    def wait_for_job(
        self, instance: Instance, job_id: str, poll_interval: int = 30, max_wait: int = 7200
    ) -> tuple[str, dict]:
        elapsed = 0
        while elapsed < max_wait:
            rc, stdout, _ = self.ssh_exec(
                instance, f"squeue -j {job_id} -h -o '%T %M'", timeout=15
            )
            if rc != 0 or not stdout.strip():
                break
            print(f"  job {job_id}: {stdout.strip()}", file=sys.stderr)
            time.sleep(poll_interval)
            elapsed += poll_interval

        rc, stdout, _ = self.ssh_exec(
            instance,
            f"sacct -j {job_id} -X -n -o State,Elapsed,MaxRSS,ExitCode -P",
            timeout=15,
        )
        if rc != 0 or not stdout.strip():
            return ("UNKNOWN", {})
        parts = stdout.strip().split("|")
        return (
            parts[0].strip() if parts else "UNKNOWN",
            {
                "elapsed": parts[1] if len(parts) > 1 else "",
                "max_rss": parts[2] if len(parts) > 2 else "",
                "exit_code": parts[3] if len(parts) > 3 else "",
            },
        )

    def cancel_job(self, instance: Instance, job_id: str) -> None:
        rc, _, err = self.ssh_exec(instance, f"scancel {job_id}", timeout=15)
        if rc != 0:
            print(f"scancel {job_id} failed: {err}", file=sys.stderr)

    def pause(self, instance: Instance) -> None:
        """SLURM jobs end when the script finishes or the time limit hits."""

    def terminate(self, instance: Instance) -> None:
        """No instance to destroy; cancel jobs with cancel_job instead."""

    def gpu_util(self, instance: Instance) -> float:
        """Login nodes do not see compute-node GPUs; utilization is N/A here."""
        return -1.0
