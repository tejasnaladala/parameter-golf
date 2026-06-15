"""Watchdog for long GPU runs.

A sweep can run unattended for hours. Two failure modes waste the most money:
a run that hangs (the GPU sits idle but the instance keeps billing), and a run
that diverges (loss goes to NaN or climbs, so every further step is wasted).
This watchdog polls the instance over the configured backend and stops it on
any of four conditions:

1. The training wrapper finished (a ``/home/DONE`` sentinel exists).
2. GPU utilization stayed near zero for several consecutive polls, but only
   after bootstrap finished, so a slow data-prep stage is not mistaken for a
   hang.
3. The training log shows divergence: a NaN or Inf loss, or a loss that has
   climbed well above its running minimum.
4. A hard wallclock cap is exceeded, as a final backstop.

On any trigger it calls ``backend.pause(instance)``, which frees the GPU. The
pause is retried before the watchdog gives up, because a transient SSH failure
should not leave a billing instance running.

Run it in a separate process from the sweep driver. It is backend-agnostic: it
only uses the ``Backend`` protocol, so the same watchdog guards an SSH rig or a
SLURM job.
"""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass

from pgolf.backends import Backend, Instance

_LOSS_RE = re.compile(r"(?:^|\s)(?:train_)?loss[:= ]+([0-9]*\.?[0-9]+)", re.IGNORECASE)


@dataclass(frozen=True)
class WatchdogConfig:
    poll_interval_seconds: int = 120
    idle_polls_before_pause: int = 5  # consecutive idle polls that count as a hang
    idle_util_threshold: float = 0.05  # below this fraction counts as idle
    hard_cap_seconds: int = 21_600  # 6 hours
    done_sentinel: str = "/home/DONE"
    bootstrap_sentinel: str = "/home/BOOTSTRAP_DONE"
    log_path: str = "/home/log.txt"
    divergence_ratio: float = 1.5  # loss above min * this counts as diverging
    pause_retries: int = 3


class Watchdog:
    """Polls one instance and pauses it on done, hang, divergence, or timeout."""

    def __init__(self, backend: Backend, instance: Instance, config: WatchdogConfig | None = None):
        self._backend = backend
        self._instance = instance
        self._cfg = config or WatchdogConfig()

    def _remote_file_exists(self, path: str) -> bool:
        rc, out, _ = self._backend.ssh_exec(
            self._instance, f"test -f {path} && echo YES || echo NO", timeout=30
        )
        return rc == 0 and "YES" in out

    def _latest_losses(self, max_lines: int = 200) -> list[float]:
        """Tail the training log and pull recent numeric loss values."""
        rc, out, _ = self._backend.ssh_exec(
            self._instance, f"tail -n {max_lines} {self._cfg.log_path} 2>/dev/null || true", timeout=30
        )
        if rc != 0 or not out:
            return []
        losses: list[float] = []
        for line in out.splitlines():
            if "nan" in line.lower() or "inf" in line.lower():
                losses.append(float("nan"))
                continue
            m = _LOSS_RE.search(line)
            if m:
                losses.append(float(m.group(1)))
        return losses

    def _is_diverging(self) -> bool:
        losses = self._latest_losses()
        if not losses:
            return False
        # NaN compares unequal to itself; Inf is an explicit check.
        if any(x != x or x == float("inf") for x in losses):
            return True
        finite = [x for x in losses if x == x]
        running_min = min(finite)
        latest = losses[-1]
        return latest > running_min * self._cfg.divergence_ratio

    def _pause(self, reason: str) -> bool:
        """Pause the instance, retrying on transient failure."""
        print(f"[watchdog] pausing: {reason}", file=sys.stderr)
        for attempt in range(self._cfg.pause_retries):
            try:
                self._backend.pause(self._instance)
                print(f"[watchdog] paused {self._instance.backend}:{self._instance.instance_id}")
                return True
            except SystemExit:
                raise
            except Exception as e:  # noqa: BLE001 - we retry every failure
                print(f"[watchdog] pause attempt {attempt + 1} failed: {e}", file=sys.stderr)
                if attempt < self._cfg.pause_retries - 1:
                    time.sleep(5 * (attempt + 1))
        print(
            f"[watchdog] PAUSE FAILED for {self._instance.instance_id}, manual intervention needed",
            file=sys.stderr,
        )
        return False

    def run(self) -> str:
        """Poll until a trigger fires. Returns the trigger name.

        Trigger names: "done", "idle", "divergence", "hard_cap". Raises
        SystemExit(2) if a pause was needed but could not be completed.
        """
        cfg = self._cfg
        start = time.monotonic()
        idle_count = 0
        bootstrap_done = False

        while True:
            elapsed = time.monotonic() - start

            if elapsed > cfg.hard_cap_seconds:
                if not self._pause("hard wallclock cap exceeded"):
                    raise SystemExit(2)
                return "hard_cap"

            # Do not arm idle or divergence checks until bootstrap finished, so a
            # long data-prep stage is not read as a hang.
            if not bootstrap_done:
                if self._remote_file_exists(cfg.bootstrap_sentinel):
                    bootstrap_done = True
                    print("[watchdog] bootstrap done, monitoring armed")
                else:
                    time.sleep(cfg.poll_interval_seconds)
                    continue

            if self._remote_file_exists(cfg.done_sentinel):
                if not self._pause("training wrapper finished"):
                    raise SystemExit(2)
                return "done"

            if self._is_diverging():
                if not self._pause("loss diverged (NaN/Inf or climbing)"):
                    raise SystemExit(2)
                return "divergence"

            util = self._backend.gpu_util(self._instance)
            if util < 0:
                # Query failed (network/ssh hiccup). Skip this cycle.
                time.sleep(cfg.poll_interval_seconds)
                continue

            if util < cfg.idle_util_threshold:
                idle_count += 1
                print(f"[watchdog] util={util:.3f} idle ({idle_count}/{cfg.idle_polls_before_pause})")
                if idle_count >= cfg.idle_polls_before_pause:
                    if not self._pause("sustained GPU idle (likely hung)"):
                        raise SystemExit(2)
                    return "idle"
            else:
                idle_count = 0

            time.sleep(cfg.poll_interval_seconds)
