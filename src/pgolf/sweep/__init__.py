"""Sweep harness: run candidates, parse results, watch for divergence."""

from pgolf.sweep.runner import build_remote_cmd, run_candidate
from pgolf.sweep.watchdog import Watchdog, WatchdogConfig

__all__ = [
    "build_remote_cmd",
    "run_candidate",
    "Watchdog",
    "WatchdogConfig",
]
