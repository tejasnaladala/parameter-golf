#!/usr/bin/env python3
"""Run the divergence/idle/timeout watchdog against a provisioned instance.

Run this in a separate process from the sweep driver. It polls the instance and
pauses it on any of: training finished, sustained GPU idle, loss divergence, or
a hard wallclock cap.

Usage:
    python scripts/watch.py outputs/instance.json
"""

from __future__ import annotations

import sys

from pgolf.backends import get_backend, load_instance
from pgolf.sweep import Watchdog, WatchdogConfig


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit(f"usage: {sys.argv[0]} <instance_file>")

    instance = load_instance(sys.argv[1])
    backend = get_backend()
    watchdog = Watchdog(backend, instance, WatchdogConfig())

    print(f"Watching {instance.backend}:{instance.instance_id}")
    trigger = watchdog.run()
    print(f"Watchdog stopped on trigger: {trigger}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
