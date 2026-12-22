#!/usr/bin/env python3
"""Simple no-progress watchdog for a pipeline process.

Env `V41_WATCHDOG_SECS` (0 disables).  Code that makes progress calls
`watchdog.touch()`; if no touch happens for that many seconds the process prints
a marker and exits with code 42, so launch.sh/window_*.sh can clean up and retry
the (resumable) run.  Used because a GB10 unified-memory stall can spin one CPU
core forever inside a CUDA copy.
"""
import os
import threading
import time

_last = time.time()


def touch():
    global _last
    _last = time.time()


def start(default_secs=240.0):
    try:
        secs = float(os.environ.get("V41_WATCHDOG_SECS", default_secs) or 0)
    except ValueError:
        secs = float(default_secs)
    if secs <= 0:
        return None

    def _run():
        while True:
            time.sleep(5)
            idle = time.time() - _last
            if idle > secs:
                print(f"[watchdog] no progress for {idle:.0f}s (> {secs:.0f}s) — aborting pid={os.getpid()}", flush=True)
                os._exit(42)

    t = threading.Thread(target=_run, name="v41-watchdog", daemon=True)
    t.start()
    return t
