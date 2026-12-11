# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Where the controller's event loop spends a rollout turn (opt-in, observation only).

Every agent of a rollout runs as a coroutine on the controller's one event loop, so
any CPU-bound step, garbage-collector pause or blocking call delays every other
agent's turn. This module measures that without changing behavior:

- loop lag: a task sleeps ``interval`` and records how late it wakes up;
- GC pauses: ``gc.callbacks`` time each collection, per generation;
- CPU: process and loop-thread CPU seconds per wall second;
- named phases: ``phase(name)`` / ``add(name, secs)`` accumulate wall time spent in
  code the caller marks (the turn path marks prompt planning, generate, parsing).

A one-line summary is logged every ``TT_CONTROLLER_PROFILE_SEC`` seconds (default 60)
under ``[controller-profile]``. Enable with ``TT_CONTROLLER_PROFILE=1``; off, every
entry point here is a no-op.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from typing import Iterator

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("TT_CONTROLLER_PROFILE", "0") == "1"


class _Stats:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.lags: list[float] = []
        self.gc_secs: dict[int, float] = defaultdict(float)
        self.gc_count: dict[int, int] = defaultdict(int)
        self.gc_max = 0.0
        self.phase_secs: dict[str, float] = defaultdict(float)
        self.phase_count: dict[str, int] = defaultdict(int)
        self.phase_max: dict[str, float] = defaultdict(float)


_stats = _Stats()
_lock = threading.Lock()
_gc_start: dict[int, float] = {}
_started = False


def _gc_callback(phase: str, info: dict) -> None:
    tid = threading.get_ident()
    if phase == "start":
        _gc_start[tid] = time.perf_counter()
        return
    t0 = _gc_start.pop(tid, None)
    if t0 is None:
        return
    dt = time.perf_counter() - t0
    gen = int(info.get("generation", -1))
    with _lock:
        _stats.gc_secs[gen] += dt
        _stats.gc_count[gen] += 1
        _stats.gc_max = max(_stats.gc_max, dt)


def add(name: str, secs: float) -> None:
    """Record ``secs`` of wall time under ``name`` (no-op when disabled)."""
    if not ENABLED:
        return
    with _lock:
        _stats.phase_secs[name] += secs
        _stats.phase_count[name] += 1
        if secs > _stats.phase_max[name]:
            _stats.phase_max[name] = secs


@contextlib.contextmanager
def phase(name: str) -> Iterator[None]:
    """Time the enclosed block under ``name`` (no-op when disabled)."""
    if not ENABLED:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        add(name, time.perf_counter() - t0)


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


class _StackSampler:
    """Samples the loop thread's stack from a daemon thread (TT_CONTROLLER_PROFILE_STACKS=1).

    Every ``interval`` seconds it records the innermost frames of the loop thread
    that belong to non-stdlib-asyncio code, so the summary can say which
    functions hold the loop. Idle samples (the selector waiting) are counted apart.
    """

    def __init__(self, loop_thread_id: int, interval: float, depth: int = 3) -> None:
        self._tid = loop_thread_id
        self._interval = interval
        self._depth = depth
        self._lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._samples = 0
        self._idle = 0
        threading.Thread(target=self._run, name="controller_profile_stacks", daemon=True).start()

    def _run(self) -> None:
        while True:
            time.sleep(self._interval)
            frame = sys._current_frames().get(self._tid)
            if frame is None:
                continue
            names = []
            f = frame
            while f is not None and len(names) < 40:
                code = f.f_code
                names.append(f"{os.path.basename(code.co_filename)}:{code.co_name}")
                f = f.f_back
            with self._lock:
                self._samples += 1
                if names and names[0] in ("selectors.py:select", "base_events.py:_run_once") and "selectors.py:select" in names[:2]:
                    self._idle += 1
                    continue
                key = " < ".join(names[: self._depth])
                self._counts[key] += 1

    def report(self, top: int = 8) -> str:
        with self._lock:
            n, idle, counts = self._samples, self._idle, self._counts
            self._counts, self._samples, self._idle = Counter(), 0, 0
        if not n:
            return ""
        parts = [f"busy={1 - idle / n:.2f}"] + [
            f"{100 * c / n:.1f}% {k}" for k, c in counts.most_common(top)
        ]
        return "[controller-profile-stacks] " + " | ".join(parts)


_stacks: _StackSampler | None = None


def summarize(window: float, cpu_proc: float, cpu_loop: float) -> str:
    """Format and reset the current window's stats."""
    with _lock:
        s = _stats
        lags = s.lags
        gc_total = sum(s.gc_secs.values())
        gc_part = " ".join(
            f"g{g}={s.gc_count[g]}/{s.gc_secs[g]:.2f}s" for g in sorted(s.gc_count)
        )
        phases = " ".join(
            f"{n}={s.phase_count[n]}x{1000 * s.phase_secs[n] / s.phase_count[n]:.1f}ms"
            f"(max {1000 * s.phase_max[n]:.0f})"
            for n in sorted(s.phase_count)
        )
        line = (
            f"[controller-profile] window={window:.0f}s "
            f"cpu_proc={cpu_proc / window:.2f} cpu_loop={cpu_loop / window:.2f} "
            f"lag_p50={1000 * _pct(lags, 0.5):.0f}ms lag_p99={1000 * _pct(lags, 0.99):.0f}ms "
            f"lag_max={1000 * max(lags, default=0.0):.0f}ms "
            f"lag_total={sum(lags):.1f}s gc_total={gc_total:.2f}s gc_max={1000 * s.gc_max:.0f}ms "
            f"{gc_part} | {phases}"
        )
        s.reset()
    return line


async def _sampler(interval: float, report_every: float) -> None:
    last_report = time.monotonic()
    proc0 = time.process_time()
    loop0 = time.thread_time()
    while True:
        t0 = time.monotonic()
        await asyncio.sleep(interval)
        lag = time.monotonic() - t0 - interval
        with _lock:
            _stats.lags.append(max(lag, 0.0))
        now = time.monotonic()
        if now - last_report >= report_every:
            proc1, loop1 = time.process_time(), time.thread_time()
            logger.info(summarize(now - last_report, proc1 - proc0, loop1 - loop0))
            if _stacks is not None:
                stacks = _stacks.report()
                if stacks:
                    logger.info(stacks)
            last_report, proc0, loop0 = now, proc1, loop1


def start() -> asyncio.Task | None:
    """Start sampling on the running loop once per process; None when disabled."""
    global _started
    if not ENABLED or _started:
        return None
    _started = True
    gc.callbacks.append(_gc_callback)
    if os.environ.get("TT_CONTROLLER_PROFILE_STACKS", "0") == "1":
        global _stacks
        _stacks = _StackSampler(threading.get_ident(), interval=0.01)
    interval = float(os.environ.get("TT_CONTROLLER_PROFILE_INTERVAL", "0.1"))
    report_every = float(os.environ.get("TT_CONTROLLER_PROFILE_SEC", "60"))
    logger.info(
        f"[controller-profile] on: loop-lag sample every {interval:g}s, "
        f"summary every {report_every:g}s"
    )
    return asyncio.get_running_loop().create_task(
        _sampler(interval, report_every), name="controller_profile"
    )
