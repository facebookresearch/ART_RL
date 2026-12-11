# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""One rate controller shared by every rewriter session on a host.

All sessions of all bench and loop roots draw on the same per-user provider limit, so they
coordinate through one state file under an exclusive file lock:

- ``wait_turn()`` is called before a session (or a resumed session) starts. It returns once no
  shared cooldown is in force and fewer than ``starts_per_min`` sessions started in the last 60 s,
  so a burst of workers is staggered instead of hitting the provider at once. ``starts_per_min=0``
  turns the pacing off and leaves only the cooldown. A session never starts outside the cooldown
  and pacing, however long it has waited: a wait cap that released every waiter at once let a
  whole queue start in the same minute (2026-11-20).
- ``set_starts_cap(n)`` writes a host-wide start-rate cap into the state file: every session's
  pacing is ``min(own starts_per_min, cap)``, so an external usage guard lowers the start rate
  instead of extending the cooldown (which only grows the queue). ``None`` clears it.

Each provider/model has its own state file (``gate_path``): a rate refusal from one model cools
down only the sessions that call that model, and paced starts are not shared across providers.
- ``cool_down(sec)`` is called by a session the provider refused for rate: every session then
  waits out the same cooldown before starting, instead of each retrying on its own clock.
- ``backoff(n)`` is the jittered exponential delay before the n-th retry.

Standard library only; a missing or unreadable state file is treated as empty."""

from __future__ import annotations

import fcntl
import json
import os
import random
import re
import time
from pathlib import Path

WINDOW_SEC = 60.0


def gate_path(directory: str | os.PathLike, uid: int, agent: str, model: str) -> Path:
    """The state file of one provider/model: sessions of different models never share a gate."""
    key = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{agent}_{model}").strip("-") or "default"
    return Path(directory) / f"evolve_rate_gate_{uid}_{key}.json"


class RateGate:
    def __init__(self, path: str | os.PathLike, *, starts_per_min: int = 30, max_wait_sec: float = 3600.0,
                 sleep=time.sleep, clock=time.time) -> None:
        self.path = Path(path)
        self.starts_per_min = max(0, int(starts_per_min))  # 0: no pacing
        self.max_wait_sec = max_wait_sec  # kept for callers; no longer releases a waiting session
        self._sleep, self._clock = sleep, clock

    def _update(self, fn):
        """Run ``fn(state, now)`` under the lock; it returns (new_state or None, result)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                try:
                    state = json.loads(f.read() or "{}")
                except ValueError:
                    state = {}
                now = self._clock()
                new, result = fn(state, now)
                if new is not None:
                    f.seek(0)
                    f.truncate()
                    f.write(json.dumps(new))
                    f.flush()
                return result
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def wait_turn(self) -> float:
        """Block until this session may start; returns the seconds waited."""
        waited = 0.0
        while True:
            def take(state, now):
                starts = [t for t in state.get("starts", []) if now - t < WINDOW_SEC]
                cooldown = float(state.get("cooldown_until", 0.0))
                full = 0 < effective_rate(self.starts_per_min, state) <= len(starts)
                if now >= cooldown and not full:
                    starts.append(now)
                    return {**state, "starts": starts}, 0.0
                need = max(cooldown - now, (starts[0] + WINDOW_SEC - now) if full else 0.0)
                return None, max(need, 0.5)

            need = self._update(take)
            if need <= 0:
                return waited
            # jitter so workers released by the same cooldown do not start together
            delay = need + random.uniform(0, min(5.0, need))
            self._sleep(delay)
            waited += delay

    def set_starts_cap(self, cap: int | None) -> None:
        """Host-wide start-rate cap shared through the state file (``None`` or 0 clears it)."""
        def put(state, now):
            new = {k: v for k, v in state.items() if k != "starts_cap"}
            if cap:
                new["starts_cap"] = max(1, int(cap))
            return new, None

        self._update(put)

    def cool_down(self, sec: float) -> None:
        def extend(state, now):
            return {**state, "cooldown_until": max(float(state.get("cooldown_until", 0.0)), now + sec),
                    "rate_limited": int(state.get("rate_limited", 0)) + 1}, None

        self._update(extend)


def effective_rate(own: int, state: dict) -> int:
    """This session's starts/min: its own pacing, lowered to the state file's ``starts_cap`` if set."""
    try:
        cap = int(state.get("starts_cap") or 0)
    except (TypeError, ValueError):
        cap = 0
    if cap <= 0:
        return own
    return cap if own <= 0 else min(own, cap)


def backoff(n: int, base: float, cap: float) -> float:
    """Exponential backoff with full-range jitter: uniform(0.5, 1.5) x min(base * 2**n, cap)."""
    return min(base * 2 ** n, cap) * random.uniform(0.5, 1.5)
