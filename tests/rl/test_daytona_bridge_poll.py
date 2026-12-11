# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The file-relay bridge's host poller backs off while its request dir is
empty and snaps back on activity. Nothing here boots a sandbox."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from harness.sandbox import bridge as bridge_mod
from harness.sandbox.bridge import DaytonaBridge


class _Fs:
    """``list_files`` answers from ``listings`` in turn (then empty forever);
    the relay's own file calls succeed."""

    def __init__(self, listings):
        self.listings = list(listings)
        self.lists = 0
        self.uploads: list[str] = []

    async def list_files(self, path):
        self.lists += 1
        names = self.listings.pop(0) if self.listings else []
        return [SimpleNamespace(name=n) for n in names]

    async def download_file(self, path):
        return b'{"method": "POST", "path": "/v1/messages", "body_b64": ""}'

    async def upload_file(self, data, path):
        self.uploads.append(path)

    async def delete_file(self, path):
        pass


def _bridge(fs, **kw):
    sb = SimpleNamespace(daytona=SimpleNamespace(fs=fs), sandbox_id="sb-1")
    return DaytonaBridge(sb, "http://adapter:1", **kw)


def test_idle_polls_back_off_to_the_cap_and_a_request_snaps_back():
    b = _bridge(_Fs([]), poll_interval=0.2, idle_poll_max=1.0)
    idle = [b._next_interval(False) for _ in range(7)]
    assert idle == pytest.approx([0.2, 0.4, 0.8, 1.0, 1.0, 1.0, 1.0])
    assert b._next_interval(True) == pytest.approx(0.2)
    # After activity the backoff starts over.
    assert [b._next_interval(False) for _ in range(3)] == pytest.approx([0.2, 0.4, 0.8])


def test_idle_cap_defaults_to_one_second_and_never_undercuts_the_poll(monkeypatch):
    monkeypatch.delenv("SWE_BRIDGE_IDLE_POLL_MAX", raising=False)
    monkeypatch.delenv("SWE_BRIDGE_POLL_INTERVAL", raising=False)
    b = _bridge(_Fs([]))
    assert (b.poll_interval, b.idle_poll_max) == (0.2, 1.0)
    monkeypatch.setenv("SWE_BRIDGE_IDLE_POLL_MAX", "2.5")
    assert _bridge(_Fs([])).idle_poll_max == 2.5
    # A cap below the poll interval leaves the old fixed-rate poll.
    b = _bridge(_Fs([]), poll_interval=0.2, idle_poll_max=0.1)
    assert [b._next_interval(False) for _ in range(4)] == pytest.approx([0.2] * 4)


def test_poll_loop_backs_off_while_empty_and_resets_on_a_request(monkeypatch):
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay, *a, **kw):
        sleeps.append(delay)
        await real_sleep(0)

    fs = _Fs([[], [], [], [], ["r1.ready", "r1.json"], [], [], []])
    b = _bridge(fs, poll_interval=0.2, idle_poll_max=1.0)
    handled: list[str] = []

    async def handle(rid):
        handled.append(rid)

    b._handle = handle
    monkeypatch.setattr(bridge_mod.asyncio, "sleep", fake_sleep)

    async def go():
        task = asyncio.get_running_loop().create_task(b._poll_loop())
        while fs.lists < 9:
            await real_sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())
    assert handled == ["r1"]
    # 4 empty polls back off; the request snaps back; then it backs off again.
    assert sleeps[:8] == pytest.approx([0.2, 0.4, 0.8, 1.0, 0.2, 0.2, 0.4, 0.8])


def test_a_response_handed_back_resets_the_backoff():
    fs = _Fs([])
    b = _bridge(fs, poll_interval=0.2, idle_poll_max=1.0)
    for _ in range(6):
        b._next_interval(False)

    async def forward(req):
        return 200, {"Content-Type": "application/json"}, b"{}"

    b._forward = forward
    b._inflight.add("r1")
    asyncio.run(b._handle("r1"))
    assert fs.uploads[-1].endswith("r1.done")
    assert b._next_interval(False) == pytest.approx(0.2)
