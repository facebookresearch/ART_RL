# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TT_DAYTONA_CREATE_RATE_PER_MIN: off by default; when set, create starts are
spaced to the rate after a burst of one second's worth."""

from __future__ import annotations

import asyncio
import time

import pytest

from harness.sandbox import daytona


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(daytona, "_CREATE_RATE", None)
    monkeypatch.setattr(daytona, "_CREATE_RATE_READ", False)


def test_unset_adds_no_wait(monkeypatch):
    monkeypatch.delenv("TT_DAYTONA_CREATE_RATE_PER_MIN", raising=False)

    async def run():
        t0 = time.monotonic()
        for _ in range(50):
            await daytona._create_rate_acquire()
        return time.monotonic() - t0

    assert asyncio.run(run()) < 0.05
    assert daytona._CREATE_RATE is None


def test_rate_spaces_create_starts(monkeypatch):
    monkeypatch.setenv("TT_DAYTONA_CREATE_RATE_PER_MIN", "1200")  # 20/s, burst 20

    async def run():
        starts = []

        async def one():
            await daytona._create_rate_acquire()
            starts.append(time.monotonic())

        t0 = time.monotonic()
        await asyncio.gather(*(one() for _ in range(30)))
        return sorted(s - t0 for s in starts)

    starts = asyncio.run(run())
    # 20 at once, the other 10 at 20/s: the last about 0.5 s in.
    assert starts[19] < 0.05
    assert 0.4 < starts[-1] < 0.8
