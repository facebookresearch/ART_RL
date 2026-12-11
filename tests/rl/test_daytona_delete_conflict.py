# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio

import pytest

from harness.sandbox.daytona import DaytonaSandbox


class DaytonaConflictError(Exception):
    pass


CONFLICT = DaytonaConflictError("Failed to remove sandbox: Sandbox state change in progress")


def _sandbox(monkeypatch, outcomes):
    sb = DaytonaSandbox.__new__(DaytonaSandbox)
    sb._heartbeat_task = None
    sb._sb = object()
    calls, issues = [], []

    async def delete(_):
        calls.append(1)
        outcome = outcomes[len(calls) - 1]
        if outcome is not None:
            raise outcome

    sb._client = type("C", (), {"delete": staticmethod(delete)})()
    sb._record_issue = lambda kind, **kw: issues.append((kind, kw["attempt"]))
    sb._raise_if_sandbox_lost = lambda: None
    monkeypatch.setenv("TT_DAYTONA_RPC_RETRIES", "2")
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    return sb, calls, issues


async def _no_sleep(_):
    return None


def test_conflict_after_a_timed_out_delete_is_that_delete_running(monkeypatch):
    sb, calls, issues = _sandbox(monkeypatch, [TimeoutError("timed out"), CONFLICT])
    asyncio.run(sb._cleanup())
    assert len(calls) == 2
    assert issues == [("delete_retry", 1)]


def test_conflict_on_the_first_delete_is_retried(monkeypatch):
    sb, calls, issues = _sandbox(monkeypatch, [CONFLICT, None])
    asyncio.run(sb._cleanup())
    assert len(calls) == 2
    assert issues == [("delete_retry", 1)]


@pytest.mark.parametrize("error", [ValueError("bad request")])
def test_a_permanent_delete_error_still_fails(monkeypatch, error):
    sb, calls, issues = _sandbox(monkeypatch, [error])
    asyncio.run(sb._cleanup())
    assert len(calls) == 1
    assert issues == [("delete_failed", 1)]
