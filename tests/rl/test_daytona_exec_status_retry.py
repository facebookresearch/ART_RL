# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A command whose status was unreadable at its deadline gets one bounded
recovery look (file API + shell probe) before command_status_timeout, and a
"failed to resolve container IP" error gets one retry before the sandbox is
marked lost. TT_DAYTONA_EXEC_STATUS_RETRY=0 restores the old behavior."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from typing import Any

import pytest

from tmax import grading
from harness.sandbox import daytona as daytona_mod
from harness.sandbox.daytona import (
    _parse_status_probe,
    _status_probe_command,
    CommandStatusUnavailable,
    DaytonaSandbox,
)

_IP_ERROR = (
    "Failed to get file info: bad request: failed to resolve container IP after "
    "3 attempts: no IP address found. Is the Sandbox started?"
)


class DaytonaValidationError(Exception):
    pass


class _FS:
    """Status hidden from the first ``hide_polls`` status lookups."""

    def __init__(self, *, hide_polls: int, status=b"0\n", output=b"out\n"):
        self.hide_polls = hide_polls
        self.status = status
        self.output = output
        self.polls = 0
        self.raise_on_poll: list[BaseException] = []

    async def get_file_info(self, path):
        if path.endswith(".status"):
            self.polls += 1
            if self.raise_on_poll:
                raise self.raise_on_poll.pop(0)
            if self.polls <= self.hide_polls:
                raise FileNotFoundError(path)
            return object()
        return object()  # the claim exists

    async def download_file(self, path, timeout=None):
        if path.endswith(".status"):
            if self.polls <= self.hide_polls:
                raise FileNotFoundError(path)
            return self.status
        if path.endswith(".output"):
            return self.output
        raise FileNotFoundError(path)

    async def upload_file(self, *args, **kwargs):
        return None


class _Resp:
    def __init__(self, result: str):
        self.result = result
        self.exit_code = 0


def _probe_reply(status: str = "", procs: int = 1) -> _Resp:
    return _Resp(
        f"{daytona_mod._STATUS_PROBE_MARKER} status={status} output=1 claim=1 "
        f"procs={procs} shm=3%\n"
    )


def _sandbox(monkeypatch, fs, exec_) -> DaytonaSandbox:
    sandbox = DaytonaSandbox(image="alpine:3.19")
    sandbox._sb = type("SB", (), {})()
    sandbox._sb.process = type("P", (), {})()
    sandbox._sb.process.exec = exec_
    sandbox._sb.fs = fs
    for name, value in (
        ("_COMMAND_SUBMIT_DELAYS_SEC", (0.0, 0.01, 0.01)),
        ("_RESULT_POLL_DELAYS_SEC", (0.01,)),
        ("_RESULT_POLL_INTERVAL_SEC", 0.01),
        ("_COMMAND_KILL_GRACE_SEC", 0),
        ("_SESSION_POLL_GRACE_SEC", 0),
        ("_CLAIM_CHECK_AFTER_SEC", (0.0, 0.0)),
        ("_STATUS_RECOVERY_DELAYS_SEC", (0.0, 0.01, 0.01, 0.01)),
        ("_STATUS_RECOVERY_SEC", 2.0),
        ("_CONTAINER_IP_RETRY_DELAY_SEC", 0.01),
    ):
        monkeypatch.setattr(daytona_mod, name, value)
    monkeypatch.delenv("TT_DAYTONA_EXEC_STATUS_RETRY", raising=False)
    return sandbox


def _run(sandbox, timeout: int = 1):
    return asyncio.run(sandbox.exec("true", timeout=timeout))


def _is_probe(command: str) -> bool:
    return daytona_mod._STATUS_PROBE_MARKER in command


def test_status_read_after_the_deadline_recovers_the_result(monkeypatch):
    fs = _FS(hide_polls=10**6)
    probes: list[str] = []

    async def exec_(command, timeout=None):
        if _is_probe(command):
            probes.append(command)
            fs.hide_polls = 0  # the status shows up on the next file API read
            return _probe_reply(status="", procs=1)
        return _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    rc, out, _ = _run(sandbox)
    assert (rc, out) == (0, "out\n")
    counts = sandbox.issue_tracker.counts
    assert counts.get("command_status_recovered") == 1
    assert "command_status_timeout" not in counts
    assert len(probes) == 1


def test_status_seen_only_by_the_shell_probe_is_used(monkeypatch):
    fs = _FS(hide_polls=10**6)

    async def exec_(command, timeout=None):
        if _is_probe(command):
            return _probe_reply(status="3", procs=0)
        return _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    rc, out, _ = _run(sandbox)
    assert (rc, out) == (3, "out\n")
    assert sandbox.issue_tracker.counts.get("command_status_recovered") == 1


def test_exhausted_recovery_still_raises_status_timeout(monkeypatch):
    fs = _FS(hide_polls=10**6)
    calls = {"launch": 0, "probe": 0}

    async def exec_(command, timeout=None):
        kind = "probe" if _is_probe(command) else "launch"
        calls[kind] += 1
        return _probe_reply(status="", procs=1) if kind == "probe" else _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    started = time.monotonic()
    with pytest.raises(CommandStatusUnavailable, match="claim=present") as info:
        _run(sandbox)
    # Still a TimeoutError: every caller (tmax rollouter, terminus, miniswe)
    # keeps classifying it exactly as before.
    assert isinstance(info.value, TimeoutError)
    assert "daytona exec status unavailable" in str(info.value)
    assert info.value.probe["procs"] == 1
    assert calls == {"launch": 1, "probe": len(daytona_mod._STATUS_RECOVERY_DELAYS_SEC)}
    assert sandbox.issue_tracker.counts.get("command_status_timeout") == 1
    assert time.monotonic() - started < 1 + daytona_mod._STATUS_RECOVERY_SEC + 1


def test_dead_wrapper_ends_recovery_early(monkeypatch):
    fs = _FS(hide_polls=10**6)
    probes: list[str] = []

    async def exec_(command, timeout=None):
        if _is_probe(command):
            probes.append(command)
            return _probe_reply(status="", procs=0)
        return _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    with pytest.raises(CommandStatusUnavailable) as info:
        _run(sandbox)
    assert len(probes) == 1
    assert info.value.probe["procs"] == 0


def test_recovery_is_bounded_by_its_window(monkeypatch):
    fs = _FS(hide_polls=10**6)

    async def exec_(command, timeout=None):
        if _is_probe(command):
            await asyncio.sleep(30)  # a probe that never answers
        return _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    monkeypatch.setattr(daytona_mod, "_STATUS_RECOVERY_SEC", 0.3)
    started = time.monotonic()
    with pytest.raises(CommandStatusUnavailable):
        _run(sandbox)
    assert time.monotonic() - started < 1 + 0.3 + 1


def test_switch_off_restores_the_immediate_raise(monkeypatch):
    fs = _FS(hide_polls=10**6)
    calls: list[str] = []

    async def exec_(command, timeout=None):
        calls.append(command)
        return _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    monkeypatch.setenv("TT_DAYTONA_EXEC_STATUS_RETRY", "0")
    with pytest.raises(TimeoutError, match="claim=present relaunches=0"):
        _run(sandbox)
    assert not any(_is_probe(c) for c in calls)
    assert "command_status_recovered" not in sandbox.issue_tracker.counts


def test_container_ip_error_on_launch_is_retried_once(monkeypatch):
    fs = _FS(hide_polls=0)
    launches: list[str] = []

    async def exec_(command, timeout=None):
        launches.append(command)
        if len(launches) == 1:
            raise DaytonaValidationError(_IP_ERROR.replace("get file info", "execute command"))
        return _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    rc, out, _ = _run(sandbox)
    assert (rc, out) == (0, "out\n")
    counts = sandbox.issue_tracker.counts
    assert counts.get("container_ip_retry") == 1
    assert "sandbox_lost" not in counts
    assert sandbox._lost_error is None


def test_container_ip_error_on_poll_is_retried_once(monkeypatch):
    fs = _FS(hide_polls=0)
    fs.raise_on_poll = [DaytonaValidationError(_IP_ERROR)]

    async def exec_(command, timeout=None):
        return _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    rc, _, _ = _run(sandbox, timeout=5)
    assert rc == 0
    assert sandbox.issue_tracker.counts.get("container_ip_retry") == 1
    assert "sandbox_lost" not in sandbox.issue_tracker.counts


def test_container_ip_error_twice_marks_the_sandbox_lost(monkeypatch):
    fs = _FS(hide_polls=0)
    fs.raise_on_poll = [DaytonaValidationError(_IP_ERROR), DaytonaValidationError(_IP_ERROR)]

    async def exec_(command, timeout=None):
        return _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    with pytest.raises(DaytonaValidationError):
        _run(sandbox, timeout=5)
    counts = sandbox.issue_tracker.counts
    assert counts.get("container_ip_retry") == 1
    assert counts.get("sandbox_lost") == 1
    # Later calls fail fast as before.
    with pytest.raises(RuntimeError, match="no longer available"):
        _run(sandbox)


def test_container_ip_error_is_not_retried_when_switched_off(monkeypatch):
    fs = _FS(hide_polls=0)
    fs.raise_on_poll = [DaytonaValidationError(_IP_ERROR)]

    async def exec_(command, timeout=None):
        return _Resp("launched\n")

    sandbox = _sandbox(monkeypatch, fs, exec_)
    monkeypatch.setenv("TT_DAYTONA_EXEC_STATUS_RETRY", "0")
    with pytest.raises(DaytonaValidationError):
        _run(sandbox, timeout=5)
    assert sandbox.issue_tracker.counts.get("sandbox_lost") == 1
    assert "container_ip_retry" not in sandbox.issue_tracker.counts


def test_idempotent_rpc_retries_a_container_ip_error_once(monkeypatch):
    sandbox = _sandbox(monkeypatch, _FS(hide_polls=0), None)
    calls = {"n": 0}

    async def call():
        calls["n"] += 1
        if calls["n"] == 1:
            raise DaytonaValidationError(_IP_ERROR)
        return b"data"

    got = asyncio.run(
        sandbox._retry_idempotent_rpc(
            call, phase="read_file", retry_kind="r", failed_kind="f"
        )
    )
    assert got == b"data" and calls["n"] == 2
    assert sandbox.issue_tracker.counts.get("container_ip_retry") == 1


def test_container_ip_retries_are_capped_per_sandbox(monkeypatch):
    sandbox = _sandbox(monkeypatch, _FS(hide_polls=0), None)
    monkeypatch.setattr(daytona_mod, "_CONTAINER_IP_RETRIES_PER_SANDBOX", 1)
    error = DaytonaValidationError(_IP_ERROR)
    assert asyncio.run(sandbox._retry_after_ip_error(error, [1], phase="p"))
    assert not asyncio.run(sandbox._retry_after_ip_error(error, [1], phase="p"))


def test_status_probe_counts_the_wrapper_but_not_itself(tmp_path):
    key = "0123abcd"
    status = tmp_path / f"{key}.status"
    output = tmp_path / f"{key}.output"
    claim = tmp_path / "claim"
    claim.mkdir()
    output.write_text("x")
    command = _status_probe_command(str(status), str(output), str(claim), key)

    def probe() -> dict:
        text = subprocess.run(
            ["sh", "-c", command], capture_output=True, text=True, timeout=30
        ).stdout
        return _parse_status_probe(text)

    reading = probe()
    assert reading["status"] is None and reading["procs"] == 0
    assert reading["claim"] and reading["output"]
    wrapper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(20)", f"/dev/shm/.torchtitan_exec_{key}.wrapper"]
    )
    try:
        assert probe()["procs"] == 1
    finally:
        wrapper.kill()
        wrapper.wait()
    status.write_text("7\n")
    assert probe()["status"] == 7


class _GradeSB:
    def __init__(self, text: str):
        self.text = text

    async def read_file(self, path, user="root"):
        return self.text


def _grade_sb(text: str) -> Any:
    return _GradeSB(text)


@pytest.mark.parametrize(
    ("probe", "text", "expected"),
    [
        ({"procs": 0}, "1\n", True),  # wrapper gone, verdict written
        ({"procs": 0}, "NONCE\n", False),  # test.sh never wrote its verdict
        ({"procs": 1}, "1\n", False),  # test.sh may still be running
        ({}, "1\n", False),  # no probe reading
    ],
)
def test_grading_uses_the_reward_file_only_when_test_sh_ended(
    monkeypatch, probe, text, expected
):
    monkeypatch.delenv("TT_DAYTONA_EXEC_STATUS_RETRY", raising=False)
    error = CommandStatusUnavailable("daytona exec status unavailable", probe)
    got = asyncio.run(
        grading._verdict_after_lost_status(_grade_sb(text), error, "/r.txt", "NONCE")
    )
    assert got is expected


def test_grading_fallback_switch_off(monkeypatch):
    monkeypatch.setenv("TT_DAYTONA_EXEC_STATUS_RETRY", "0")
    error = CommandStatusUnavailable("x", {"procs": 0})
    assert not asyncio.run(
        grading._verdict_after_lost_status(_grade_sb("1"), error, "/r.txt", "NONCE")
    )
