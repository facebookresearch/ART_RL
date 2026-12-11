# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TOOL_SPOOL_MODE=jsonl: one append-only events.jsonl per session, batched,
in seq order, no event dropped or written twice across write failures; the
default mode writes the per-event files exactly as before."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from harness import turn_spool


@pytest.fixture(autouse=True)
def _fast_flush(monkeypatch):
    monkeypatch.setattr(turn_spool, "FLUSH_SEC", 0.02)
    monkeypatch.setattr(turn_spool.time, "sleep", turn_spool.time.sleep)
    yield
    turn_spool.flush(timeout=5)


def _lines(path: Path) -> list[dict]:
    raw = path.read_bytes()
    assert raw == b"" or raw.endswith(b"\n")
    # split on "\n" only: str.splitlines also breaks at U+2028 inside a JSON string
    return [json.loads(x) for x in raw.split(b"\n")[:-1]]


def _open(tmp_path: Path, session: str = "s0"):
    token = turn_spool.bind(tmp_path, "b0", 0)
    try:
        return turn_spool.open_session(session)
    finally:
        turn_spool.unbind(token)


def test_mode_off_by_default_writes_per_event_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("TOOL_SPOOL_MODE", raising=False)
    spool = _open(tmp_path)
    assert type(spool) is turn_spool.SessionSpool
    spool.write("start", session="s0")
    spool.write("end", finish_reason="done")
    assert turn_spool.flush()
    d = turn_spool.group_dir(tmp_path, "b0", 0) / "s0"
    assert sorted(p.name for p in d.iterdir()) == ["e00000.json", "e00001.json"]


def test_unknown_mode_falls_back_to_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOOL_SPOOL_MODE", "bogus")
    assert type(_open(tmp_path)) is turn_spool.SessionSpool


def test_jsonl_keeps_order_in_one_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOOL_SPOOL_MODE", "jsonl")
    spool = _open(tmp_path)
    assert isinstance(spool, turn_spool.JsonlSessionSpool)
    for i in range(50):
        spool.write("observation", text=f"out {i} \u2028 ünï")
    spool.write("end", finish_reason="done")
    assert turn_spool.flush()
    d = spool.directory
    assert [p.name for p in d.iterdir()] == [turn_spool.JSONL_NAME]
    lines = _lines(d / turn_spool.JSONL_NAME)
    assert [x["seq"] for x in lines] == list(range(51))
    assert lines[3]["text"] == "out 3 \u2028 ünï" and lines[-1]["kind"] == "end"
    assert id(spool) not in turn_spool._sessions  # an ended session leaves the registry


def test_jsonl_batches_writes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOOL_SPOOL_MODE", "jsonl")
    monkeypatch.setattr(turn_spool, "FLUSH_SEC", 0.3)
    calls = []
    real = os.pwrite
    monkeypatch.setattr(turn_spool.os, "pwrite", lambda *a: calls.append(1) or real(*a))
    spool = _open(tmp_path)
    for i in range(20):
        spool.write("observation", text=str(i))
    assert turn_spool.flush()
    assert len(_lines(spool.path)) == 20 and len(calls) <= 2


def test_jsonl_torn_write_is_cut_and_rewritten_once(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOOL_SPOOL_MODE", "jsonl")
    spool = _open(tmp_path)
    spool.write("start", session="s0")
    assert turn_spool.flush()
    real = os.pwrite
    fails = [2]

    def torn(fd, data, offset):
        if fails[0]:
            fails[0] -= 1
            real(fd, data[: len(data) // 2], offset)  # half a batch lands, then EIO
            raise OSError(5, "Input/output error")
        return real(fd, data, offset)

    monkeypatch.setattr(turn_spool.os, "pwrite", torn)
    monkeypatch.setattr(turn_spool, "MAX_BACKOFF_SEC", 0.0)
    spool.write("commands", reply="a", commands=[], task_complete=False, parse_error=False)
    spool.write("observation", text="b")
    assert turn_spool.flush(timeout=10)
    spool.write("end", finish_reason="done")
    assert turn_spool.flush()
    lines = _lines(spool.path)
    assert [x["seq"] for x in lines] == [0, 1, 2, 3] and fails == [0]


def test_jsonl_close_failure_retries_without_duplicate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOOL_SPOOL_MODE", "jsonl")
    monkeypatch.setattr(turn_spool, "MAX_BACKOFF_SEC", 0.0)
    real = os.close
    fails = [1]

    def bad_close(fd):
        real(fd)
        if fails[0]:
            fails[0] -= 1
            raise OSError(5, "flush failed")  # data may or may not have landed

    monkeypatch.setattr(turn_spool.os, "close", bad_close)
    spool = _open(tmp_path)
    spool.write("start", session="s0")
    spool.write("end", finish_reason="done")
    assert turn_spool.flush(timeout=10)
    assert [x["seq"] for x in _lines(spool.path)] == [0, 1]


def test_jsonl_keeps_events_while_filesystem_is_down(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOOL_SPOOL_MODE", "jsonl")
    monkeypatch.setattr(turn_spool, "MAX_BACKOFF_SEC", 0.0)
    down = threading.Event()
    down.set()
    real = os.open

    def maybe_down(*a, **k):
        if down.is_set():
            raise OSError(107, "Transport endpoint is not connected")
        return real(*a, **k)

    monkeypatch.setattr(turn_spool.os, "open", maybe_down)
    spool = _open(tmp_path)
    for i in range(10):
        spool.write("observation", text=str(i))
    assert not turn_spool.flush(timeout=0.3)  # nothing written, nothing dropped
    assert len(spool.pending) == 10 and spool.failures >= 1
    down.clear()
    assert turn_spool.flush(timeout=10)
    assert [x["seq"] for x in _lines(spool.path)] == list(range(10))


def test_jsonl_many_sessions_in_parallel(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOOL_SPOOL_MODE", "jsonl")
    spools = [_open(tmp_path, f"s{i}") for i in range(40)]

    def run(s):
        for j in range(30):
            s.write("observation", text=str(j))
        s.write("end", finish_reason="done")

    threads = [threading.Thread(target=run, args=(s,)) for s in spools]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert turn_spool.flush(timeout=30)
    for s in spools:
        assert [x["seq"] for x in _lines(s.path)] == list(range(31))


def test_flush_jsonl_now_writes_pending(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TOOL_SPOOL_MODE", "jsonl")
    monkeypatch.setattr(turn_spool, "FLUSH_SEC", 3600)
    spool = _open(tmp_path)
    spool.write("start", session="s0")
    assert turn_spool.flush_jsonl_now()
    assert [x["seq"] for x in _lines(spool.path)] == [0]


def test_jsonl_torn_write_recovers_when_ftruncate_unsupported(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("TOOL_SPOOL_MODE", "jsonl")
    spool = _open(tmp_path)
    spool.write("start", session="s0")
    assert turn_spool.flush()
    real = os.pwrite
    fails = [1]

    def torn(fd, data, offset):
        if fails[0]:
            fails[0] -= 1
            real(fd, data[: len(data) // 2], offset)
            raise OSError(5, "Input/output error")
        return real(fd, data, offset)

    def no_ftruncate(fd, length):
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(turn_spool.os, "pwrite", torn)
    monkeypatch.setattr(turn_spool.os, "ftruncate", no_ftruncate)
    monkeypatch.setattr(turn_spool, "MAX_BACKOFF_SEC", 0.0)
    spool.write("observation", text="a")
    spool.write("observation", text="b")
    assert turn_spool.flush(timeout=10)
    assert [x["seq"] for x in _lines(spool.path)] == [0, 1, 2]
    assert spool.failures == 0


def test_backoff_does_not_overflow() -> None:
    assert turn_spool._backoff(1) == 0.5
    assert turn_spool._backoff(10**6) == turn_spool.MAX_BACKOFF_SEC
