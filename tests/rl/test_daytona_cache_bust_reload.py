# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TT_DAYTONA_CACHE_BUST_FILE: per-step cache-bust reload, no network."""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

from harness.sandbox import daytona as dt
from harness.sandbox import daytona_key
from harness.sandbox.daytona_key import (
    CacheBustReloader,
    parse_cache_bust,
)

DOCKERFILE = "FROM debian:bookworm\nRUN true\n"


@pytest.fixture
def captured(monkeypatch):
    seen: dict[str, str] = {}

    class _Image:
        @staticmethod
        def from_dockerfile(path):
            seen["dockerfile"] = path.read_text()
            return "image"

    monkeypatch.setitem(sys.modules, "daytona", types.SimpleNamespace(Image=_Image))
    monkeypatch.setattr(dt, "_CACHE_BUST_OVERRIDE", None)
    monkeypatch.delenv("TT_DAYTONA_CACHE_BUST", raising=False)
    monkeypatch.delenv("TT_DAYTONA_CACHE_BUST_TASKS", raising=False)
    monkeypatch.delenv(daytona_key.CACHE_BUST_FILE_ENV, raising=False)
    return seen


def _build(captured, task: str) -> str:
    sb = dt.DaytonaSandbox("", dockerfile=DOCKERFILE, labels={"task": task})
    sb._declarative_image()
    return captured["dockerfile"]


def _check(reloader, step, pushes, ok=True):
    async def push(token, tasks, s):
        pushes.append((token, tasks, s))
        dt.set_cache_bust(token, tasks, step=s)
        return ok

    asyncio.run(reloader.check(step, push))


def test_unset_env_means_no_reloader(monkeypatch):
    monkeypatch.delenv(daytona_key.CACHE_BUST_FILE_ENV, raising=False)
    assert CacheBustReloader.from_env() is None
    monkeypatch.setenv(daytona_key.CACHE_BUST_FILE_ENV, "  ")
    assert CacheBustReloader.from_env() is None


def test_no_override_keeps_env_behaviour(captured, monkeypatch):
    assert _build(captured, "t1") == DOCKERFILE
    monkeypatch.setenv("TT_DAYTONA_CACHE_BUST", "envtok")
    monkeypatch.setenv("TT_DAYTONA_CACHE_BUST_TASKS", "t1")
    assert _build(captured, "t1").endswith("LABEL tt_cache_bust=envtok\n")
    assert _build(captured, "t2") == DOCKERFILE


@pytest.mark.parametrize(
    "raw,want",
    [
        ("", ("", ())),
        ("  \n\n", ("", ())),
        ("tok1\n", ("tok1", ())),
        ("tok1\nb\na\n", ("tok1", ("a", "b"))),
        ("tok1\na, b,c\n\nd", ("tok1", ("a", "b", "c", "d"))),
        ("tok1,a,b", ("tok1", ("a", "b"))),
        ("bad token\na", None),
        ("t/1\na", None),
    ],
)
def test_parse(raw, want):
    assert parse_cache_bust(raw) == want


def test_empty_or_missing_file_pushes_nothing(tmp_path, captured):
    pushes: list = []
    _check(CacheBustReloader(str(tmp_path / "missing")), 1, pushes)
    path = tmp_path / "cb"
    path.write_text("")
    _check(CacheBustReloader(str(path)), 1, pushes)
    assert pushes == [] and dt._CACHE_BUST_OVERRIDE is None


def test_override_applies_to_listed_tasks_then_clears(tmp_path, captured, monkeypatch):
    # The env bust is replaced while the override is in place, and back after.
    monkeypatch.setenv("TT_DAYTONA_CACHE_BUST", "envtok")
    monkeypatch.setenv("TT_DAYTONA_CACHE_BUST_TASKS", "healthy")
    path = tmp_path / "cb"
    path.write_text("20261129a\nbroken_a\nbroken_b\n")
    reloader = CacheBustReloader(str(path))
    pushes: list = []
    _check(reloader, 1, pushes)
    _check(reloader, 2, pushes)  # unchanged: no second push
    assert pushes == [("20261129a", ["broken_a", "broken_b"], 1)]
    assert _build(captured, "broken_b").endswith("LABEL tt_cache_bust=20261129a\n")
    assert _build(captured, "healthy") == DOCKERFILE

    path.write_text("20261129b,broken_a\n")
    _check(reloader, 3, pushes)
    assert _build(captured, "broken_a").endswith("LABEL tt_cache_bust=20261129b\n")
    assert _build(captured, "broken_b") == DOCKERFILE

    path.write_text("")
    _check(reloader, 4, pushes)
    assert pushes[-1] == ("", [], 4) and dt._CACHE_BUST_OVERRIDE is None
    assert _build(captured, "broken_a") == DOCKERFILE
    assert _build(captured, "healthy").endswith("LABEL tt_cache_bust=envtok\n")

    path.write_text("tok\nbroken_a\n")
    _check(reloader, 5, pushes)
    path.unlink()  # a removed file clears too
    _check(reloader, 6, pushes)
    assert pushes[-1] == ("", [], 6) and dt._CACHE_BUST_OVERRIDE is None


def test_bad_token_keeps_previous_state(tmp_path, captured):
    path = tmp_path / "cb"
    path.write_text("good1\nt1\n")
    reloader = CacheBustReloader(str(path))
    pushes: list = []
    _check(reloader, 1, pushes)
    path.write_text("bad token\nt1\nt2\n")
    _check(reloader, 2, pushes)
    assert pushes == [("good1", ["t1"], 1)]
    assert reloader.value == ("good1", ("t1",))
    assert _build(captured, "t1").endswith("LABEL tt_cache_bust=good1\n")
    with pytest.raises(ValueError):
        dt.set_cache_bust("bad token", ["t1"], step=3)
    assert dt._CACHE_BUST_OVERRIDE == ("good1", frozenset({"t1"}))


def test_failed_push_retried_next_step(tmp_path, captured):
    path = tmp_path / "cb"
    path.write_text("tok\nt1\n")
    reloader = CacheBustReloader(str(path))
    pushes: list = []
    _check(reloader, 1, pushes, ok=False)
    _check(reloader, 2, pushes)
    _check(reloader, 3, pushes)
    assert pushes == [("tok", ["t1"], 1), ("tok", ["t1"], 2)]


def test_set_cache_bust_reports_change(captured):
    assert dt.set_cache_bust("tok", ["a"], step=1)
    assert not dt.set_cache_bust("tok", ["a"], step=2)
    assert dt.set_cache_bust("", [], step=3)
    assert not dt.set_cache_bust("", [], step=4)


def _endpoint_actor(name, got, fail=False):
    class _Endpoint:
        async def call(self, token, tasks, *, step):
            if fail:
                raise RuntimeError("boom")
            got.append((name, token, tuple(tasks), step))

    return SimpleNamespace(set_daytona_cache_bust=_Endpoint())


def test_controller_push_reaches_every_worker(captured):
    from backbone.torchtitan.rl.actors.worker_pool import WorkerSlot
    from backbone.torchtitan.rl.controller import Controller

    got: list = []
    respawning = object.__new__(WorkerSlot)
    respawning.current = lambda: None
    live_slot = object.__new__(WorkerSlot)
    live_slot.current = lambda: _endpoint_actor("slot", got)

    controller = object.__new__(Controller)
    controller.config = SimpleNamespace(rollout_worker_ping_timeout_sec=5)
    controller._rollout_workers = [_endpoint_actor("w0", got), live_slot]
    controller._eval_rollout_workers = [_endpoint_actor("eval0", got)]
    assert asyncio.run(controller._push_daytona_cache_bust("tok", ["t1"], 7))
    assert sorted(got) == [
        ("eval0", "tok", ("t1",), 7),
        ("slot", "tok", ("t1",), 7),
        ("w0", "tok", ("t1",), 7),
    ]
    assert dt._CACHE_BUST_OVERRIDE == ("tok", frozenset({"t1"}))  # in-process

    controller._eval_rollout_workers = [respawning]
    assert not asyncio.run(controller._push_daytona_cache_bust("tok", ["t1"], 8))
    controller._eval_rollout_workers = [_endpoint_actor("bad", got, fail=True)]
    assert not asyncio.run(controller._push_daytona_cache_bust("tok", ["t1"], 9))


def test_controller_respawn_repushes_override(tmp_path, captured):
    from backbone.torchtitan.rl.controller import Controller

    calls: list = []
    worker = SimpleNamespace(
        setup=SimpleNamespace(call=lambda g: asyncio.sleep(0)),
        set_daytona_cache_bust=SimpleNamespace(
            call=lambda token, tasks, *, step: asyncio.sleep(
                0, calls.append((token, tasks, step))
            )
        ),
    )
    controller = object.__new__(Controller)
    asyncio.run(controller._setup_respawned_worker(worker, []))
    assert calls == []  # no reloader

    reloader = CacheBustReloader(str(tmp_path / "missing"))
    controller._daytona_cache_bust_reloader = reloader
    asyncio.run(controller._setup_respawned_worker(worker, []))
    assert calls == []  # nothing pushed yet
    reloader.value, reloader.step = ("tok", ("a", "b")), 4
    asyncio.run(controller._setup_respawned_worker(worker, []))
    assert calls == [("tok", ["a", "b"], 4)]


def test_controller_step_hook_runs_cache_bust_check(tmp_path, captured):
    from backbone.torchtitan.rl.controller import Controller

    controller = object.__new__(Controller)
    controller._maybe_reload_daytona_key(1)
    assert controller._daytona_key_task is None  # both unset: no task

    path = tmp_path / "cb"
    path.write_text("tok\nt1\n")
    controller._daytona_cache_bust_reloader = CacheBustReloader(str(path))
    controller.config = SimpleNamespace(rollout_worker_ping_timeout_sec=5)
    controller._rollout_workers = []
    controller._eval_rollout_workers = []

    async def go():
        controller._maybe_reload_daytona_key(2)
        await controller._daytona_key_task

    asyncio.run(go())
    assert dt._CACHE_BUST_OVERRIDE == ("tok", frozenset({"t1"}))
